"""Timing methodology for the revision (reviewer R1.4) and the same-hardware comparison (R4.5).

What this adds over bench/primitives.py and bench/repaired.py:

  * every figure is 10 independent runs of n iterations each, after a warm-up, with the
    garbage collector off and perf_counter_ns as the clock; reported as the mean of the run
    means, the standard deviation across runs, a 95% confidence interval (Student t, 9 df)
    and per-call percentiles from a separate sample of single calls;
  * the measurement environment is recorded in full (CPU model, vCPUs, memory, OS, kernel,
    Python and every library version that does cryptographic or biometric work);
  * the COMPLETE login is timed on each side, for both versions, with both fuzzy
    extractors: every operation the client in mobile_client_sim.run_login and the server
    handlers in server.py perform, minus the HTTP transport and the JSON storage (those
    are measured end to end in bench/loadtest.py);
  * the bilinear pairing Tbp is measured (BLS12-381, blspy), so all six primitives of
    Table IV exist on one machine;
  * each compared scheme's login is EXECUTED as its sequence of primitive operations, from
    the operation counts of Table V of the base paper, on this machine with these
    libraries, rather than multiplied out from another paper's timings.

Usage: python bench/rigor.py [--label laptop]
"""

import argparse
import gc
import hashlib
import importlib
import importlib.metadata
import os
import platform
import secrets
import ssl
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "core"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
from common import save_json  # noqa: E402
from config import NONCE_LEN, SID_J  # noqa: E402
from crypto_utils import (  # noqa: E402
    ECCurveSim,
    Gen_BIO,
    Gen_FACE,
    Rep_BIO,
    Rep_FACE,
    asym_DEC,
    asym_ENC,
    h,
    mask,
    sym_DEC,
    sym_ENC,
    xor_bytes,
)
from primitives import P256_G, P256_N, point_add, point_mul  # noqa: E402

RUNS = 10
T_975_9DF = 2.262  # Student t, 0.975 quantile, 9 degrees of freedom

# Table V of the base paper: login and authentication, user side / server side
SCHEME_OPS = {
    "Son et al.": ("8Th + 4Tm", "4Th + 4Tm + 2Tbp"),
    "Li et al.": ("5Th + 7Tm", "5Th + Ta + 6Tm + 2Tbp"),
    "Ryu et al.": ("8Th + Ta + 4Tm + 2Tbh", "5Th + Ta + 5Tm"),
    "Kim et al.": ("5Th + 4Tm + 2Tbh", "4Th + 3Tm + 2Tbp"),
    "Patwe and Mane": ("5Th + 3Tm + Tf", "4Th + 2Tm + Tbp"),
    "Base scheme (published)": ("8Th + Tf", "6Th"),
    "This work (hardened)": ("10Th + 2Tm + Tf", "8Th + 2Tm"),
}


# ---------------------------------------------------------
# Environment
# ---------------------------------------------------------
def _version(mod):
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", None) or importlib.metadata.version(mod)
    except Exception:  # noqa: BLE001
        try:
            return importlib.metadata.version(mod)
        except Exception:  # noqa: BLE001
            return None


def environment():
    import importlib.metadata  # noqa: F401

    cpu = "unknown"
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    mem_gb = None
    try:
        with open("/proc/meminfo") as f:
            mem_gb = round(int(next(x for x in f if x.startswith("MemTotal")).split()[1]) / 1048576, 1)
    except (OSError, StopIteration):
        pass
    os_name = platform.platform()
    try:
        with open("/etc/os-release") as f:
            os_name = next(x for x in f if x.startswith("PRETTY_NAME")).split("=", 1)[1].strip().strip('"')
    except (OSError, StopIteration):
        pass
    from cryptography.hazmat.backends.openssl import backend

    return {
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "memory_gb": mem_gb,
        "os": os_name,
        "kernel": platform.release(),
        "virtualised": os.path.exists("/proc/xen") or "hypervisor" in open("/proc/cpuinfo").read(),
        "python": platform.python_version(),
        "openssl_python": ssl.OPENSSL_VERSION,
        "openssl_cryptography": backend.openssl_version_text(),
        "libraries": {
            m: _version(m)
            for m in ["cryptography", "numpy", "cv2", "galois", "reedsolo", "blspy", "flask", "waitress"]
        },
        "clock": "time.perf_counter_ns",
        "gc": "disabled while timing",
        "runs": RUNS,
    }


# ---------------------------------------------------------
# Timer
# ---------------------------------------------------------
def bench(fn, n, single_calls=500):
    """RUNS runs of n calls each; returns run statistics and single-call percentiles (ms)."""
    for _ in range(max(3, n // 10)):
        fn()
    gc_was = gc.isenabled()
    gc.disable()
    try:
        means = []
        for _ in range(RUNS):
            t0 = time.perf_counter_ns()
            for _ in range(n):
                fn()
            means.append((time.perf_counter_ns() - t0) / n / 1e6)
        singles = []
        for _ in range(single_calls):
            t0 = time.perf_counter_ns()
            fn()
            singles.append((time.perf_counter_ns() - t0) / 1e6)
    finally:
        if gc_was:
            gc.enable()
    mean = statistics.fmean(means)
    sd = statistics.stdev(means)
    singles.sort()
    q = lambda p: singles[min(len(singles) - 1, int(p * len(singles)))]  # noqa: E731
    return {
        "mean_ms": mean,
        "sd_ms": sd,
        "ci95_ms": T_975_9DF * sd / RUNS**0.5,
        "median_run_ms": statistics.median(means),
        "p50_ms": q(0.50),
        "p95_ms": q(0.95),
        "p99_ms": q(0.99),
        "n_per_run": n,
    }


# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------
def face_template():
    """A real SFace template from the camera pipeline, if an LFW image is at hand; else synthetic."""
    try:
        import zipfile

        import biometric_camera
        import cv2

        z = zipfile.ZipFile(os.path.join("data", "datasets", "lfw", "archive.zip"))
        name = "lfw-deepfunneled/lfw-deepfunneled/George_W_Bush/George_W_Bush_0001.jpg"
        frame = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
        return biometric_camera.template([frame]), "LFW image, camera pipeline"
    except Exception as e:  # noqa: BLE001
        rng = np.random.default_rng(1)
        v = rng.normal(size=128)
        return v / np.linalg.norm(v) * 0.5, f"synthetic ({type(e).__name__})"


def bls():
    from blspy import AugSchemeMPL, G2Element

    g1 = AugSchemeMPL.key_gen(secrets.token_bytes(32)).get_g1()
    g2 = G2Element.generator()
    return lambda: g1.pair(g2)


# ---------------------------------------------------------
# Primitives (Table IV on this machine)
# ---------------------------------------------------------
def primitives():
    from biometric_sim import create_biometric_template, rescan_biometric

    k1 = int.from_bytes(os.urandom(32), "big") % P256_N
    Q1, Q2 = point_mul(k1, P256_G), point_mul(k1 + 1, P256_G)
    x = ECCurveSim.generate_private_key()
    peer = ECCurveSim.derive_public_key(ECCurveSim.generate_private_key())
    peer_pem = ECCurveSim.serialize_public_key(peer)
    peer_sk = ECCurveSim.generate_private_key()
    ct_asym = asym_ENC(ECCurveSim.serialize_public_key(ECCurveSim.derive_public_key(peer_sk)), b"x" * 200)
    emb, bio = create_biometric_template(user_seed=1)
    _, noisy, _, _ = rescan_biometric(emb, noise_std=0.005)
    r, sigma = Gen_BIO(bio)
    assert Rep_BIO(noisy, sigma) == r
    tmpl, tmpl_src = face_template()
    r_face, sigma_face = Gen_FACE(tmpl)
    probe = tmpl.copy()
    assert Rep_FACE(probe, sigma_face) == r_face
    ct_sym = sym_ENC(b"k" * 32, b"x" * 52)
    fields = (os.urandom(32), os.urandom(32), "Avatar_ID_1001", os.urandom(20), "1790000000.123456")
    pair = bls()

    out = {
        "Th": bench(lambda: h(*fields), 20000),
        "Ta": bench(lambda: point_add(Q1, Q2), 2000),
        "Tm": bench(lambda: ECCurveSim.derive_shared_secret(x, peer), 1000),
        "T_eph_keypair": bench(
            lambda: ECCurveSim.point_to_bytes(ECCurveSim.derive_public_key(ECCurveSim.generate_private_key())),
            1000,
        ),
        "T_point_validate": bench(lambda: ECCurveSim.point_from_bytes(ECCurveSim.point_to_bytes(peer)), 2000),
        "Tm_textbook": bench(lambda: point_mul(k1, P256_G), 10, single_calls=30),
        "Tf_rs": bench(lambda: Rep_BIO(noisy, sigma), 300),
        "Tf_face": bench(lambda: Rep_FACE(probe, sigma_face), 100, single_calls=200),
        "Tbh": bench(lambda: hashlib.sha256(bio).digest(), 20000),
        "Tbp": bench(pair, 200),
        "T_sym_enc": bench(lambda: sym_ENC(b"k" * 32, b"x" * 52), 2000),
        "T_sym_dec": bench(lambda: sym_DEC(b"k" * 32, ct_sym), 2000),
        "T_ecies_enc": bench(lambda: asym_ENC(peer_pem, b"x" * 200), 300),
        "T_ecies_dec": bench(lambda: asym_DEC(peer_sk, ct_asym), 300),
    }
    out["_notes"] = {
        "Ta": "textbook affine addition in Python (OpenSSL exposes no point addition)",
        "Tm": "ECDH on NIST P-256 through cryptography/OpenSSL",
        "Tm_textbook": "double-and-add in pure Python, reference only",
        "Tf_rs": "Reed-Solomon code-offset Rep (simulated biometric)",
        "Tf_face": f"BCH(63,16) code-offset Rep (camera path), template: {tmpl_src}",
        "Tbp": "optimal ate pairing on BLS12-381 (blspy); the compared schemes' own curves are not stated",
    }
    return out, (noisy, sigma), (probe, sigma_face)


# ---------------------------------------------------------
# The complete login, both versions, both sides
# ---------------------------------------------------------
def logins(rs, face):
    noisy, sigma = rs
    probe, sigma_face = face
    ID_i, PW_i, avt_i = "alice", "pa", "AvtA"
    RID_i, D1 = os.urandom(32), os.urandom(32)

    def enrol(rep, extract_args):
        r_i = rep(*extract_args)
        k = h(ID_i, PW_i, r_i)
        return r_i, xor_bytes(RID_i, k), xor_bytes(D1, k), h(RID_i, D1, PW_i, r_i, avt_i)

    stored = {"rs": enrol(Rep_BIO, rs), "face": enrol(Rep_FACE, face)}
    reps = {"rs": (Rep_BIO, rs), "face": (Rep_FACE, face)}
    avt_b = avt_i.encode()
    prefix = len(avt_b).to_bytes(2, "big") + avt_b
    P0 = h(RID_i, D1, b"\x00")

    def user_side(kind, hardened, msg2):
        rep, args = reps[kind]
        _, HRID, HD1, UG = stored[kind]
        r_i = rep(*args)
        k = h(ID_i, PW_i, r_i)
        rid, d1 = xor_bytes(HRID, k), xor_bytes(HD1, k)
        assert h(rid, d1, PW_i, r_i, avt_i) == UG
        if hardened:
            r_u = ECCurveSim.generate_private_key()
            carried = ECCurveSim.point_to_bytes(ECCurveSim.derive_public_key(r_u))
        else:
            r_u, carried = None, secrets.token_bytes(NONCE_LEN)
        T1 = str(time.time())
        mask(prefix + carried, rid, d1, T1)
        h(rid, d1, avt_i, carried, T1)
        MS3, MS4, T2 = msg2[hardened]
        body = mask(MS3, avt_i, d1, T2)
        D2, second = body[:32], body[32:]
        if hardened:
            Z = ECCurveSim.derive_shared_secret(r_u, ECCurveSim.point_from_bytes(second))
            SK = h(avt_i, carried, D2, second, SID_J, d1, Z)
        else:
            SK = h(avt_i, carried, D2, second, SID_J, d1)
        h(D2, second, d1, SK, T2) == MS4  # noqa: B015 -- the comparison is the work
        if hardened:
            h(P0, SK)  # pseudonym ratchet

    # one genuine MSG1 per version, made once, for the server side
    def msg1(hardened):
        if hardened:
            carried = ECCurveSim.point_to_bytes(ECCurveSim.derive_public_key(ECCurveSim.generate_private_key()))
        else:
            carried = secrets.token_bytes(NONCE_LEN)
        T1 = str(time.time())
        return mask(prefix + carried, RID_i, D1, T1), h(RID_i, D1, avt_i, carried, T1), T1

    index = {P0.hex(): "HID"}
    record = {"RID_i": RID_i, "D1": D1, "avt_i": avt_i}

    def server_side(hardened, m1):
        MS1, MS2, T1 = m1
        if hardened:
            index.get(P0.hex())  # the pseudonym lookup
        rid, d1 = record["RID_i"], record["D1"]
        body = mask(MS1, rid, d1, T1)
        avt_len = int.from_bytes(body[:2], "big")
        carried = body[2 + avt_len :]
        assert h(rid, d1, body[2 : 2 + avt_len].decode(), carried, T1) == MS2
        if hardened:
            R_u = ECCurveSim.point_from_bytes(carried)  # validation
            r_s = ECCurveSim.generate_private_key()
            second = ECCurveSim.point_to_bytes(ECCurveSim.derive_public_key(r_s))
            Z = ECCurveSim.derive_shared_secret(r_s, R_u)
        else:
            second = secrets.token_bytes(NONCE_LEN)
        T2 = str(time.time())
        D2 = h(avt_i, SID_J, second)
        MS3 = mask(D2 + second, avt_i, d1, T2)
        SK = h(avt_i, carried, D2, second, SID_J, d1, Z) if hardened else h(avt_i, carried, D2, second, SID_J, d1)
        MS4 = h(D2, second, d1, SK, T2)
        if hardened:
            h(P0, SK)  # the server's half of the ratchet
        return MS3, MS4, T2

    m1 = {False: msg1(False), True: msg1(True)}
    msg2 = {v: server_side(v, m1[v]) for v in (False, True)}

    out = {}
    for version, hardened in (("published", False), ("hardened", True)):
        out[version] = {"server": bench(lambda hd=hardened: server_side(hd, m1[hd]), 1000)}
        for kind, n in (("rs", 200), ("face", 60)):
            out[version][f"user_{kind}"] = bench(lambda hd=hardened, kd=kind: user_side(kd, hd, msg2), n, 200)
    out["_notes"] = (
        "complete computation of one login per side; the published server's scan is for N = 1 "
        "(its growth with N is bench/scalability.py); HTTP and JSON storage excluded"
    )
    return out


# ---------------------------------------------------------
# Every compared scheme, executed on this machine
# ---------------------------------------------------------
def parse_ops(expr):
    ops = {}
    for term in expr.replace(" ", "").split("+"):
        i = 0
        while i < len(term) and term[i].isdigit():
            i += 1
        ops[term[i:]] = ops.get(term[i:], 0) + (int(term[:i]) if i else 1)
    return ops


def schemes(rs):
    noisy, sigma = rs
    k1 = int.from_bytes(os.urandom(32), "big") % P256_N
    Q1, Q2 = point_mul(k1, P256_G), point_mul(k1 + 1, P256_G)
    x = ECCurveSim.generate_private_key()
    peer = ECCurveSim.derive_public_key(ECCurveSim.generate_private_key())
    bio = os.urandom(32)
    fields = (os.urandom(32), os.urandom(32), "Avatar_ID_1001", os.urandom(20), "1790000000.123456")
    pair = bls()
    call = {
        "Th": lambda: h(*fields),
        "Ta": lambda: point_add(Q1, Q2),
        "Tm": lambda: ECCurveSim.derive_shared_secret(x, peer),
        "Tf": lambda: Rep_BIO(noisy, sigma),
        "Tbh": lambda: hashlib.sha256(bio).digest(),
        "Tbp": pair,
    }

    def runner(ops):
        seq = [call[k] for k, c in ops.items() for _ in range(c)]

        def run():
            for f in seq:
                f()

        return run

    out = {}
    for name, (u, s) in SCHEME_OPS.items():
        ou, os_ = parse_ops(u), parse_ops(s)
        bu, bs = bench(runner(ou), 100, 100), bench(runner(os_), 100, 100)
        out[name] = {
            "user_ops": u,
            "server_ops": s,
            "user": bu,
            "server": bs,
            "total_ms": bu["mean_ms"] + bs["mean_ms"],
            "total_ci95_ms": (bu["ci95_ms"] ** 2 + bs["ci95_ms"] ** 2) ** 0.5,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="laptop")
    args = ap.parse_args()
    env = environment()
    print("environment:", env)
    prims, rs, face = primitives()
    for k, v in prims.items():
        if not k.startswith("_"):
            print(f"  {k:<16} {v['mean_ms']:.5f} ms  +-{v['ci95_ms']:.5f}  p95 {v['p95_ms']:.5f}")
    lg = logins(rs, face)
    for ver in ("published", "hardened"):
        print(" ", ver, {k: round(v["mean_ms"], 4) for k, v in lg[ver].items()})
    sc = schemes(rs)
    for k, v in sc.items():
        print(f"  {k:<26} user {v['user']['mean_ms']:.3f}  server {v['server']['mean_ms']:.3f}  total {v['total_ms']:.3f} +-{v['total_ci95_ms']:.3f}")
    path = save_json(
        f"rigor_{args.label}.json", {"environment": env, "primitives": prims, "logins": lg, "schemes": sc}
    )
    print("saved", path)


if __name__ == "__main__":
    main()
