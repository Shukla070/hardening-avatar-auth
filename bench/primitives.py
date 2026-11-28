"""
Table IV: execution time of cryptographic primitives on this machine.

  Th   one-way hash h(.)                      (SHA-256, length-prefixed)
  Ta   elliptic-curve point addition          (textbook affine arithmetic on P-256)
  Tm   elliptic-curve point multiplication    (OpenSSL, as the protocol uses it;
                                               plus textbook double-and-add for reference)
  Tf   fuzzy extractor Rep (used at login)    (Reed-Solomon code-offset; Gen timed separately)
  Tbh  biometric hash                         (SHA-256 of the 32-byte template)
  Tbp  bilinear pairing -- not used by this scheme; the paper's value is quoted.

Also times the symmetric/asymmetric encryption this implementation uses.
The paper averages 10 runs; we report both 10 and a larger N for stability.

Usage: python bench/primitives.py [--iterations N] [--label laptop]
"""

import argparse
import hashlib
import os
import sys

# common puts src/ on sys.path, but the sorted import block below would otherwise reach
# the src modules first. Do it here explicitly, as eval/biometric_roc.py does.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "core"))

from biometric_sim import create_biometric_template, rescan_biometric
from common import PAPER_DEVICES, PAPER_PRIMITIVES, local_device, machine_info, save_json, time_ms
from crypto_utils import ECCurveSim, Gen_BIO, Rep_BIO, asym_DEC, asym_ENC, h, sym_DEC, sym_ENC

# ---------------------------------------------------------
# Textbook P-256 arithmetic (Ta is not exposed by OpenSSL bindings)
# ---------------------------------------------------------
P256_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
P256_A = P256_P - 3
P256_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
P256_G = (
    0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
    0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5,
)


def point_add(p1, p2):
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    (x1, y1), (x2, y2) = p1, p2
    if x1 == x2 and (y1 + y2) % P256_P == 0:
        return None
    if p1 == p2:
        lam = (3 * x1 * x1 + P256_A) * pow(2 * y1, -1, P256_P) % P256_P
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, P256_P) % P256_P
    x3 = (lam * lam - x1 - x2) % P256_P
    return x3, (lam * (x1 - x3) - y1) % P256_P


def point_mul(k, point):
    result, addend = None, point
    while k:
        if k & 1:
            result = point_add(result, addend)
        addend = point_add(addend, addend)
        k >>= 1
    return result


def measure(iterations):
    k1 = int.from_bytes(os.urandom(32), "big") % P256_N
    Q1, Q2 = point_mul(k1, P256_G), point_mul(k1 + 1, P256_G)
    assert point_add(Q1, P256_G) == Q2

    x = ECCurveSim.generate_private_key()
    peer = ECCurveSim.derive_public_key(ECCurveSim.generate_private_key())
    peer_pem = ECCurveSim.serialize_public_key(peer)

    emb, bio = create_biometric_template(user_seed=1)
    _, noisy, _, _ = rescan_biometric(emb, noise_std=0.005)
    r, sigma = Gen_BIO(bio)
    assert Rep_BIO(noisy, sigma) == r

    ct_sym = sym_ENC(b"k" * 32, b"x" * 52)
    peer_sk = ECCurveSim.generate_private_key()
    ct_asym_own = asym_ENC(ECCurveSim.serialize_public_key(ECCurveSim.derive_public_key(peer_sk)), b"x" * 200)

    # Typical h() input in the protocol: five fields, ~150 bytes
    fields = (os.urandom(32), os.urandom(32), "Avatar_ID_1001", os.urandom(20), "1790000000.123456")
    return {
        "Th": time_ms(lambda: h(*fields), iterations * 100),
        "Ta": time_ms(lambda: point_add(Q1, Q2), iterations * 10),
        "Tm": time_ms(lambda: ECCurveSim.derive_shared_secret(x, peer), iterations),
        "Tm_textbook": time_ms(lambda: point_mul(k1, P256_G), max(iterations // 10, 5)),
        "Tf": time_ms(lambda: Rep_BIO(noisy, sigma), iterations),
        "Tf_gen": time_ms(lambda: Gen_BIO(bio), iterations),
        "Tbh": time_ms(lambda: hashlib.sha256(bio).digest(), iterations * 100),
        "T_keygen": time_ms(ECCurveSim.generate_private_key, iterations),
        "T_sym_enc": time_ms(lambda: sym_ENC(b"k" * 32, b"x" * 52), iterations * 10),
        "T_sym_dec": time_ms(lambda: sym_DEC(b"k" * 32, ct_sym), iterations * 10),
        "T_ecies_enc": time_ms(lambda: asym_ENC(peer_pem, b"x" * 200), iterations),
        "T_ecies_dec": time_ms(lambda: asym_DEC(peer_sk, ct_asym_own), iterations),
    }


DESCRIPTIONS = {
    "Th": "hash h(.)",
    "Ta": "EC point addition",
    "Tm": "EC point multiplication (OpenSSL)",
    "Tm_textbook": "EC point multiplication (pure Python)",
    "Tf": "fuzzy extractor Rep",
    "Tf_gen": "fuzzy extractor Gen",
    "Tbh": "biometric hash",
    "T_keygen": "EC key generation",
    "T_sym_enc": "AES-256-GCM encrypt",
    "T_sym_dec": "AES-256-GCM decrypt",
    "T_ecies_enc": "ECIES encrypt",
    "T_ecies_dec": "ECIES decrypt",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--label", default="this-machine", help="e.g. laptop, phone-termux")
    args = parser.parse_args()

    paper_style = measure(10)
    stable = measure(args.iterations)

    print("Table III -- device parameters")
    print(f"  {'device':<26} {'operating system':<22} {'CPU':<36} {'memory':>8}")
    for name, d in PAPER_DEVICES.items():
        print(f"  {(name + ' [paper]')[:26]:<26} {d['os'][:22]:<22} {d['cpu'][:36]:<36} {d['memory']:>8}")
    here = local_device()
    print(
        f"  {(args.label + ' [ours]')[:26]:<26} {here['os'][:22]:<22} "
        f"{here['cpu'][:36]:<36} {here['memory']:>8}"
    )
    print()

    print(f"Table IV -- primitive execution time (ms) on {args.label}")
    print(
        f"{'op':<13}{'description':<40}{'10 runs':>11}{f'{args.iterations} runs':>12}"
        f"{'paper user':>12}{'paper srv':>11}"
    )

    def cell(value, width):
        return f"{value:>{width}.4f}" if value is not None else f"{'-':>{width}}"

    for op, desc in DESCRIPTIONS.items():
        paper = PAPER_PRIMITIVES.get(op, {})
        print(
            f"{op:<13}{desc:<40}{paper_style[op]:>11.4f}{stable[op]:>12.4f}"
            f"{cell(paper.get('user'), 12)}{cell(paper.get('server'), 11)}"
        )
    print(
        f"{'Tbp':<13}{'bilinear pairing (not used)':<40}{'-':>11}{'-':>12}"
        f"{PAPER_PRIMITIVES['Tbp']['user']:>12.4f}{PAPER_PRIMITIVES['Tbp']['server']:>11.4f}"
    )

    path = save_json(
        f"primitives_{args.label}.json",
        {
            "label": args.label,
            "device": local_device(),
            "machine": machine_info(),
            "iterations": args.iterations,
            "ms_10_runs": paper_style,
            "ms": stable,
        },
    )
    print(f"\nSaved {os.path.relpath(path)}")
