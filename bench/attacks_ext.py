"""Attacks added in the revision (reviewer R1.3): the hardened login against server
compromise, session-key compromise, man-in-the-middle, MSG2 replay and reflection,
degenerate points, stale pseudonyms and biometric leakage, each next to the published one.

Two rows are EXPECTED to show the attack succeeding, because no design whose long-term
secret is a value shared with the server can prevent them: with SS_j's stored record an
attacker can answer as SS_j, and can log in as the user. The paper states them as the
residual risk; forward secrecy protects the sessions before the breach, not after.

The biometric-leakage row is executed against the real face fuzzy extractor: from the
public helper data alone the enrolled bits lie in a coset of 2^k values, so an attacker
holding the device's stored values and the password recovers r_i without the face.

Usage: python bench/attacks_ext.py
"""

import os
import secrets
import sys
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import attacks as A  # noqa: E402
import numpy as np  # noqa: E402
from attacks import SID_J, ECCurveSim, h, mask, record  # noqa: E402
from common import machine_info, save_json  # noqa: E402


def stored(user):
    import server as server_mod

    rec = next(v for v in server_mod.load_db().values() if v["avt_i"] == user["avt_i"])
    return bytes.fromhex(rec["RID_i"]), bytes.fromhex(rec["D1"]), rec


def forge_msg2(user_req, RID_i, D1, avt_i, version):
    """An attacker holding SS_j's record answers a user's MSG1 as SS_j would."""
    body1 = mask(bytes.fromhex(user_req["MS1"]), RID_i, D1, user_req["T1"])
    n = int.from_bytes(body1[:2], "big")
    carried = body1[2 + n :]
    T2 = str(time.time())
    if version == "published":
        second = secrets.token_bytes(len(carried))
        D2 = h(avt_i, SID_J, second)
        SK = h(avt_i, carried, D2, second, SID_J, D1)
    else:
        r_s = ECCurveSim.generate_private_key()
        second = ECCurveSim.point_to_bytes(ECCurveSim.derive_public_key(r_s))
        Z = ECCurveSim.derive_shared_secret(r_s, ECCurveSim.point_from_bytes(carried))
        D2 = h(avt_i, SID_J, second)
        SK = h(avt_i, carried, D2, second, SID_J, D1, Z)
    return {"MS3": mask(D2 + second, avt_i, D1, T2).hex(), "MS4": h(D2, second, D1, SK, T2).hex(), "T2": T2}, SK


def battery(user, version):
    RID_i, D1, rec = stored(user)

    # 1. server record -> log in as the user (residual)
    attacker = dict(user, RID_i=RID_i, D1=D1)
    if version == "repaired":
        attacker["P"] = rec.get("P_next") or rec["P_cur"]
    req, keep, carried = A.msg1(attacker, version)
    r = A.post("/api/login", req)
    if r.status_code == 200 and version == "repaired":
        A.finish(attacker, version, req, r.get_json(), keep, carried)
        user["P"] = attacker["P"]  # keep the honest client in step for the next tests
    record(version, "server compromise (residual risk)", "server record -> log in as the user",
           "MSG1 built from SS_j's RID_i, D1", "accepted", r.status_code, A.said_of(r))

    # 2. server record -> pose as SS_j to the user (residual)
    req, keep, carried = A.msg1(user, version)
    fake, _ = forge_msg2(req, RID_i, D1, user["avt_i"], version)
    _, ok = A.finish(dict(user), version, req, fake, keep, carried)
    record(version, "server compromise (residual risk)", "server record -> pose as SS_j",
           "MSG2 forged from SS_j's record", "accepted", 200 if ok else 401,
           "client accepts the fake server" if ok else "client rejects")

    # 3. known session key: SK of one session gives nothing for the next
    _, body1, SK1, _, _ = A.login(user, version)
    req2, body2, SK2, _, carried2 = A.login(user, version)
    guess = h(SK1, body2["MS3"], body2["T2"])  # any function of SK1 and the new transcript
    record(version, "known-session-key security", "SK of an earlier session revealed",
           "SK1 + transcript of session 2", "rejected", 401 if SK2 not in (SK1, guess) else 200,
           "session 2 key independent of SK1" if SK2 not in (SK1, guess) else "LINKED")

    # 4. man in the middle: modify MS3 in flight
    req, keep, carried = A.msg1(user, version)
    good = A.post("/api/login", req).get_json()
    bad = dict(good, MS3=A.flip_bit(good["MS3"], 5))
    _, ok = A.finish(dict(user), version, req, bad, keep, carried)
    record(version, "man in the middle", "one bit flipped in MS3", "MS3 ^ 1 at byte 5",
           "rejected", 200 if ok else 401, "client rejects" if not ok else "CLIENT ACCEPTED IT")

    # 5. replay an old MSG2 to a new session
    req, keep, carried = A.msg1(user, version)
    _, ok = A.finish(dict(user), version, req, body1, keep, carried)
    record(version, "replay of MSG2", "MSG2 of an earlier session", "old {MS3, MS4, T2}",
           "rejected", 200 if ok else 401, "client rejects" if not ok else "CLIENT ACCEPTED IT")

    # 6. reflection: the user's own MSG1 handed back as MSG2
    req, keep, carried = A.msg1(user, version)
    refl = {"MS3": req["MS1"], "MS4": req["MS2"], "T2": req["T1"]}
    try:
        _, ok = A.finish(dict(user), version, req, refl, keep, carried)
    except (ValueError, TypeError):
        ok = False
    record(version, "reflection", "MSG1 reflected back as MSG2", "MS3 := MS1, MS4 := MS2",
           "rejected", 200 if ok else 401, "client rejects" if not ok else "CLIENT ACCEPTED IT")

    if version == "repaired":
        # 7. degenerate and malformed ephemeral points
        avt = user["avt_i"].encode()
        for label, point in (("all-zero encoding", b"\x00" * 33), ("truncated point", b"\x02" + b"\x11" * 20),
                             ("uncompressed garbage", b"\x04" + secrets.token_bytes(64))):
            T1 = str(time.time())
            payload = len(avt).to_bytes(2, "big") + avt + point
            body = {"P": user["P"], "MS1": mask(payload, user["RID_i"], user["D1"], T1).hex(),
                    "MS2": h(user["RID_i"], user["D1"], user["avt_i"], point, T1).hex(), "T1": T1}
            r = A.post("/api/login", body)
            record(version, "ephemeral point is validated", f"R_u: {label}", label, "rejected",
                   r.status_code, A.said_of(r))

        # 8. a pseudonym two ratchets old
        old = user["P"]
        A.login(user, version)
        A.login(user, version)
        req, _, _ = A.msg1(dict(user, P=old), version)
        r = A.post("/api/login", req)
        record(version, "stale pseudonym", "MSG1 with a pseudonym two ratchets old", "P^(k-2)",
               "rejected", r.status_code, A.said_of(r))


def biometric_leakage():
    """Helper data + the device's stored values + the password, but no face: recover r_i."""
    import biometric_camera
    import cv2
    from crypto_utils import FACE_MAGIC, FACE_SALT_LEN, Gen_FACE, _face_code, xor_bytes

    z = zipfile.ZipFile(os.path.join("data", "datasets", "lfw", "archive.zip"))
    frame = cv2.imdecode(np.frombuffer(z.read(
        "lfw-deepfunneled/lfw-deepfunneled/Colin_Powell/Colin_Powell_0001.jpg"), np.uint8), cv2.IMREAD_COLOR)
    r_i, sigma = Gen_FACE(biometric_camera.template([frame]))
    ID_i, PW_i, avt = "victim", "correct horse", "Victim_Avatar"
    RID_i, D1 = os.urandom(32), os.urandom(32)
    k = h(ID_i, PW_i, r_i)
    HRID, HD1, UG = xor_bytes(RID_i, k), xor_bytes(D1, k), h(RID_i, D1, PW_i, r_i, avt)

    t0 = time.perf_counter()
    code = _face_code()
    GF = code.field
    body = sigma[len(FACE_MAGIC):]
    salt, body = body[:FACE_SALT_LEN], body[FACE_SALT_LEN:]
    sketch = GF(np.unpackbits(np.frombuffer(body[code.n:], dtype=np.uint8))[: code.n])
    msgs = GF(((np.arange(2**code.k)[:, None] >> np.arange(code.k)[::-1]) & 1).astype(np.uint8))
    cands = code.encode(msgs) + sketch  # every bit string consistent with the helper data
    found, trials = None, 0
    import hashlib

    for row in np.asarray(cands):
        trials += 1
        r = hashlib.sha256(np.packbits(row).tobytes() + salt).digest()
        kk = h(ID_i, PW_i, r)
        if h(xor_bytes(HRID, kk), xor_bytes(HD1, kk), PW_i, r, avt) == UG:
            found = r
            break
    dt = time.perf_counter() - t0
    ok = found == r_i
    record("both", "biometric leakage", "helper data + device + password, no face",
           f"enumerate the 2^{code.k} codewords", "accepted", 200 if ok else 401,
           f"r_i recovered after {trials} of {2**code.k} candidates in {dt:.1f} s" if ok else "not recovered",
           {"candidates": 2**code.k, "trials": trials, "seconds": dt})


def main():
    u = A.enrol(f"Ext_{secrets.token_hex(3)}", 303)
    for version in A.VERSIONS:
        print(f"\nExtended attacks against the {version} login")
        battery(u, version)
    print("\nBiometric leakage")
    biometric_leakage()
    out = save_json("attacks_ext.json", {"machine": machine_info(), "tests": A.rows})
    print(f"\n{len(A.rows)} tests; wrote {out}")
    for r in A.rows:
        if not r["as_claimed"]:
            print("  NOT AS EXPECTED:", r["version"], r["attack"])


if __name__ == "__main__":
    main()
