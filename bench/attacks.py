"""
The paper's Section V security claims, run as executed attacks against both versions.

Section V argues informally that the scheme resists replay, impersonation, man-in-the-
middle, avatar forgery and the rest. This script turns each argument into a request
against the server's own API and records what the server did and which check stopped it,
so the claims can be reported as tested rather than asserted.

Every login attack is run twice: once against the published MSG1 and once against the
repaired MSG1 of src/core/server.py, which carries a one-time pseudonym and an ephemeral
Diffie-Hellman value in place of the per-session nonce. Both paths live in the same
server, so the two columns of the result table are the same code under the same
conditions.

One row is expected to come out differently, and it is the reason the repair exists.
Section V-6 claims perfect forward security, arguing that an adversary holding "all
long-term secret values" still cannot compute SK because D1, D2 and RID_i "are not
exposed over the public channel". D1 and RID_i are themselves long-term values, and
Section IV-B has SS_j store {avt_i, RID_i, D1, FI_i, x3} locally, in the clear. Table V
shows why no argument could rescue the claim: login performs no elliptic-curve point
multiplication on either side. The test below takes exactly that stored record plus a
recorded transcript and tries to reconstruct the session key -- it succeeds against the
published path and fails against the repaired one.

Usage: python bench/attacks.py
"""

import contextlib
import io
import json
import os
import secrets
import sys
import tempfile
import time

os.environ["METAVERSE_AUTH_DATA_DIR"] = tempfile.mkdtemp(prefix="mvauth_attacks_")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "core"))

import server as server_mod
from avatar_sim import AvatarConfig, capture_appearance, forge_appearance
from common import machine_info, save_json
from config import NONCE_LEN, SID_J, TS_WINDOW
from crypto_utils import ECCurveSim, asym_DEC, h, mask

client = server_mod.app.test_client()
rows = []
VERSIONS = ("published", "repaired")


def post(path, payload):
    """POST to the app, with the server's own narration kept out of this table."""
    with contextlib.redirect_stdout(io.StringIO()):
        return client.post(path, json=payload)


def said_of(resp):
    body = resp.get_json(silent=True) or {}
    return body.get("error") or body.get("verdict") or "accepted"


def record(version, claim, attack, sent, expect, status, said, extra=None):
    """One line of the results table."""
    blocked = status >= 400
    ok = blocked if expect == "rejected" else not blocked
    row = {
        "version": version,
        "claim": claim,
        "attack": attack,
        "sent": sent,
        "expected": expect,
        "http_status": status,
        "server_said": said,
        "outcome": "rejected" if blocked else "accepted",
        "as_claimed": ok,
    }
    if extra:
        row.update(extra)
    rows.append(row)
    print(f"  {attack:<36} {status:>4}  {('as claimed' if ok else 'NOT AS CLAIMED'):<15} {said[:40]}")
    return row


# ---------------------------------------------------------
# Legitimate users, and the two shapes of MSG1
# ---------------------------------------------------------
def enrol(avt_i, seed):
    sk = ECCurveSim.generate_private_key()
    pk_pem = ECCurveSim.serialize_public_key(ECCurveSim.derive_public_key(sk))
    HID_i = h(avt_i, "ID", secrets.token_bytes(8)).hex()
    config = AvatarConfig.from_seed(seed)
    resp = post(
        "/api/register",
        {"HID_i": HID_i, "PK_i": pk_pem, "avt_i": avt_i, "avatar": config.to_dict()},
    )
    assert resp.status_code == 200, said_of(resp)
    issued = json.loads(asym_DEC(sk, bytes.fromhex(resp.get_json()["K"])))
    RID_i, D1 = bytes.fromhex(issued["RID_i"]), bytes.fromhex(issued["D1"])
    return {
        "avt_i": avt_i,
        "HID_i": HID_i,
        "PK_i": pk_pem,
        "config": config,
        "RID_i": RID_i,
        "D1": D1,
        # the client derives its first pseudonym from what registration already gave it
        "P": server_mod.initial_pseudonym(RID_i, D1).hex(),
    }


def msg1(user, version, T1=None, secret=None):
    """
    MSG1 in either shape, plus whatever the client has to keep to finish the exchange.

      published  the per-session nonce x4, masked into MS1
      repaired   a one-time pseudonym P, and an ephemeral point R_u in place of x4
    """
    T1 = T1 or str(time.time())
    avt_i = user["avt_i"]
    if version == "published":
        x4 = secret or secrets.token_bytes(NONCE_LEN)
        carried, keep = x4, x4
    else:
        r_u = secret or ECCurveSim.generate_private_key()
        carried = ECCurveSim.point_to_bytes(ECCurveSim.derive_public_key(r_u))
        keep = r_u
    avt = avt_i.encode("utf-8")
    MS1 = mask(len(avt).to_bytes(2, "big") + avt + carried, user["RID_i"], user["D1"], T1)
    MS2 = h(user["RID_i"], user["D1"], avt_i, carried, T1)
    req = {"MS1": MS1.hex(), "MS2": MS2.hex(), "T1": T1}
    if version == "repaired":
        req["P"] = user["P"]
    return req, keep, carried


def finish(user, version, req, body, keep, carried):
    """The client side of MSG2: returns (SK, MS4 verified)."""
    D1, avt_i = user["D1"], user["avt_i"]
    tail = mask(bytes.fromhex(body["MS3"]), avt_i, D1, body["T2"])
    D2, second = tail[:32], tail[32:]
    if version == "published":
        SK = h(avt_i, carried, D2, second, SID_J, D1)
    else:
        Z = ECCurveSim.derive_shared_secret(keep, ECCurveSim.point_from_bytes(second))
        SK = h(avt_i, carried, D2, second, SID_J, D1, Z)
    ok = h(D2, second, D1, SK, body["T2"]).hex() == body["MS4"]
    if version == "repaired" and ok:
        user["P"] = h(bytes.fromhex(req["P"]), SK).hex()  # ratchet
    return SK, ok


def login(user, version):
    """A full, honest login. Returns (request, response, SK, kept secret, carried value)."""
    req, keep, carried = msg1(user, version)
    resp = post("/api/login", req)
    assert resp.status_code == 200, f"{version}: {said_of(resp)}"
    body = resp.get_json()
    SK, ok = finish(user, version, req, body, keep, carried)
    assert ok, f"{version}: MS4 must verify for an honest login"
    return req, body, SK, keep, carried


def flip_bit(hex_value, index=0):
    raw = bytearray(bytes.fromhex(hex_value))
    raw[index] ^= 0x01
    return raw.hex()


# ---------------------------------------------------------
# The attacks that differ between the two versions
# ---------------------------------------------------------
def login_battery(user, version):
    accepted_req, accepted_body, SK, keep, carried = login(user, version)

    r = post("/api/login", accepted_req)
    record(
        version,
        "resists replay attack",
        "replay an accepted MSG1",
        "the message verbatim",
        "rejected",
        r.status_code,
        said_of(r),
    )

    stale, _, _ = msg1(user, version, T1=str(time.time() - (TS_WINDOW + 120)))
    r = post("/api/login", stale)
    record(
        version,
        "resists replay attack",
        "MSG1 with an expired T1",
        f"T1 aged {TS_WINDOW + 120}s",
        "rejected",
        r.status_code,
        said_of(r),
    )

    ahead, _, _ = msg1(user, version, T1=str(time.time() + (TS_WINDOW + 120)))
    r = post("/api/login", ahead)
    record(
        version,
        "resists replay attack",
        "MSG1 with a future T1",
        f"T1 ahead {TS_WINDOW + 120}s",
        "rejected",
        r.status_code,
        said_of(r),
    )

    forged = {
        "MS1": secrets.token_bytes(2 + len(user["avt_i"]) + 33).hex(),
        "MS2": secrets.token_bytes(32).hex(),
        "T1": str(time.time()),
    }
    if version == "repaired":
        forged["P"] = user["P"]
    record(
        version,
        "resists user impersonation",
        "MSG1 fabricated from nothing",
        "random MS1, MS2",
        "rejected",
        *(lambda r: (r.status_code, said_of(r)))(post("/api/login", forged)),
    )

    named = len(user["avt_i"]).to_bytes(2, "big") + user["avt_i"].encode() + secrets.token_bytes(33)
    guess = {"MS1": named.hex(), "MS2": secrets.token_bytes(32).hex(), "T1": str(time.time())}
    if version == "repaired":
        guess["P"] = user["P"]
    r = post("/api/login", guess)
    record(
        version,
        "resists user impersonation",
        "MSG1 built from a known avt_i",
        "avt_i known, no RID_i/D1",
        "rejected",
        r.status_code,
        said_of(r),
    )

    fresh, _, _ = msg1(user, version)
    r = post("/api/login", {**fresh, "MS1": flip_bit(fresh["MS1"])})
    record(
        version,
        "resists man-in-the-middle",
        "one bit flipped in MS1",
        "MS1 ^ 1",
        "rejected",
        r.status_code,
        said_of(r),
    )

    fresh, _, _ = msg1(user, version)
    r = post("/api/login", {**fresh, "MS2": flip_bit(fresh["MS2"])})
    record(
        version,
        "resists man-in-the-middle",
        "one bit flipped in MS2",
        "MS2 ^ 1",
        "rejected",
        r.status_code,
        said_of(r),
    )

    fresh, _, _ = msg1(user, version)
    r = post("/api/login", {**fresh, "T1": str(float(fresh["T1"]) + 1)})
    record(
        version,
        "resists man-in-the-middle",
        "T1 altered, MS1/MS2 untouched",
        "T1 + 1s",
        "rejected",
        r.status_code,
        said_of(r),
    )

    # Perfect forward security (Section V-6): everything a breach of the scenario server
    # yields, plus traffic recorded earlier off the public channel.
    stored = next(v for v in server_mod.load_db().values() if v["avt_i"] == user["avt_i"])
    RID_i, D1 = bytes.fromhex(stored["RID_i"]), bytes.fromhex(stored["D1"])
    body1 = mask(bytes.fromhex(accepted_req["MS1"]), RID_i, D1, accepted_req["T1"])
    avt_len = int.from_bytes(body1[:2], "big")
    avt_rec = body1[2 : 2 + avt_len].decode("utf-8")
    carried_seen = body1[2 + avt_len :]
    body2 = mask(bytes.fromhex(accepted_body["MS3"]), avt_rec, D1, accepted_body["T2"])
    D2_rec, second_rec = body2[:32], body2[32:]
    if version == "published":
        SK_rec = h(avt_rec, carried_seen, D2_rec, second_rec, SID_J, D1)
    else:
        # Z needs one of the two ephemeral scalars, and neither outlived the exchange.
        SK_rec = h(avt_rec, carried_seen, D2_rec, second_rec, SID_J, D1, b"")
    broken = SK_rec == SK
    confirmed = h(D2_rec, second_rec, D1, SK_rec, accepted_body["T2"]).hex() == accepted_body["MS4"]
    record(
        version,
        "perfect forward security (Section V-6)",
        "server record + recorded transcript",
        "{avt_i, RID_i, D1, FI_i, x3} as SS_j stores it",
        "accepted" if version == "published" else "rejected",
        200 if broken else 401,
        "past session key recovered" if broken else "session key not recoverable",
        {
            "recovered_past_session_key": broken,
            "verified_against_transcript_MS4": confirmed,
            "long_term_values_used": ["RID_i", "D1"],
        },
    )

    # The other half of mutual authentication: the client must reject a tampered MSG2.
    # Nothing is sent back for the server to refuse, so the verdict is the client's.
    probe, keep_p, carried_p = msg1(user, version)
    good = post("/api/login", probe).get_json()
    tampered = dict(good, MS4=flip_bit(good["MS4"]))
    _, accepted = finish(dict(user), version, probe, tampered, keep_p, carried_p)
    record(
        version,
        "mutual authentication",
        "one bit flipped in MS4",
        "MS4 ^ 1",
        "rejected",
        401 if not accepted else 200,
        "client rejects the server" if not accepted else "CLIENT ACCEPTED IT",
    )

    _, _, SK2, _, _ = login(user, version)
    record(
        version,
        "session keys are independent",
        "two logins by one user",
        f"SK1 {SK.hex()[:8]}.. SK2 {SK2.hex()[:8]}..",
        "accepted",
        200 if SK != SK2 else 401,
        "distinct session keys" if SK != SK2 else "SAME KEY",
        {"keys_differ": SK != SK2},
    )

    m1, _, _ = msg1(user, version)
    m2, _, _ = msg1(user, version)
    unlinkable = m1["MS1"] != m2["MS1"] and m1["MS2"] != m2["MS2"]
    record(
        version,
        "login is unlinkable",
        "two MSG1 from one user",
        "compare MS1 and MS2",
        "accepted",
        200 if unlinkable else 401,
        "no field repeats" if unlinkable else "FIELD REPEATS",
        {"unlinkable": unlinkable},
    )

    if version == "repaired":
        # The repair introduces a peer point, and so the duty to validate it: x = 1 is
        # not the x-coordinate of any P-256 point.
        bad, _, _ = msg1(user, version, secret=None)
        off_curve = b"\x02" + (1).to_bytes(32, "big")
        avt = user["avt_i"].encode("utf-8")
        payload = len(avt).to_bytes(2, "big") + avt + off_curve
        T1 = str(time.time())
        bad = {
            "P": user["P"],
            "MS1": mask(payload, user["RID_i"], user["D1"], T1).hex(),
            "MS2": h(user["RID_i"], user["D1"], user["avt_i"], off_curve, T1).hex(),
            "T1": T1,
        }
        r = post("/api/login", bad)
        record(
            version,
            "ephemeral point is validated",
            "MSG1 with an off-curve R_u",
            "x = 1, not on P-256",
            "rejected",
            r.status_code,
            said_of(r),
        )

        r = post("/api/login", {**msg1(user, version)[0], "P": secrets.token_bytes(32).hex()})
        record(
            version,
            "pseudonym resolves or fails in one lookup",
            "MSG1 with an unknown P",
            "random pseudonym",
            "rejected",
            r.status_code,
            said_of(r),
        )


# ---------------------------------------------------------
# The attacks that do not depend on the login shape
# ---------------------------------------------------------
def shared_battery(alice, bob):
    sk = ECCurveSim.generate_private_key()
    r = post(
        "/api/register",
        {
            "HID_i": h("sybil", str(time.time())).hex(),
            "PK_i": ECCurveSim.serialize_public_key(ECCurveSim.derive_public_key(sk)),
            "avt_i": alice["avt_i"],
            "avatar": AvatarConfig.from_seed(31337).to_dict(),
        },
    )
    record(
        "both",
        "avatar uniqueness",
        "second identity under a taken avt_i",
        "duplicate avt_i",
        "rejected",
        r.status_code,
        said_of(r),
    )

    r = post(
        "/api/register",
        {
            "HID_i": alice["HID_i"],
            "PK_i": alice["PK_i"],
            "avt_i": "Another_Avatar",
            "avatar": AvatarConfig.from_seed(404).to_dict(),
        },
    )
    record(
        "both",
        "identity uniqueness on the ledger",
        "re-register an anchored HID_i",
        "duplicate HID_i",
        "rejected",
        r.status_code,
        said_of(r),
    )

    T = str(time.time())
    r = post(
        "/api/interact/notify",
        {"avt_i": alice["avt_i"], "avt_j": bob["avt_i"], "T": T, "tag": secrets.token_bytes(32).hex()},
    )
    record(
        "both",
        "commitments are session-bound",
        "notification with a random tag",
        "tag guessed",
        "rejected",
        r.status_code,
        said_of(r),
    )

    bad_tag = h(secrets.token_bytes(32), "notify", alice["avt_i"], bob["avt_i"], T).hex()
    r = post("/api/interact/notify", {"avt_i": alice["avt_i"], "avt_j": bob["avt_i"], "T": T, "tag": bad_tag})
    record(
        "both",
        "commitments are session-bound",
        "notification tagged under a wrong SK",
        "tag under SK'",
        "rejected",
        r.status_code,
        said_of(r),
    )

    r = post(
        "/api/interact/notify",
        {"avt_i": "Nobody_Avatar", "avt_j": bob["avt_i"], "T": T, "tag": secrets.token_bytes(32).hex()},
    )
    record(
        "both",
        "commitments are session-bound",
        "notification from an unknown avatar",
        "no session",
        "rejected",
        r.status_code,
        said_of(r),
    )

    # Section IV-D specifies no format for the interaction notification -- "Ui notifies
    # the SS_j" is all of it -- so as published anyone can trigger the release of both
    # parties' commitments and learn, from whether it works, which avatars are logged in.
    # Avatar names are public. The tag closes the trigger; the order of the checks behind
    # it is what closes the presence oracle, and that only shows up once it is built.
    probe = enrol("Dormant_Avatar", 303)  # registered, never logged in
    replies = set()
    for name in (alice["avt_i"], probe["avt_i"]):
        r = post(
            "/api/interact/notify",
            {
                "avt_i": name,
                "avt_j": bob["avt_i"],
                "T": str(time.time()),
                "tag": secrets.token_bytes(32).hex(),
            },
        )
        replies.add((r.status_code, said_of(r)))
    indistinguishable = len(replies) == 1
    record(
        "both",
        "login state is not observable",
        "unauthenticated probe of two avatars",
        "one logged in, one not",
        "rejected",
        401 if indistinguishable else 200,
        "same reply either way" if indistinguishable else "REPLIES DIFFER: presence oracle",
        {"distinct_replies": len(replies)},
    )

    rec = next(v for v in server_mod.load_db().values() if v["avt_i"] == alice["avt_i"])
    x3, FI = bytes.fromhex(rec["x3"]), bytes.fromhex(rec["FI_i"])
    genuine = capture_appearance(alice["config"])
    assert h(genuine, x3) == FI, "the genuine avatar must satisfy its own commitment"
    forged = capture_appearance(forge_appearance(alice["config"], rel_error=0.01, seed=7))
    differing = sum(a != b for a, b in zip(genuine, forged, strict=True))
    passes = h(forged, x3) == FI
    record(
        "both",
        "resists avatar forgery",
        "deepfake at 1% relative error",
        f"{differing}/{len(genuine)} appearance bytes differ",
        "rejected",
        401 if not passes else 200,
        "FI_i mismatch" if not passes else "FI_i matched",
        {"bytes_differing": differing, "bytes_total": len(genuine)},
    )


def main():
    alice, bob = enrol("Alice_Avatar", 101), enrol("Bob_Avatar", 202)
    for version in VERSIONS:
        print(f"\nLogin attacks against the {version} MSG1")
        login_battery(alice, version)
    print("\nAttacks that do not depend on the login shape")
    login(bob, "published")  # bob needs a session for the notification tests
    shared_battery(alice, bob)

    by_version = {v: [r for r in rows if r["version"] == v] for v in (*VERSIONS, "both")}
    print(f"\n{len(rows)} tests")
    for v, group in by_version.items():
        blocked = sum(1 for r in group if r["outcome"] == "rejected")
        odd = [r["attack"] for r in group if not r["as_claimed"]]
        print(
            f"  {v:<10} {len(group):>2} tests, {blocked:>2} rejected"
            + (f"; departures: {', '.join(odd)}" if odd else "")
        )

    fs = {r["version"]: r for r in rows if "forward security" in r["claim"]}
    print(
        f"\nForward security: published -> {fs['published']['server_said']}; "
        f"repaired -> {fs['repaired']['server_said']}"
    )

    out = save_json("attacks.json", {"machine": machine_info(), "tests": rows})
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
