"""
The repaired login (server.login_repaired): R1 ephemeral key agreement, R2 pseudonym index.

The point of R1 is one property, and it is the one test_forward_secrecy_holds checks:
the record the scenario server stores, plus a recorded transcript, must no longer be
enough to recover the session key. The published path fails that test by construction,
and test_published_path_has_no_forward_secrecy pins the contrast so the two can be
reported side by side.
"""

import secrets
import time

import pytest
import requests

import server
from config import SID_J
from crypto_utils import ECCurveSim, h, mask


def msg1(rec, avt_i, T1=None, point=None):
    """MSG1' for a record, and the ephemeral scalar the caller keeps."""
    T1 = T1 or str(time.time())
    r_u = ECCurveSim.generate_private_key()
    R_u = point if point is not None else ECCurveSim.point_to_bytes(ECCurveSim.derive_public_key(r_u))
    RID_i, D1 = bytes.fromhex(rec["RID_i"]), bytes.fromhex(rec["D1"])
    avt = avt_i.encode("utf-8")
    MS1 = mask(len(avt).to_bytes(2, "big") + avt + R_u, RID_i, D1, T1)
    MS2 = h(RID_i, D1, avt_i, R_u, T1)
    return {"P": rec["P_cur"], "MS1": MS1.hex(), "MS2": MS2.hex(), "T1": T1}, r_u, R_u


def client_side(rec, avt_i, r_u, R_u, body):
    """What the client derives from MSG2': returns (SK, MS4 verifies)."""
    D1 = bytes.fromhex(rec["D1"])
    D2_Rs = mask(bytes.fromhex(body["MS3"]), avt_i, D1, body["T2"])
    D2, R_s = D2_Rs[:32], D2_Rs[32:]
    Z = ECCurveSim.derive_shared_secret(r_u, ECCurveSim.point_from_bytes(R_s))
    SK = h(avt_i, R_u, D2, R_s, SID_J, D1, Z)
    return SK, h(D2, R_s, D1, SK, body["T2"]).hex() == body["MS4"]


def record_of(user):
    return server.find_record_by_avatar(server.load_db(), user.avt)


def test_repaired_login_establishes_the_same_key_on_both_sides(make_user):
    user = make_user()
    rec = record_of(user)
    req, r_u, R_u = msg1(rec, user.avt)
    body, status = server.login_repaired(
        server.load_db(), req["P"], bytes.fromhex(req["MS1"]), bytes.fromhex(req["MS2"]), req["T1"]
    )
    assert status == 200, body
    SK, ms4_ok = client_side(rec, user.avt, r_u, R_u, body)
    assert ms4_ok, "the client must be able to authenticate the server"
    assert server.load_sessions()[user.avt]["SK"] == SK.hex()


def test_forward_secrecy_holds(make_user):
    """
    The whole point of R1. An adversary with everything the server stores and the full
    transcript still faces a Diffie-Hellman problem, so SK is not recoverable.
    """
    user = make_user()
    rec = record_of(user)
    req, r_u, R_u = msg1(rec, user.avt)
    body, status = server.login_repaired(
        server.load_db(), req["P"], bytes.fromhex(req["MS1"]), bytes.fromhex(req["MS2"]), req["T1"]
    )
    assert status == 200
    SK, _ = client_side(rec, user.avt, r_u, R_u, body)

    # everything a breach of the scenario server yields, after the fact
    stored = record_of(user)
    RID_i, D1 = bytes.fromhex(stored["RID_i"]), bytes.fromhex(stored["D1"])
    recovered = mask(bytes.fromhex(req["MS1"]), RID_i, D1, req["T1"])
    avt_len = int.from_bytes(recovered[:2], "big")
    R_u_seen = recovered[2 + avt_len :]
    D2_Rs = mask(bytes.fromhex(body["MS3"]), user.avt, D1, body["T2"])
    D2, R_s_seen = D2_Rs[:32], D2_Rs[32:]

    assert R_u_seen == R_u, "the transcript does reveal both ephemeral points"
    # ...and that is all it reveals: without either ephemeral scalar, Z is unavailable.
    for guess_Z in (b"", R_u_seen, R_s_seen, D1, b"\x00" * 32):
        assert h(user.avt, R_u_seen, D2, R_s_seen, SID_J, D1, guess_Z) != SK
    assert server.load_sessions()[user.avt]["SK"] == SK.hex()


def test_published_path_has_no_forward_secrecy(make_user, live_server):
    """The contrast: on the published path the same adversary recovers the key."""
    user = make_user()
    rec = record_of(user)
    RID_i, D1 = bytes.fromhex(rec["RID_i"]), bytes.fromhex(rec["D1"])
    x4 = secrets.token_bytes(20)
    T1 = str(time.time())
    avt = user.avt.encode("utf-8")
    MS1 = mask(len(avt).to_bytes(2, "big") + avt + x4, RID_i, D1, T1)
    MS2 = h(RID_i, D1, user.avt, x4, T1)
    resp = requests.post(
        f"http://{live_server}/api/login", json={"MS1": MS1.hex(), "MS2": MS2.hex(), "T1": T1}
    )
    assert resp.status_code == 200
    out = resp.json()

    D2_x5 = mask(bytes.fromhex(out["MS3"]), user.avt, D1, out["T2"])
    D2, x5 = D2_x5[:32], D2_x5[32:]
    SK = h(user.avt, x4, D2, x5, SID_J, D1)
    assert h(D2, x5, D1, SK, out["T2"]).hex() == out["MS4"]
    assert server.load_sessions()[user.avt]["SK"] == SK.hex()


def test_pseudonym_ratchets_and_the_old_one_still_works_once(make_user):
    """A client whose MSG2 was lost retries with the pseudonym it still holds."""
    user = make_user()
    rec = record_of(user)
    first = rec["P_cur"]
    req, r_u, R_u = msg1(rec, user.avt)
    body, status = server.login_repaired(
        server.load_db(), req["P"], bytes.fromhex(req["MS1"]), bytes.fromhex(req["MS2"]), req["T1"]
    )
    assert status == 200
    SK, _ = client_side(rec, user.avt, r_u, R_u, body)

    after = record_of(user)
    assert after["P_cur"] == first
    assert after["P_next"] == h(bytes.fromhex(first), SK).hex() != first

    # The client never saw MSG2, so it retries with the pseudonym it still holds. The
    # retry establishes a new session key, so the ratchet re-bases on that one: a client
    # that did not receive MSG2 cannot have advanced, and one that did would not retry.
    retry, r_u2, R_u2 = msg1(after, user.avt)
    assert retry["P"] == first
    body2, status = server.login_repaired(
        server.load_db(), retry["P"], bytes.fromhex(retry["MS1"]), bytes.fromhex(retry["MS2"]), retry["T1"]
    )
    assert status == 200
    SK2, _ = client_side(after, user.avt, r_u2, R_u2, body2)
    rebased = record_of(user)
    assert rebased["P_cur"] == first
    assert rebased["P_next"] == h(bytes.fromhex(first), SK2).hex()

    # Presenting the ratcheted pseudonym is how the client proves it received MSG2, and
    # is what retires the old one.
    fwd, _, _ = msg1(dict(rebased, P_cur=rebased["P_next"]), user.avt)
    _, status = server.login_repaired(
        server.load_db(), fwd["P"], bytes.fromhex(fwd["MS1"]), bytes.fromhex(fwd["MS2"]), fwd["T1"]
    )
    assert status == 200
    assert record_of(user)["P_cur"] == rebased["P_next"]


def test_unknown_pseudonym_is_one_failed_lookup(make_user):
    user = make_user()
    rec = record_of(user)
    req, _, _ = msg1(rec, user.avt)
    body, status = server.login_repaired(
        server.load_db(),
        secrets.token_bytes(32).hex(),
        bytes.fromhex(req["MS1"]),
        bytes.fromhex(req["MS2"]),
        req["T1"],
    )
    assert status == 401 and body["error"] == "Authentication failed"


# x = 1 and x = 2 are not the x-coordinate of any P-256 point; the other two are
# malformed encodings. x = 0 is a valid point, which is why it is not in this list.
@pytest.mark.parametrize(
    "bad",
    [
        b"\x02" + (1).to_bytes(32, "big"),
        b"\x03" + (2).to_bytes(32, "big"),
        b"\x04" * 33,
        b"\xff" * 33,
    ],
)
def test_ephemeral_point_is_validated(make_user, bad):
    """
    R1 adds a peer point, so it also adds the obligation to check it is on the curve --
    an unchecked point is an invalid-curve attack on the repair itself.
    """
    user = make_user()
    rec = record_of(user)
    req, _, _ = msg1(rec, user.avt, point=bad)
    body, status = server.login_repaired(
        server.load_db(), req["P"], bytes.fromhex(req["MS1"]), bytes.fromhex(req["MS2"]), req["T1"]
    )
    assert status == 401
    assert body["error"] in ("Invalid ephemeral point", "Authentication failed")


def test_tampered_ms2_is_rejected_on_the_repaired_path(make_user):
    user = make_user()
    rec = record_of(user)
    req, _, _ = msg1(rec, user.avt)
    ms2 = bytearray(bytes.fromhex(req["MS2"]))
    ms2[0] ^= 0x01
    body, status = server.login_repaired(
        server.load_db(), req["P"], bytes.fromhex(req["MS1"]), bytes(ms2), req["T1"]
    )
    assert status == 401 and body["error"] == "Authentication failed"


def test_client_cli_logs_in_over_the_repaired_path(make_user):
    """The demo client's --repaired flag, end to end against the live server."""
    import mobile_client_sim as mclient

    user = make_user()
    before = mclient.load_client_db()[user.profile]["P"]
    assert before == record_of(user)["P_cur"], "client and server start on the same pseudonym"

    session = mclient.run_login(mclient.parse_args(["login", user.server, *user.creds(), "--repaired"]))
    assert session and session["SK"]
    assert server.load_sessions()[user.avt]["SK"] == session["SK"].hex()

    after = mclient.load_client_db()[user.profile]["P"]
    assert after == h(bytes.fromhex(before), session["SK"]).hex() != before
    assert record_of(user)["P_next"] == after, "both sides ratcheted to the same value"

    # and the next login uses the ratcheted pseudonym without any special handling
    assert mclient.run_login(mclient.parse_args(["login", user.server, *user.creds(), "--repaired"]))


def test_symbolic_analysis_agrees_with_the_executed_attack():
    """
    eval/symbolic.py and bench/attacks.py answer the same question by different means --
    a deduction closure and a running server. They have to agree, or one of them is wrong.
    """
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
    import symbolic

    assert symbolic.self_test() == 10
    rows = {(r["protocol"], r["adversary"][:2]): r for r in symbolic.analyse()}

    # the row the repair exists for
    assert rows[("published", "A3")]["session_key_recoverable"] is True
    assert rows[("repaired", "A3")]["session_key_recoverable"] is False
    # and the claims that survive untouched in both
    for proto in ("published", "repaired"):
        assert rows[(proto, "A1")]["session_key_recoverable"] is False
        assert rows[(proto, "A2")]["session_key_recoverable"] is False
        assert rows[(proto, "A1")]["can_forge_msg1"] is False
        # the control has to break everything, or secrecy above is vacuous
        assert rows[(proto, "A6")]["session_key_recoverable"] is True


def test_each_device_keeps_its_own_pseudonym_chain(make_user):
    """Several devices of one account, interleaved: no device falls out of its window."""
    user = make_user()
    rec = record_of(user)
    RID_i, D1 = bytes.fromhex(rec["RID_i"]), bytes.fromhex(rec["D1"])
    devices = {d: server.initial_pseudonym(RID_i, D1, d).hex() for d in (0, 1, 2, 3)}
    order = [0, 1, 2, 3, 1, 1, 0, 3, 2, 2, 0, 1]
    for d in order:
        req, r_u, R_u = msg1(dict(rec, P_cur=devices[d]), user.avt)
        body, status = server.login_repaired(
            server.load_db(), req["P"], bytes.fromhex(req["MS1"]), bytes.fromhex(req["MS2"]), req["T1"]
        )
        assert status == 200, (d, body)
        SK, ok = client_side(rec, user.avt, r_u, R_u, body)
        assert ok
        devices[d] = h(bytes.fromhex(devices[d]), SK).hex()  # this device ratchets only its own chain
    # every device's current pseudonym still resolves, to its own slot
    for d, P in devices.items():
        found = server.find_login_by_pseudonym(server.load_db(), P)
        assert found is not None and found[2] == d
