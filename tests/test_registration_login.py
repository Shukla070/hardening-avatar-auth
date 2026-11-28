"""Registration (IV-B) and login & authentication (IV-C), including Section V attack cases."""

import pytest
import requests

import mobile_client_sim as client
import server
from avatar_sim import AvatarConfig, capture_appearance
from crypto_utils import h


@pytest.fixture
def spy_posts(monkeypatch):
    """Records every JSON body the client POSTs."""
    sent = []
    real = requests.post

    def spy(url, json=None, **kw):
        sent.append((url, json))
        return real(url, json=json, **kw)

    monkeypatch.setattr(client.requests, "post", spy)
    return sent


def post(server_addr, path, body):
    return requests.post(f"http://{server_addr}{path}", json=body)


# ---------------- Initialization ----------------


def test_public_params(live_server):
    params = requests.get(f"http://{live_server}/api/params").json()
    assert params["SID_j"] == server.SID_J
    assert "BEGIN PUBLIC KEY" in params["PK_SSj"]


# ---------------- Registration ----------------


def test_registration_stores_only_paper_values(make_user):
    user = make_user()
    rec = server.find_record_by_avatar(server.load_db(), user.avt)
    # the paper's five values -- Img_i itself is never stored -- plus R2's pseudonym,
    # which the repair derives from two of them and so adds nothing a breach did not have
    assert set(rec) == {"avt_i", "RID_i", "D1", "FI_i", "x3", "P_cur", "slots"}
    assert (
        rec["P_cur"] == server.initial_pseudonym(bytes.fromhex(rec["RID_i"]), bytes.fromhex(rec["D1"])).hex()
    )
    local = client.load_client_db()[user.profile]
    assert not {"ID_i", "PW_i", "BIO_i", "sk_i"} & set(local)  # sk_i only as enc_sk_i
    # FI_i = h(Img_i || x3) over the avatar the server captured
    img = capture_appearance(AvatarConfig.from_dict(local["avatar"]))
    assert h(img, bytes.fromhex(rec["x3"])).hex() == rec["FI_i"]


def test_blockchain_holds_only_hid_and_pk(make_user, live_server):
    user = make_user()
    hid = client.load_client_db()[user.profile]["HID_i"]
    entry = requests.get(f"http://{live_server}/api/blockchain/{hid}").json()
    assert set(entry) == {"HID", "PK"}


def test_duplicate_avatar_rejected(make_user, live_server):
    first = make_user()
    clone = make_user(register=False)
    clone.avt = first.avt  # Sybil / clone registration of the same avatar
    assert not clone.register()


@pytest.mark.parametrize(
    "body",
    [
        {"HID_i": "aa"},
        {"HID_i": "aa", "PK_i": "not a key", "avt_i": "X", "avatar": AvatarConfig.from_seed(1).to_dict()},
        {"HID_i": "aa", "PK_i": "k", "avt_i": "X", "avatar": {"geometry": {}}},
    ],
)
def test_malformed_registration_writes_nothing(live_server, body):
    before = len(server.load_db())
    assert post(live_server, "/api/register", body).status_code == 400
    assert len(server.load_db()) == before


# ---------------- Login & authentication ----------------


def test_login_establishes_shared_session_key(make_user):
    user = make_user()
    session = user.login()
    assert session
    assert server.load_sessions()[user.avt]["SK"] == session["SK"].hex()


def test_login_message_is_anonymous_and_unlinkable(make_user, spy_posts):
    user = make_user()
    assert user.login()
    first = spy_posts[-1][1]
    assert user.login()
    second = spy_posts[-1][1]
    assert set(first) == {"MS1", "MS2", "T1"}  # no HID_i on the wire
    assert all(first[k] != second[k] for k in first)


def test_wrong_password_fails_locally(make_user, spy_posts):
    user = make_user()
    assert not user.login(pw="wrong")
    assert not any(url.endswith("/api/login") for url, _ in spy_posts)  # never reaches the server


def test_wrong_biometric_fails(make_user):
    user = make_user()
    assert not user.login(bio_seed=999_999)


def test_replayed_login_rejected(make_user, spy_posts, live_server):
    user = make_user()
    assert user.login()
    msg1 = spy_posts[-1][1]
    resp = post(live_server, "/api/login", msg1)
    assert resp.status_code == 401 and "Replayed" in resp.json()["error"]


@pytest.mark.parametrize("field", ["MS1", "MS2"])
def test_tampered_login_rejected(make_user, monkeypatch, field):
    user = make_user()
    real = requests.post

    def tamper(url, json=None, **kw):
        if url.endswith("/api/login"):
            b = bytearray.fromhex(json[field])
            b[0] ^= 1
            json = dict(json, **{field: b.hex()})
        return real(url, json=json, **kw)

    monkeypatch.setattr(client.requests, "post", tamper)
    assert not user.login()


def test_stale_timestamp_rejected(make_user, spy_posts, live_server, monkeypatch):
    user = make_user()
    assert user.login()
    msg1 = spy_posts[-1][1]
    monkeypatch.setattr(server, "TS_WINDOW", -1)  # every T1 is now outside the window
    resp = post(live_server, "/api/login", msg1)
    assert resp.status_code == 401 and "expired" in resp.json()["error"]


def test_malformed_login_is_400(live_server):
    assert post(live_server, "/api/login", {"MS1": "zz"}).status_code == 400


def test_simultaneous_registrations_and_logins_are_all_kept(make_user):
    """The server stores data in JSON files; concurrent requests must not overwrite each other."""
    from concurrent.futures import ThreadPoolExecutor

    users = [make_user(register=False) for _ in range(6)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        assert all(pool.map(lambda u: u.register(), users))
    db_avatars = {rec["avt_i"] for rec in server.load_db().values()}
    assert all(u.avt in db_avatars for u in users)

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert all(pool.map(lambda u: u.login(), users))
    sessions = server.load_sessions()
    assert all(u.avt in sessions for u in users)
