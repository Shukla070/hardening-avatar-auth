"""Avatar-to-avatar authentication (IV-D), including impersonation and replay attempts."""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from conftest import wait_in_scene

import mobile_client_sim as client
from avatar_sim import AvatarConfig, capture_appearance, forge_appearance
from crypto_utils import ECCurveSim


def run_pair(alice, bob, before_initiate=None):
    """Bob listens, Alice initiates; returns (alice_result, bob_result)."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        bob_future = pool.submit(client.run_interact, bob.interact_args("--listen"))
        assert wait_in_scene(bob.server, bob.avt)
        if before_initiate:
            before_initiate()
        alice_result = client.run_interact(alice.interact_args("--peer", bob.avt))
        return alice_result, bob_future.result(timeout=60)


def test_honest_avatars_agree_on_session_key(make_user):
    alice, bob = make_user(), make_user()
    a, b = run_pair(alice, bob)
    assert a and b
    assert a["SK_ij"] == b["SK_ij"]


def test_repeated_interactions_use_fresh_keys(make_user):
    alice, bob = make_user(), make_user()
    first, _ = run_pair(alice, bob)
    second, _ = run_pair(alice, bob)
    assert first["SK_ij"] != second["SK_ij"]


def test_forged_appearance_in_scene_is_detected(make_user):
    """An adversary renders a near-perfect deepfake of Bob where Alice looks."""
    alice, bob = make_user(), make_user()
    bob_avatar = AvatarConfig.from_dict(client.load_client_db()[bob.profile]["avatar"])

    def deepfake():
        forged = forge_appearance(bob_avatar, rel_error=0.001, seed=9)
        requests.put(f"http://{bob.server}/api/scene/{bob.avt}", json=forged.to_dict())

    a, _ = run_pair(alice, bob, before_initiate=deepfake)
    assert not a  # FI'_j recomputed from the forged capture does not match Bob's commitment


def steal(server_addr, to, msg_type, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        r = requests.get(
            f"http://{server_addr}/api/channel/recv", params={"to": to, "type": msg_type, "since": 0}
        )
        if r.status_code == 200:
            return r.json()
        time.sleep(0.02)
    raise AssertionError(f"no {msg_type} to steal")


def test_interceptor_cannot_answer_as_peer(make_user):
    """Mallory controls the channel and a perfect visual clone of Bob, but not Bob's secrets."""
    alice, bob = make_user(), make_user()
    assert bob.login()  # Bob is online, so SS_j issues D3
    bob_local = client.load_client_db()[bob.profile]
    requests.put(f"http://{bob.server}/api/scene/{bob.avt}", json=bob_local["avatar"])
    url = f"http://{bob.server}/api/channel/send"

    with ThreadPoolExecutor(max_workers=1) as pool:
        alice_future = pool.submit(client.run_interact, alice.interact_args("--peer", bob.avt))
        steal(bob.server, bob.avt, "request")
        img_alice = capture_appearance(
            AvatarConfig.from_dict(requests.get(f"http://{bob.server}/api/scene/{alice.avt}").json())
        )
        requests.post(
            url,
            json={
                "to": alice.avt,
                "from": bob.avt,
                "type": "reply",
                "body": {"Img_i": img_alice.hex(), "HID_j": bob_local["HID_i"], "avt_j": bob.avt},
            },
        )
        steal(bob.server, bob.avt, "auth1")
        x7 = ECCurveSim.generate_private_key()
        D7 = ECCurveSim.point_to_bytes(ECCurveSim.derive_public_key(x7))
        requests.post(
            url,
            json={
                "to": alice.avt,
                "from": bob.avt,
                "type": "auth2",
                "body": {"D7": D7.hex(), "MS6": os.urandom(32).hex(), "T5": str(time.time())},
            },
        )
        assert not alice_future.result(timeout=60)


def test_notification_requires_session_tag(make_user):
    alice, bob = make_user(), make_user()
    assert alice.login() and bob.login()
    resp = requests.post(
        f"http://{alice.server}/api/interact/notify",
        json={"avt_i": alice.avt, "avt_j": bob.avt, "T": str(time.time()), "tag": os.urandom(32).hex()},
    )
    assert resp.status_code == 401


def test_notification_to_offline_peer_rejected(make_user):
    alice, bob = make_user(), make_user()  # bob registered but never logged in
    session = alice.login()
    T = str(time.time())
    tag = client.h(session["SK"], "notify", alice.avt, bob.avt, T).hex()
    resp = requests.post(
        f"http://{alice.server}/api/interact/notify",
        json={"avt_i": alice.avt, "avt_j": bob.avt, "T": T, "tag": tag},
    )
    assert resp.status_code == 404


def test_ms5_replay_cache():
    T = str(time.time())
    value = os.urandom(32).hex()
    assert not client.seen_before("AvtReplay", value, T)
    assert client.seen_before("AvtReplay", value, T)


def test_missing_peer_fails_cleanly(make_user):
    alice = make_user()
    assert not client.run_interact(alice.interact_args("--peer", "AvtNobody"))


def test_interact_requires_exactly_one_role(make_user):
    alice = make_user()
    assert not client.run_interact(alice.interact_args())


def test_perfect_copy_takeover_is_rejected(make_user, live_server):
    """
    Demo attack 'takeover': the victim's look in the scene is byte-for-byte
    genuine and the attacker receives every message meant for the victim.
    Without the victim's secrets its step-5 proof is a guess, so it fails.
    """
    alice, bob = make_user(), make_user()
    assert bob.login()
    bob_avatar = client.load_client_db()[bob.profile]["avatar"]
    requests.put(f"http://{live_server}/api/scene/{bob.avt}", json=bob_avatar)  # pixel-perfect
    armed = requests.post(f"http://{live_server}/api/attack/takeover", json={"avt": bob.avt}).json()
    assert armed["verdict"] == "armed"

    assert not client.run_interact(alice.interact_args("--peer", bob.avt))
    # The real Bob never saw the request: the attacker intercepted it
    r = requests.get(
        f"http://{live_server}/api/channel/recv", params={"to": bob.avt, "type": "request", "since": 0}
    )
    assert r.status_code == 204
