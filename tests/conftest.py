import os
import sys
import tempfile
import threading
import time
import uuid

import pytest

# Isolate all state in a temp dir; must happen before any src module is imported
os.environ["METAVERSE_AUTH_DATA_DIR"] = tempfile.mkdtemp(prefix="metaverse_auth_test_")
SRC = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path[:0] = [os.path.join(SRC, "core"), os.path.join(SRC, "demo")]

import requests
from waitress import create_server

import biometric_sim
import console  # noqa: F401  (adds the demo routes, e.g. /api/attack/*)
import mobile_client_sim as client
import server


@pytest.fixture(scope="session")
def live_server():
    """Runs the Scenario Server on a free local port, as the demo does (waitress); yields 'host:port'."""
    srv = create_server(server.app, host="127.0.0.1", port=0, threads=48)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    yield f"127.0.0.1:{srv.effective_port}"
    srv.close()


@pytest.fixture(autouse=True)
def quiet_sensor(monkeypatch):
    """Low re-scan noise so the ~0.7% FE false-reject rate cannot make tests flaky.
    FE behaviour itself is covered in test_crypto.py and eval/biometric_roc.py."""
    real = biometric_sim.rescan_biometric
    monkeypatch.setattr(client, "rescan_biometric", lambda emb, noise_std=0.005: real(emb, noise_std))


def cli(command, server_addr, *extra):
    return client.parse_args([command, server_addr, *extra])


class User:
    """A freshly registered user with unique names, so tests never collide."""

    def __init__(self, server_addr, bio_seed):
        tag = uuid.uuid4().hex[:8]
        self.server = server_addr
        self.profile, self.id, self.pw, self.avt = f"p_{tag}", f"id_{tag}", f"pw_{tag}", f"Avt_{tag}"
        self.bio_seed = bio_seed

    def creds(self, pw=None):
        return ["--user", self.profile, "--id", self.id, "--pw", pw or self.pw]

    def register(self):
        return client.run_register(
            cli(
                "register", self.server, *self.creds(), "--avatar", self.avt, "--bio-seed", str(self.bio_seed)
            )
        )

    def login(self, pw=None, bio_seed=None):
        extra = ["--bio-seed", str(bio_seed)] if bio_seed is not None else []
        return client.run_login(cli("login", self.server, *self.creds(pw), *extra))

    def interact_args(self, *extra):
        return cli("interact", self.server, *self.creds(), *extra)


_seed = iter(range(100, 10**6))


@pytest.fixture
def make_user(live_server):
    def factory(register=True):
        user = User(live_server, next(_seed))
        if register:
            assert user.register()
        return user

    return factory


def wait_in_scene(server_addr, avt, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        if requests.get(f"http://{server_addr}/api/scene/{avt}").status_code == 200:
            return True
        time.sleep(0.05)
    return False
