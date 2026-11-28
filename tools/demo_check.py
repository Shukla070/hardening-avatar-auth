"""
End-to-end check for the demo
=============================
Starts the scenario server and two device agents on throwaway state, then runs
registration, login, avatar-to-avatar authentication and every attack through
the same HTTP API the browser uses. Complements the pytest suite, which covers
the protocol itself; this covers the web layer around it.

    python tools/demo_check.py
"""

import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = tempfile.mkdtemp(prefix="metaverse_demo_check_")  # throwaway state and logs
S = requests.Session()
S.trust_env = False
# Own ports, so it never talks to a demo you are running on 5000/5101/5102
SP, AP, BP = 5700, 5701, 5702
for _port in (SP, AP, BP):
    with socket.socket() as _s:
        if _s.connect_ex(("127.0.0.1", _port)) == 0:
            sys.exit(f"Port {_port} is in use; stop whatever is running there first.")
procs = []


def spawn(args, log):
    f = open(os.path.join(DATA, log), "w")  # noqa: SIM115 -- stays open for the child process
    env = dict(os.environ, METAVERSE_AUTH_DATA_DIR=DATA)
    kw = {"start_new_session": True} if os.name != "nt" else {}
    p = subprocess.Popen([sys.executable] + args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env, **kw)
    procs.append(p)
    return p


def wait(url, name, timeout=25):
    end = time.time() + timeout
    while time.time() < end:
        try:
            if S.get(url, timeout=2).status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(0.3)
    raise SystemExit(f"{name} never came up ({url})")


def post(port, path, body):
    return S.post(f"http://127.0.0.1:{port}{path}", json=body, timeout=60).json()


def get(port, path):
    return S.get(f"http://127.0.0.1:{port}{path}", timeout=20).json()


def login(port, body, tries=3):
    """Logs in, retrying only a fuzzy-extractor false reject.

    A genuine re-scan is too noisy for the code offset roughly 0.7% of the time
    (README, "Known limitations"), and this script performs several logins per
    run, so without this a clean system fails the check every twenty runs or so.
    A real device asks the user to look again; so does this. Any other refusal --
    wrong password, an impostor's face, a tampered message -- is returned as-is.
    """
    for attempt in range(1, tries + 1):
        r = post(port, "/api/login", body)
        if r.get("ok"):
            return r
        noisy = any(
            "Fuzzy Extractor" in e.get("text", "") for e in r.get("trace", []) if e.get("level") == "error"
        )
        if not noisy:
            return r
        print(f"    [login] re-scan too noisy for the fuzzy extractor, retrying ({attempt}/{tries})")
    return r


def show(tag, trace, levels=("phase", "success", "error"), n=99):
    for e in trace or []:
        if e["level"] in levels:
            print(f"   {tag} [{e['level']:7}] {e['text'][:88]}")


ok = True
try:
    shutil.rmtree(DATA, ignore_errors=True)
    os.makedirs(DATA, exist_ok=True)
    spawn(["src/demo/console.py", "--port", str(SP)], "srv.log")
    wait(f"http://127.0.0.1:{SP}/api/ping", "scenario server")
    spawn(
        [
            "src/demo/device_app.py",
            "--profile",
            "alice",
            "--port",
            str(AP),
            "--server",
            f"127.0.0.1:{SP}",
            "--data-dir",
            DATA,
        ],
        "alice.log",
    )
    spawn(
        [
            "src/demo/device_app.py",
            "--profile",
            "bob",
            "--port",
            str(BP),
            "--server",
            f"127.0.0.1:{SP}",
            "--data-dir",
            DATA,
        ],
        "bob.log",
    )
    wait(f"http://127.0.0.1:{AP}/api/health", "alice device")
    wait(f"http://127.0.0.1:{BP}/api/health", "bob device")
    print("[1] all three processes up")

    r = post(
        AP, "/api/register", {"id": "alice", "pw": "pa", "avatar": "AvtA", "avatar_seed": 77, "bio_seed": 1}
    )
    assert r["ok"], "alice registration failed"
    r2 = post(
        BP, "/api/register", {"id": "bob", "pw": "pb", "avatar": "AvtB", "avatar_seed": 4, "bio_seed": 2}
    )
    assert r2["ok"], "bob registration failed"
    print("[2] both registered")
    show("alice", r["trace"])

    la = login(AP, {"id": "alice", "pw": "pa"})
    lb = login(BP, {"id": "bob", "pw": "pb"})
    assert la["ok"] and lb["ok"], "login failed"
    print(f"[3] both logged in  SK_alice={la['state']['SK'][:20]}…  SK_bob={lb['state']['SK'][:20]}…")
    assert la["state"]["SK"] != lb["state"]["SK"], "session keys must differ per user"

    bad = post(AP, "/api/login", {"id": "alice", "pw": "WRONG"})
    assert not bad["ok"], "wrong password must be refused"
    print("[4] wrong password refused on the device:")
    show("alice", bad["trace"], levels=("error",))
    imp = post(AP, "/api/login", {"id": "alice", "pw": "pa", "bio_seed": 999})
    assert not imp["ok"], "impostor face must be refused"
    print("[5] impostor face refused:")
    show("alice", imp["trace"], levels=("error",))

    login(AP, {"id": "alice", "pw": "pa"})  # re-unlock after the failures

    print("[6] avatar-to-avatar authentication…")
    # Signed-in devices stay in the scene and answer requests on their own
    post(BP, "/api/interact", {"mode": "listen"})
    post(AP, "/api/interact", {"mode": "peer", "peer": "AvtB"})

    def done(s):
        return s["interact"] and s["interact"]["status"] in ("success", "failed")

    end = time.time() + 45
    while time.time() < end:
        a, b = get(AP, "/api/state"), get(BP, "/api/state")
        if done(a) and done(b):
            break
        time.sleep(0.6)
    a, b = get(AP, "/api/state"), get(BP, "/api/state")
    ia, ib = a["interact"], b["interact"]
    print(f"   alice: {ia}")
    print(f"   bob  : {ib}")
    assert ia and ia["status"] == "success", f"initiator failed: {ia}"
    assert ib and ib["status"] == "success", f"responder failed: {ib}"
    assert ia["SK_ij"] == ib["SK_ij"], "SK_ij mismatch!"
    print(f"[7] SK_ij AGREED: {ia['SK_ij'][:32]}…")

    obs = get(SP, "/api/observer")
    print(
        f"[8] observer: {len(obs['blockchain'])} ledger entries, "
        f"{len(obs['server_db'])} server records, "
        f"{len(get(SP, '/api/demo/events')['events'])} protocol events"
    )
    print(f"    server stores per user: {obs['server_fields']}")
    leaked = [f for f in obs["server_fields"] if f in obs["never_stored"]]
    assert not leaked, f"server is storing secrets: {leaked}"
    print(f"    never on the server: {obs['never_stored']}  -> confirmed absent")
    svg = S.get(f"http://127.0.0.1:{AP}/api/avatar.svg?uid=t", timeout=10).text
    assert svg.startswith("<svg") and len(svg) > 600, "avatar render broken"
    print(f"[9] avatar SVG renders ({len(svg)} bytes)")

    console = S.get(f"http://127.0.0.1:{SP}/", timeout=10).text
    assert "Protocol flow" in console and "attack" in console.lower(), "console page broken"
    print(f"[10] console page served ({len(console)} bytes)")

    print("[11] attacks:")
    for kind, body in [
        ("clone", {}),
        ("tamper", {}),
        ("stale", {}),
        ("notify", {}),
        ("replay", {"device": "alice"}),
    ]:
        r = post(SP, f"/api/attack/{kind}", body)
        v = r.get("verdict", r.get("error"))
        print(f"    {kind:<9} -> {v}   ({r.get('server_said', '')[:52]})")
        assert v == "blocked", f"attack '{kind}' was NOT blocked: {r}"

    # Deepfake: put both avatars in the scene, forge one, then authenticate against it.
    df = post(SP, "/api/attack/deepfake", {"avt": "AvtB", "rel_error": 0.01})
    print(f"    deepfake  -> {df['bytes_differing']}/{df['bytes_total']} appearance bytes differ")
    assert df["bytes_differing"] > 0
    post(AP, "/api/interact", {"mode": "peer", "peer": "AvtB"})
    end = time.time() + 45
    while time.time() < end:
        s = get(AP, "/api/state")
        if not s["busy"] and done(s):
            break
        time.sleep(0.6)
    res = get(AP, "/api/state")["interact"]
    print(f"    authentication against the deepfake -> {res['status']}: {res.get('error', '')[:60]}")
    assert res["status"] == "failed", "a deepfaked avatar was accepted!"

    # Perfect copy + intercepted messages: the look is genuine, the secrets are not
    time.sleep(1.5)  # let Bob's device restore its genuine avatar
    tk = post(SP, "/api/attack/takeover", {"avt": "AvtB"})
    assert tk.get("verdict") == "armed", f"takeover not armed: {tk}"
    post(AP, "/api/interact", {"mode": "peer", "peer": "AvtB"})
    end = time.time() + 45
    while time.time() < end:
        s = get(AP, "/api/state")
        if not s["busy"] and done(s) and s["interact"].get("n", 0) >= 3:
            break
        time.sleep(0.6)
    res = get(AP, "/api/state")["interact"]
    print(f"    perfect-copy takeover -> {res['status']}: {res.get('error', '')[:60]}")
    assert res["status"] == "failed", "a perfect-copy impostor was accepted!"
    print("\nALL CHECKS PASSED")
except AssertionError as e:
    ok = False
    print(f"\nFAILED: {e}")
except Exception as e:
    ok = False
    print(f"\nERROR: {type(e).__name__}: {e}")
finally:
    for p in procs:
        if p.poll() is None:
            try:
                if os.name != "nt":
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                else:
                    p.terminate()
            except Exception:  # noqa: BLE001
                pass
    for p in procs:
        try:
            p.wait(timeout=5)
        except Exception:  # noqa: BLE001
            try:
                p.kill()
            except Exception:
                pass
sys.exit(0 if ok else 1)
