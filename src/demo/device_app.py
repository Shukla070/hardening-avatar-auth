"""
Device Agent -- the user's smart device SD_i (paper Section IV)
===============================================================
A small web app that IS the user's device. It serves the device UI to a phone
browser and performs every client-side operation locally, exactly as
mobile_client_sim.py does on the command line -- because it calls that module
rather than reimplementing any of it.

Why a separate process, rather than folding this into server.py:

    The scheme's central claim is that the Scenario Server SS_j never learns
    ID_i, PW_i, BIO_i, r_i or sk_i. If the browser posted credentials to the
    Flask server and let it do the client-side maths, that claim would be
    false in the demo even though it is true in the protocol. So the device
    agent runs as its own process, with its own data directory, and talks to
    SS_j over exactly the same HTTP API the CLI client uses.

While logged in, the device stays in the scene and answers authentication
requests automatically, so a presenter only has to press "Authenticate" on one
side. It also tells the server's demo console what the server cannot see for
itself: a login refused on the device, and the outcome of avatar authentication
(with a fingerprint of SK_ij, never the key).

Run one instance per user:

    python src/demo/device_app.py --profile alice --port 5101 --server 127.0.0.1:5000

Each instance keeps its own client DB under <data-dir>/device_<profile>/, so
two users on one laptop never share stored values.
"""

import argparse
import base64
import contextlib
import io
import logging
import os
import sys
import threading
import time
import zlib

# Each device agent owns a private data directory. This must be set before
# config (and therefore DATA_DIR) is imported by anything else.
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--profile", default="user_01")
_pre.add_argument("--data-dir", default=None)
_known, _ = _pre.parse_known_args()
if "config" in sys.modules:
    raise RuntimeError("device_app must be imported before config")
_base = _known.data_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
os.environ["METAVERSE_AUTH_DATA_DIR"] = os.path.abspath(os.path.join(_base, f"device_{_known.profile}"))

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))

import requests as rq  # noqa: E402
from flask import Flask, Response, jsonify, render_template, request  # noqa: E402

import mobile_client_sim as client  # noqa: E402
import wire_tap  # noqa: E402
from avatar_render import describe, render_avatar_svg  # noqa: E402
from avatar_sim import AvatarConfig  # noqa: E402
from config import DATA_DIR, INTERACT_TIMEOUT  # noqa: E402
from demo_events import fingerprint  # noqa: E402
from serve import lan_ip, serve  # noqa: E402

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True  # edit the demo pages without restarting

PROFILE = _known.profile
SERVER = "127.0.0.1:5000"
HTTP = rq.Session()  # keep-alive to the scenario server
wire_tap.install()  # record this device's protocol messages for the page
BIO_MODE = "sim"  # "camera": real face from the browser's camera; "sim": seeded simulated face
_camera = {"ready": False, "error": None}  # face models loaded and BCH decoder compiled
MY_ADDR = None  # how the scenario server reaches this device: "ip:port", or a full base URL
ADVERTISE_EXPLICIT = False  # True once --advertise / DEVICE_ADVERTISE has set MY_ADDR
# Behind a load balancer the container cannot know its own public name. It can be read
# off the proxy's headers, but those are caller-supplied, so only trust them where the
# deployment says the proxy in front of us is ours.
TRUST_PROXY_HOST = os.environ.get("TRUST_PROXY_HOST", "").lower() in ("1", "true", "yes")

# ---------------------------------------------------------
# Live device state (in memory only -- never written to disk)
# ---------------------------------------------------------
_lock = threading.Lock()
_state = {
    "session": None,  # result of run_login(): avt_i, HID_i, SK, sk_i, avatar
    "creds": None,  # {ID_i, PW_i, bio_seed} held only while unlocked
    "interact": None,  # {"status": ..., "role": ..., "peer": ..., "SK_ij": ...}
    "last_trace": [],
    "busy": False,
    "last_login_msg": None,  # what this device last put on the wire, for the replay demo
    "channel": None,  # public-channel view while signed in
    "listening": False,
}


@app.before_request
def _learn_public_url():
    """Learns this device's public base URL from the proxy, so the server can reach it."""
    global MY_ADDR
    if ADVERTISE_EXPLICIT or not TRUST_PROXY_HOST:
        return
    host = (request.headers.get("X-Forwarded-Host") or request.host or "").split(",")[0].strip()
    if host:
        MY_ADDR = f"{request.headers.get('X-Forwarded-Proto', 'https').split(',')[0].strip()}://{host}"


def _classify(line):
    """Turns one printed client line into a structured trace event for the UI."""
    text = line.rstrip().strip()
    if not text:
        return None
    if text.startswith("--- ["):
        return {"level": "phase", "text": text.strip("- ").strip()}
    for prefix, level in (
        ("[ERROR]", "error"),
        ("[SUCCESS]", "success"),
        ("[*]", "step"),
        ("[+]", "op"),
        ("[!]", "warn"),
    ):
        if text.startswith(prefix):
            return {"level": level, "text": text[len(prefix) :].strip()}
    if text.startswith("-"):
        return {"level": "result", "text": text.lstrip("- ").strip()}
    return {"level": "detail", "text": text}


class _Tee(io.StringIO):
    """Collects the client's printed protocol trace while still echoing it."""

    def __init__(self, sink):
        super().__init__()
        self.sink = sink
        self._buf = ""

    def write(self, s):
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            event = _classify(line)
            if event:
                event["t"] = round(time.time(), 3)
                self.sink.append(event)
            try:
                sys.__stdout__.write(line + "\n")
            except (UnicodeEncodeError, ValueError, OSError):
                # A Windows console in a legacy code page cannot encode every
                # character the client prints. The UI already has the event.
                pass
        return len(s)

    def flush(self):
        sys.__stdout__.flush()


# redirect_stdout is process-wide; the listener thread and request threads
# must not capture each other's output.
_trace_lock = threading.Lock()


@contextlib.contextmanager
def traced():
    """Runs a client call, capturing its output as a trace list."""
    events = []
    with _trace_lock, contextlib.redirect_stdout(_Tee(events)):
        yield events


def _args(command, *extra):
    return client.parse_args([command, SERVER, "--user", PROFILE, *extra])


def _profile():
    """The stored SD_i values for this profile, or None before registration."""
    return client.load_client_db().get(PROFILE)


def _defaults():
    """Suggested form values per profile, so a live demo needs no typing."""
    name = PROFILE.lower()
    return {
        "id": name,
        "pw": f"{name}-pass",
        "avatar": "Avt" + name[:1].upper() + name[1:],
        "bio_seed": zlib.crc32(name.encode()) % 900 + 100,
        "avatar_seed": zlib.crc32(("avatar-" + name).encode()) % 90000 + 1000,
    }


def _public_state():
    user = _profile()
    with _lock:
        session, interact, busy = _state["session"], _state["interact"], _state["busy"]
        listening = _state["listening"]
    return {
        "profile": PROFILE,
        "server": SERVER,
        "registered": user is not None,
        "avt_i": user["avt_i"] if user else None,
        "HID_i": user["HID_i"] if user else None,
        # Exactly what the paper says SD_i stores, shown so the demo can
        # compare it against what SS_j stores.
        "stored": {k: user[k] for k in ("HID_i", "sigma_i", "avt_i", "HRID_i", "HD1", "UG_i")}
        if user
        else None,
        "avatar": describe(user["avatar"]) if user else None,
        "logged_in": session is not None,
        "SK": session["SK"].hex() if session else None,
        "interact": interact,
        "busy": busy,
        "listening": listening,
        "defaults": _defaults(),
        "bio_mode": BIO_MODE,
        "camera_ready": _camera["ready"],
        "camera_error": _camera["error"],
    }


# ---------------------------------------------------------
# Reports to the demo console
# ---------------------------------------------------------
def _report(event=None):
    """Announces this device to SS_j's demo console; optionally reports an outcome."""
    user = _profile()
    with _lock:
        logged_in = _state["session"] is not None
    payload = {
        "profile": PROFILE,
        "addr": MY_ADDR,
        "avt": user["avt_i"] if user else None,
        "logged_in": logged_in,
        "event": event,
    }
    try:
        HTTP.post(f"{client.base_url(SERVER)}/api/demo/report", json=payload, timeout=3)
    except rq.RequestException:
        pass


def _heartbeat():
    while True:
        _report()
        time.sleep(3)


# ---------------------------------------------------------
# Pages and assets
# ---------------------------------------------------------
@app.route("/")
def index():
    return render_template("device.html", profile=PROFILE, server=SERVER)


@app.route("/api/avatar.svg")
def avatar_svg():
    """Renders this device's own avatar, a scene avatar, or a seed preview."""
    seed = request.args.get("seed", type=int)
    avt = request.args.get("avt")
    badge = request.args.get("badge")
    color = request.args.get("color", "#2a78d6")
    uid = request.args.get("uid", "x")
    empty = Response("<svg xmlns='http://www.w3.org/2000/svg'/>", mimetype="image/svg+xml")

    if seed is not None:
        cfg = AvatarConfig.from_seed(seed)
        label = request.args.get("label", f"seed {seed}")
    elif avt:
        try:
            resp = HTTP.get(f"{client.base_url(SERVER)}/api/scene/{avt}", timeout=4)
            if resp.status_code != 200:
                return empty
            cfg = AvatarConfig.from_dict(resp.json())
        except Exception:  # noqa: BLE001
            return empty
        label = avt
    else:
        user = _profile()
        if not user:
            return empty
        cfg = AvatarConfig.from_dict(user["avatar"])
        label = user["avt_i"]

    requested = request.args.get("label")
    svg = render_avatar_svg(
        cfg,
        label=label if requested is None else (requested or None),
        uid=uid,
        badge=badge,
        badge_color=color,
    )
    return Response(svg, mimetype="image/svg+xml", headers={"Cache-Control": "no-store"})


@app.route("/api/state")
def state():
    return jsonify(_public_state())


@app.route("/api/storage")
def storage_view():
    """This device's own stored record, exactly as saved in its local database file."""
    path = client.CLIENT_DB_FILE
    return jsonify(
        {
            "path": os.path.abspath(path),
            "bytes": os.path.getsize(path) if os.path.exists(path) else 0,
            "record": _profile(),
        }
    )


@app.route("/api/wire")
def wire():
    """Protocol messages this device sent and received (see wire_tap.py)."""
    return jsonify(wire_tap.entries(request.args.get("after", 0, type=int)))


@app.route("/api/trace")
def trace():
    with _lock:
        return jsonify(_state["last_trace"])


# ---------------------------------------------------------
# Protocol phases
# ---------------------------------------------------------
def _frames_from(body):
    """Camera frames posted by the page (JPEG data URLs), decoded; None in simulated mode."""
    if BIO_MODE != "camera":
        return None
    if not _camera["ready"]:
        raise ValueError("The face models are still loading — try again in a few seconds")
    import biometric_camera

    frames = []
    for url in body.get("frames") or []:
        data = base64.b64decode(str(url).split(",", 1)[-1])
        frames.append(biometric_camera.decode_jpeg(data))
    if not frames:
        raise ValueError("No camera frames were received")
    return frames


@app.route("/api/face/check", methods=["POST"])
def face_check():
    """Live feedback for the camera preview: is there a face, and where?"""
    if BIO_MODE != "camera" or not _camera["ready"]:
        return jsonify({"ok": False, "reason": "camera mode is not ready"})
    import biometric_camera

    try:
        frame = _frames_from(request.get_json(force=True, silent=True) or {})[0]
        face = biometric_camera.detect(frame)
    except ValueError as e:
        return jsonify({"ok": False, "reason": str(e)})
    x, y, w, hgt = (float(v) for v in face[:4])
    return jsonify(
        {
            "ok": True,
            "box": [x, y, w, hgt],
            "score": float(face[-1]),
            "size": [frame.shape[1], frame.shape[0]],
        }
    )


def _warm_up_camera():
    """Downloads/loads the face models and compiles the BCH decoder in the background."""
    try:
        import biometric_camera

        biometric_camera.warm_up()
        _camera["ready"] = True
    except Exception as e:  # noqa: BLE001
        _camera["error"] = f"{type(e).__name__}: {e}"


@app.route("/api/register", methods=["POST"])
def register():
    body = request.get_json(force=True, silent=True) or {}
    if _profile():
        return jsonify({"ok": False, "error": "This device already holds a registered profile."}), 400

    extra = [
        "--id",
        str(body.get("id", "")),
        "--pw",
        str(body.get("pw", "")),
        "--avatar",
        str(body.get("avatar", "")),
        "--bio-seed",
        str(int(body.get("bio_seed", 42))),
    ]
    if body.get("avatar_seed") not in (None, ""):
        extra += ["--avatar-seed", str(int(body["avatar_seed"]))]
    args = _args("register", *extra)
    try:
        args.face_frames = _frames_from(body)
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400

    with traced() as events:
        try:
            ok = client.run_register(args)
        except Exception as e:  # noqa: BLE001
            events.append({"level": "error", "text": str(e), "t": time.time()})
            ok = False
    with _lock:
        _state["last_trace"] = events
    _report()
    return jsonify({"ok": bool(ok), "trace": events, "state": _public_state()})


@app.route("/api/login", methods=["POST"])
def login():
    body = request.get_json(force=True, silent=True) or {}
    if not _profile():
        return jsonify({"ok": False, "error": "Nothing registered on this device yet."}), 400
    _stop_listening()

    bio = body.get("bio_seed")
    extra = ["--id", str(body.get("id", "")), "--pw", str(body.get("pw", ""))]
    if bio not in (None, ""):
        extra += ["--bio-seed", str(int(bio))]

    sent = {}
    real_post = client.requests.post

    def capture(url, **kw):
        if url.endswith("/api/login") and isinstance(kw.get("json"), dict):
            sent.update(kw["json"])
        return real_post(url, **kw)

    args = _args("login", *extra)
    try:
        args.face_frames = _frames_from(body)
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400

    with traced() as events:
        client.requests.post = capture
        try:
            session = client.run_login(args)
        except Exception as e:  # noqa: BLE001
            events.append({"level": "error", "text": str(e), "t": time.time()})
            session = False
        finally:
            client.requests.post = real_post

    with _lock:
        _state["last_trace"] = events
        if sent.get("MS1"):
            _state["last_login_msg"] = dict(sent)
        _state["interact"] = None
        if session:
            _state["session"] = session
            # Held in memory for the duration of the unlocked session -- the
            # same thing a real device does while the user stays signed in.
            _state["creds"] = {
                "ID_i": str(body.get("id", "")),
                "PW_i": str(body.get("pw", "")),
                "bio_seed": bio,
            }
        else:
            _state["session"] = None
            _state["creds"] = None

    if session:
        _start_listening(session)
        _report()
    elif not sent.get("MS1"):
        reason = next((e["text"] for e in reversed(events) if e["level"] == "error"), "refused")
        _report({"type": "local_refusal", "reason": reason})
    return jsonify({"ok": bool(session), "trace": events, "state": _public_state()})


@app.route("/api/attack/replay", methods=["POST"])
def attack_replay():
    """
    Dolev-Yao replay: an attacker who recorded this device's last login message
    resends it verbatim. The device keeps the message only so the demo has
    something authentic to replay -- it is exactly the bytes that went out.
    """
    with _lock:
        msg = _state["last_login_msg"]
    if not msg:
        return jsonify({"ok": False, "error": "No login has been sent from this device yet."}), 400
    try:
        resp = HTTP.post(
            f"{client.base_url(SERVER)}/api/login", json=msg, timeout=10, headers={"X-Demo-Actor": "Attacker"}
        )
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 502
    rejected = resp.status_code >= 400
    detail = resp.text[:300]
    try:
        detail = resp.json().get("error", detail)
    except Exception:  # noqa: BLE001
        pass
    age = round(time.time() - float(msg["T1"]), 1)
    return jsonify(
        {
            "ok": True,
            "rejected": rejected,
            "http_status": resp.status_code,
            "server_said": detail,
            "age_seconds": age,
            "verdict": "blocked" if rejected else "GOT THROUGH",
            "replayed": {"MS2": msg["MS2"][:24] + "…", "T1": msg["T1"]},
        }
    )


@app.route("/api/logout", methods=["POST"])
def logout():
    _stop_listening()
    with _lock:
        _state["session"] = None
        _state["creds"] = None
        _state["interact"] = None
    _report()
    return jsonify({"ok": True, "state": _public_state()})


# ---------------------------------------------------------
# Phase IV-D: stay in the scene and answer requests while signed in
# ---------------------------------------------------------
_finished = iter(range(1, 10**9))


def _finish_interaction(result, events, role, peer):
    with _lock:
        _state["last_trace"] = events
        if result:
            _state["interact"] = {
                "status": "success",
                "role": role,
                "peer": result.get("peer") or peer,
                "SK_ij": result["SK_ij"].hex(),
                "fp": fingerprint(result["SK_ij"]),
                "comp_ms": round(result["comp_ms"], 2),
            }
        else:
            last = next(
                (e["text"] for e in reversed(events) if e["level"] == "error"), "Authentication failed"
            )
            _state["interact"] = {"status": "failed", "role": role, "peer": peer, "error": last}
        _state["interact"]["n"] = next(_finished)  # lets the UI announce each result once
        outcome = dict(_state["interact"])
    _report(
        {
            "type": "interaction",
            "ok": outcome["status"] == "success",
            "role": role,
            "peer": outcome.get("peer"),
            "fp": outcome.get("fp"),
            "error": outcome.get("error"),
            "comp_ms": outcome.get("comp_ms"),
        }
    )


def _listen_loop(session, ch):
    """Answers interaction requests until the user signs out."""
    while True:
        with _lock:
            if _state["channel"] is not ch:
                return
        try:
            request_msg = ch.recv("request", timeout=2)["body"]
        except client.InteractionError:
            continue
        except rq.RequestException:
            time.sleep(1)
            continue
        with _lock:
            _state["interact"] = {"status": "running", "role": "listen", "peer": request_msg.get("avt_i")}
        with traced() as events:
            try:
                result = client.run_interact_session(session, SERVER, ch=ch, request_msg=request_msg)
            except Exception as e:  # noqa: BLE001
                events.append({"level": "error", "text": str(e), "t": time.time()})
                result = False
        _finish_interaction(result, events, "listen", request_msg.get("avt_i"))
        # Re-render our genuine avatar, undoing any deepfake an attacker put in the scene
        try:
            ch.render(session["avatar"])
        except rq.RequestException:
            pass


def _start_listening(session):
    ch = client.Channel(SERVER, session["avt_i"])
    ch.render(session["avatar"])
    with _lock:
        _state["channel"] = ch
        _state["listening"] = True
    threading.Thread(target=_listen_loop, args=(session, ch), daemon=True).start()


def _stop_listening():
    with _lock:
        ch, _state["channel"], _state["listening"] = _state["channel"], None, False
    if ch:
        ch.leave()


def _run_initiator(peer):
    with _lock:
        session = _state["session"]
    with traced() as events:
        try:
            result = client.run_interact_session(session, SERVER, peer=peer, keep_scene=True)
        except Exception as e:  # noqa: BLE001
            events.append({"level": "error", "text": str(e), "t": time.time()})
            result = False
    with _lock:
        _state["busy"] = False
    _finish_interaction(result, events, "peer", peer)


@app.route("/api/interact", methods=["POST"])
def interact():
    body = request.get_json(force=True, silent=True) or {}
    mode = body.get("mode")
    peer = body.get("peer") or None
    if mode not in ("peer", "listen"):
        return jsonify({"ok": False, "error": "mode must be 'peer' or 'listen'"}), 400
    if mode == "listen":
        # Already answering requests automatically while signed in.
        with _lock:
            signed_in = _state["session"] is not None
        if not signed_in:
            return jsonify({"ok": False, "error": "Log in first."}), 400
        return jsonify({"ok": True, "state": _public_state(), "timeout": INTERACT_TIMEOUT})
    with _lock:
        if not _state["session"]:
            return jsonify({"ok": False, "error": "Log in first."}), 400
        if not peer:
            return jsonify({"ok": False, "error": "an initiator needs a peer avatar"}), 400
        if _state["busy"]:
            return jsonify({"ok": False, "error": "An interaction is already running."}), 409
        _state["busy"] = True
        _state["interact"] = {"status": "running", "role": mode, "peer": peer}

    threading.Thread(target=_run_initiator, args=(peer,), daemon=True).start()
    return jsonify({"ok": True, "state": _public_state(), "timeout": INTERACT_TIMEOUT})


# ---------------------------------------------------------
# Scene view
# ---------------------------------------------------------
@app.route("/api/scene")
def scene():
    """Who else is visible in the scenario server's scene right now."""
    try:
        resp = HTTP.get(f"{client.base_url(SERVER)}/api/scene", timeout=4)
        if resp.status_code == 200:
            return jsonify(resp.json())
    except Exception:  # noqa: BLE001
        pass
    return jsonify({"avatars": []})


@app.route("/api/health")
def health():
    ok, detail = True, "connected"
    try:
        HTTP.get(f"{client.base_url(SERVER)}/api/ping", timeout=3).raise_for_status()
    except Exception as e:  # noqa: BLE001
        ok, detail = False, f"scenario server unreachable ({e.__class__.__name__})"
    return jsonify({"ok": ok, "detail": detail, "data_dir": DATA_DIR})


def main():
    global SERVER, MY_ADDR, ADVERTISE_EXPLICIT, BIO_MODE
    parser = argparse.ArgumentParser(description="Device agent (SD_i) for one user")
    parser.add_argument("--profile", default="user_01", help="local profile name on this device")
    parser.add_argument("--port", type=int, default=5101)
    parser.add_argument("--server", default="127.0.0.1:5000", help="Scenario Server as IP or IP:PORT")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--bio",
        choices=["sim", "camera"],
        default="sim",
        help="camera: real face from the browser's webcam; sim: simulated face (default)",
    )
    parser.add_argument(
        "--advertise",
        default=os.environ.get("DEVICE_ADVERTISE"),
        help="base URL the scenario server should use to reach this device, e.g. "
        "http://alice:5101 in a container network or https://alice.example.com behind "
        "a proxy. Defaults to this machine's address, which is right on a LAN but wrong "
        "behind a load balancer, where the container cannot know its public name.",
    )
    args = parser.parse_args()
    SERVER = args.server
    BIO_MODE = args.bio

    ip = lan_ip()
    if args.advertise:
        MY_ADDR = args.advertise.rstrip("/")
        ADVERTISE_EXPLICIT = True
    else:
        # The server reaches us on loopback when it runs on this laptop, on the LAN otherwise
        same_host = SERVER.split(":")[0] in ("127.0.0.1", "localhost", ip)
        MY_ADDR = f"{'127.0.0.1' if same_host else ip}:{args.port}"

    print("=" * 66)
    print(f"  Device agent SD_i  --  profile '{PROFILE}'")
    print("=" * 66)
    print(f"  Open on this laptop : http://127.0.0.1:{args.port}")
    print(f"  Open on a phone     : http://{ip}:{args.port}   (same Wi-Fi)")
    print(f"  Scenario server     : {SERVER}")
    print(f"  Device storage      : {DATA_DIR}")
    face = "real camera (models load in the background)" if BIO_MODE == "camera" else "simulated"
    print(f"  Face                : {face}")
    print("=" * 66)
    threading.Thread(target=_heartbeat, daemon=True).start()
    if BIO_MODE == "camera":
        threading.Thread(target=_warm_up_camera, daemon=True).start()
    logging.getLogger("werkzeug").setLevel(logging.WARNING)  # the UI polls; keep the console readable
    serve(app, args.port, debug=args.debug)


if __name__ == "__main__":
    main()
