"""
Demo console: the scenario server plus everything the web demo adds on top.

Loads the protocol server (src/core/server.py) unchanged and adds, on the same
Flask app: the live console page, read-only views of the scene, the server's
store and the ledger, the protocol event stream (demo_events.py), and the attack
harness used during the presentation.

Run: python src/demo/console.py [--port 5000]
"""

import argparse
import os
import queue
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))

import requests as rq
from flask import Response, jsonify, render_template, request

import demo_events
import server
from avatar_render import render_avatar_svg
from avatar_sim import AvatarConfig, capture_appearance, forge_appearance
from config import DEFAULT_PORT, NONCE_LEN, SID_J, TS_WINDOW
from crypto_utils import ECCurveSim, h
from serve import lan_ip, serve
from server import app, blockchain, deliver, find_record_by_avatar, load_db, load_sessions, scene, state_lock

app.template_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
app.config["TEMPLATES_AUTO_RELOAD"] = True  # edit the demo pages without restarting


@app.route("/", methods=["GET"])
def index():
    """The live console page."""
    return render_template("index.html")


@app.route("/api/observer", methods=["GET"])
def observer():
    """
    Everything the demo console shows, in one read.

    The point of the 'stored' view is that an examiner can see exactly what
    SS_j keeps: {avt_i, RID_i, D1, FI_i, x3} per user and nothing else. The
    user's ID_i, PW_i, BIO_i, r_i, sigma_i and sk_i appear nowhere, and the
    ledger holds only (HID_i, PK_i).
    """
    db = load_db()
    chain = blockchain.all_entries()
    sessions = load_sessions()
    with state_lock:
        scene_now = dict(scene)

    server_fields = sorted({k for rec in db.values() for k in rec})
    return jsonify(
        {
            "SID_j": SID_J,
            "scene": scene_now,
            "sessions": sorted(sessions.keys()),
            "blockchain": [
                {"HID": hid, "PK_pem_bits": len(pk.encode()) * 8, "PK": pk} for hid, pk in chain.items()
            ],
            # Prefixes only: RID_i and D1 in full would let anyone who can open the
            # console build a valid login for that user.
            "server_db": [
                dict({k: (v if k == "avt_i" else v[:10] + "…") for k, v in rec.items()}, HID_i=hid)
                for hid, rec in db.items()
            ],
            "server_fields": server_fields,
            "never_stored": ["ID_i", "PW_i", "BIO_i", "r_i", "sigma_i", "sk_i", "SK_ij"],
            "now": time.time(),
        }
    )


@app.route("/api/avatar.svg", methods=["GET"])
def avatar_svg():
    """Renders a scene avatar for the console."""
    avt = request.args.get("avt", "")
    with state_lock:
        config = scene.get(avt)
    if config is None:
        return Response("<svg xmlns='http://www.w3.org/2000/svg'/>", mimetype="image/svg+xml")
    svg = render_avatar_svg(
        AvatarConfig.from_dict(config),
        label=request.args.get("label", avt),
        uid=request.args.get("uid", "o"),
        badge=request.args.get("badge"),
        badge_color=request.args.get("color", "#2a78d6"),
    )
    return Response(svg, mimetype="image/svg+xml", headers={"Cache-Control": "no-store"})


@app.route("/api/attack/<kind>", methods=["POST"])
def attack(kind):
    """
    Demo harness: performs an attack from the paper's threat model against this
    server's own public API, and reports what the server did.

    Nothing here weakens the server. Every request below goes through the same
    handlers a real attacker would reach; the endpoint only saves the operator
    from composing the requests by hand during a presentation. Its traffic is
    labelled X-Demo-Actor: Attacker so the console draws it on its own lane.
    """
    body = request.get_json(force=True, silent=True) or {}
    base = f"http://127.0.0.1:{request.environ.get('SERVER_PORT', DEFAULT_PORT)}"

    as_attacker = {"X-Demo-Actor": demo_events.ATTACKER}

    def announce(title, note, explain):
        demo_events.emit(
            "attack", "V", demo_events.ATTACKER, title=title, note=note, plain=title, explain=explain
        )

    def verdict(resp, expect_reject=True):
        rejected = resp.status_code >= 400
        said = (
            resp.json().get("error")
            if resp.headers.get("content-type", "").startswith("application/json")
            else resp.text
        )[:300]
        result = {
            "kind": kind,
            "http_status": resp.status_code,
            "server_said": said,
            "rejected": rejected,
            "verdict": "blocked" if rejected == expect_reject else "GOT THROUGH",
        }
        demo_events.emit(
            "attack_result",
            "V",
            demo_events.ATTACKER,
            ok=rejected == expect_reject,
            title=ATTACK_TITLES.get(kind, kind),
            note=said,
            attack=kind,
        )
        return jsonify(result)

    if kind == "clone":
        # Sybil: register a fresh HID under an avatar name that already exists.
        db = load_db()
        if not db:
            return jsonify({"error": "Register a user first"}), 400
        victim = next(iter(db.values()))["avt_i"]
        announce(
            "Clone registration",
            f"register a second identity under {victim}",
            f"register a duplicate {victim} (Sybil attack)",
        )
        sk = ECCurveSim.generate_private_key()
        payload = {
            "HID_i": h("clone", str(time.time())).hex(),
            "PK_i": ECCurveSim.serialize_public_key(ECCurveSim.derive_public_key(sk)),
            "avt_i": victim,
            "avatar": AvatarConfig.from_seed(31337).to_dict(),
        }
        return verdict(rq.post(f"{base}/api/register", json=payload, headers=as_attacker, timeout=10))

    if kind == "tamper":
        # A login message with fields the attacker made up.
        announce(
            "Forged login",
            "MS1 / MS2 made up without any user's secrets",
            "a fabricated login request, without any credentials",
        )
        payload = {"MS1": os.urandom(40).hex(), "MS2": os.urandom(32).hex(), "T1": str(time.time())}
        return verdict(rq.post(f"{base}/api/login", json=payload, headers=as_attacker, timeout=10))

    if kind == "stale":
        # A login sent long after its timestamp's window closed.
        announce(
            "Stale timestamp",
            f"T1 set {TS_WINDOW + 120}s in the past",
            f"a login request whose timestamp is {TS_WINDOW + 120} s old",
        )
        payload = {
            "MS1": os.urandom(40).hex(),
            "MS2": os.urandom(32).hex(),
            "T1": str(time.time() - (TS_WINDOW + 120)),
        }
        return verdict(rq.post(f"{base}/api/login", json=payload, headers=as_attacker, timeout=10))

    if kind == "notify":
        # Trigger D3/D4 issuance for a pair the attacker chose, with no session tag.
        db = load_db()
        avts = [rec["avt_i"] for rec in db.values()]
        if len(avts) < 2:
            return jsonify({"error": "Register two users first"}), 400
        announce(
            "Forged notification",
            f"ask SS_j for the commitments of {avts[0]} and {avts[1]}",
            f"request {avts[0]}'s and {avts[1]}'s commitments without a valid session",
        )
        payload = {"avt_i": avts[0], "avt_j": avts[1], "T": str(time.time()), "tag": os.urandom(32).hex()}
        return verdict(rq.post(f"{base}/api/interact/notify", json=payload, headers=as_attacker, timeout=10))

    if kind == "deepfake":
        # Replace a victim's avatar in the scene with a GAN-style reconstruction.
        avt = body.get("avt")
        rel = float(body.get("rel_error", 0.01))
        with state_lock:
            config = scene.get(avt)
        if config is None:
            return jsonify({"error": f"{avt} is not in the scene"}), 400
        genuine = AvatarConfig.from_dict(config)
        forged = forge_appearance(genuine, rel_error=rel, seed=int(time.time()) % 9999)
        img_g, img_f = capture_appearance(genuine), capture_appearance(forged)
        differing = sum(a != b for a, b in zip(img_g, img_f, strict=False))
        with state_lock:
            scene[avt] = forged.to_dict()
        demo_events.mark_forged(avt)
        demo_events.emit(
            "attack",
            "V",
            demo_events.ATTACKER,
            title="Deepfake injected",
            note=f"{avt} replaced in the scene · {differing}/{len(img_g)} appearance bytes differ",
            victim=avt,
            plain="Deepfake injected",
            explain=f"{avt} replaced by a forged avatar "
            f"({differing} of {len(img_g)} appearance features differ)",
        )
        return jsonify(
            {
                "kind": kind,
                "avt": avt,
                "rel_error": rel,
                "bytes_total": len(img_g),
                "bytes_differing": differing,
                "Img_genuine": img_g.hex(),
                "Img_forged": img_f.hex(),
                "svg_genuine": render_avatar_svg(genuine, label="genuine", uid="dg"),
                "svg_forged": render_avatar_svg(forged, label="deepfake", uid="df"),
                "verdict": "swapped in scene -- the next authentication against it must fail",
            }
        )

    if kind == "takeover":
        # A pixel-perfect copy of the victim's avatar AND control of the network:
        # the look is identical, but the impostor does not hold the victim's secrets.
        avt = body.get("avt")
        with state_lock:
            in_scene = avt in scene
        record = find_record_by_avatar(load_db(), avt) if avt else None
        if not in_scene or record is None:
            return jsonify({"error": f"{avt} is not in the scene"}), 400
        if avt in server.interceptors:
            return jsonify({"error": f"{avt} is already taken over"}), 400
        hid = next(k for k, rec in load_db().items() if rec["avt_i"] == avt)
        inbox = queue.Queue()
        server.interceptors[avt] = lambda msg_type, msg_body: inbox.put((msg_type, msg_body))
        demo_events.emit(
            "attack",
            "V",
            demo_events.ATTACKER,
            title="Perfect-copy takeover",
            note=f"identical {avt} in the scene + messages for {avt} rerouted to the attacker",
            victim=avt,
            impostor=True,
            plain="Impersonation with a perfect copy",
            explain=f"identical appearance; the attacker intercepts {avt}'s messages",
        )
        threading.Thread(target=_impostor, args=(avt, hid, inbox), daemon=True).start()
        return jsonify(
            {"kind": kind, "avt": avt, "verdict": "armed", "message": f"Now verify {avt} from another device"}
        )

    if kind == "replay":
        # Proxied to the victim's device agent, which holds the exact bytes it
        # last put on the wire. Only devices that announced themselves to this
        # server can be targeted.
        devices = demo_events.known_devices()
        target = devices.get(body.get("device"), {}).get("addr")
        if not target:
            return jsonify({"error": "Pick a device that is online"}), 400
        announce(
            "Replay a recorded login",
            f"resend {body.get('device')}'s last MSG1 byte for byte",
            f"retransmit a login request captured from {body.get('device')}",
        )
        try:
            # A device on a LAN announces "ip:port"; one behind a proxy announces a full
            # https:// base URL. Accept either.
            base = target if target.startswith(("http://", "https://")) else f"http://{target}"
            resp = rq.post(f"{base}/api/attack/replay", json={}, timeout=10)
            data = resp.json()
        except Exception as e:  # noqa: BLE001
            return jsonify({"error": f"device {target} unreachable: {e}"}), 502
        if "rejected" in data:
            demo_events.emit(
                "attack_result",
                "V",
                demo_events.ATTACKER,
                ok=data["rejected"],
                title=ATTACK_TITLES["replay"],
                note=data.get("server_said"),
                attack="replay",
            )
        return jsonify(dict(data, kind="replay"))

    return jsonify({"error": f"unknown attack '{kind}'"}), 404


def _impostor(victim, victim_hid, inbox, patience=90):
    """
    Answers one avatar-authentication attempt in place of `victim`.

    It can do everything a network attacker can: read the request, capture the
    requester's appearance, look up public keys, and send messages "from" the
    victim. What it cannot do is decrypt D3 (encrypted under the victim's session key)
    or compute D6 = D5 * sk_victim, so its step-5 proof is a guess.
    """
    ATT = demo_events.ATTACKER
    try:
        deadline = time.time() + patience
        request_msg = None
        while time.time() < deadline:
            try:
                msg_type, body = inbox.get(timeout=1)
            except queue.Empty:
                continue
            if msg_type == "request":
                request_msg = body
                break
        if request_msg is None:
            return
        peer = request_msg["avt_i"]
        demo_events.emit(
            "note",
            "V",
            ATT,
            title=f"Intercepted {peer}'s request to {victim}",
            note="the real " + victim + " never sees it",
            plain=f"Intercepted {peer}'s request",
            explain=f"the real {victim} never receives it",
        )

        # Step 3, as the victim: capture the requester and reply
        with state_lock:
            peer_cfg = scene.get(peer)
        img_peer = capture_appearance(AvatarConfig.from_dict(peer_cfg)) if peer_cfg else os.urandom(24)
        deliver(peer, "reply", victim, {"Img_i": img_peer.hex(), "HID_j": victim_hid, "avt_j": victim})
        demo_events.emit(
            "msg",
            "V",
            ATT,
            peer,
            "3 · Counterpart's capture",
            ["Img_i", "HID_j", "avt_j"],
            via="public channel",
            note=f"posing as {victim}",
            plain=f"3 · Spoofed reply as {victim}",
            explain=f"impersonating {victim}",
        )

        # Step 5, as the victim: no sk_victim, no D3 key -> the proof is a guess
        auth1 = None
        while time.time() < deadline:
            try:
                msg_type, body = inbox.get(timeout=1)
            except queue.Empty:
                continue
            if msg_type == "auth1":
                auth1 = body
                break
        if auth1 is None:
            return
        demo_events.emit(
            "note",
            "V",
            ATT,
            title="Cannot open D3 or compute D6",
            note=f"needs {victim}'s session key and private key",
            plain="Cannot derive the keys",
            explain=f"lacks {victim}'s session key and private key: "
            "cannot decrypt D3 or complete the key exchange",
        )
        peer_hid = next((k for k, rec in load_db().items() if rec["avt_i"] == peer), None)
        pk_peer = ECCurveSim.deserialize_public_key(blockchain.retrieve(peer_hid))
        x7 = ECCurveSim.generate_private_key()
        D7 = ECCurveSim.point_to_bytes(ECCurveSim.derive_public_key(x7))
        D8 = ECCurveSim.derive_shared_secret(x7, pk_peer)
        guessed_D6 = os.urandom(32)
        guessed_FI = h(bytes.fromhex(request_msg["Img_j"]), os.urandom(NONCE_LEN))
        SK_guess = h(guessed_D6, D8)
        T5 = str(time.time())
        MS6 = h(peer, D8, SK_guess, guessed_FI, T5)
        deliver(peer, "auth2", victim, {"D7": D7.hex(), "MS6": MS6.hex(), "T5": T5})
        demo_events.emit(
            "msg",
            "V",
            ATT,
            peer,
            "5 · Prove first image",
            ["D7", "MS6", "T5"],
            via="public channel",
            note=f"posing as {victim} — MS6 is a guess",
            plain=f"5 · Forged proof as {victim}",
            explain="guessed — the attacker lacks the keys",
        )
    finally:
        server.interceptors.pop(victim, None)
        demo_events.emit(
            "attack",
            "V",
            ATT,
            title="Interception ended",
            note=f"messages flow to the real {victim} again",
            victim=victim,
            released=True,
            plain="Interception ended",
            explain=f"messages reach the real {victim} again",
        )


ATTACK_TITLES = {
    "clone": "Clone registration",
    "tamper": "Forged login",
    "stale": "Stale timestamp",
    "notify": "Forged notification",
    "replay": "Replayed login",
}


demo_events.install(app, load_db, find_record_by_avatar)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scenario Server SS_j with the demo console")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--debug", action="store_true", help="Enable the Flask debugger (never on an untrusted network)"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Starting Scenario Server with the demo console.")
    print(f"Server Identity: {SID_J}")
    print(f"Console: http://{lan_ip()}:{args.port}")
    print("=" * 60)
    serve(app, args.port, debug=args.debug)
