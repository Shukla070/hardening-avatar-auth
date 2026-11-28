"""
Scenario Server SS_j (paper Section IV).

Flask app implementing the server side of every phase: initialization (IV-A),
registration (IV-B), login and mutual authentication (IV-C), and the commitment
distribution for avatar-to-avatar authentication (IV-D). It also hosts the shared
scene and the public-channel relay that Phase IV-D runs over.

The web demo (src/demo/console.py) extends this app with a console and an attack
harness; nothing in this file depends on the demo.
"""

import argparse
import hmac
import json
import os
import threading
import time

from flask import Flask, g, jsonify, request

import storage
from avatar_sim import AvatarConfig, capture_appearance
from blockchain_sim import BlockchainSim
from config import DATA_DIR, DEFAULT_PORT, NONCE_LEN, SESSION_TTL, SID_J, TS_WINDOW
from crypto_utils import ECCurveSim, asym_ENC, generate_random_nonce, h, mask, sym_ENC
from serve import lan_ip, serve

app = Flask(__name__)

# ---------------------------------------------------------
# Scenario Server (SS_j) State and DB
# ---------------------------------------------------------
LOCAL_DB_FILE = os.path.join(DATA_DIR, "server_db.json")
SERVER_KEYS_FILE = os.path.join(DATA_DIR, "server_keys.pem")
SESSIONS_FILE = os.path.join(DATA_DIR, "server_sessions.json")
blockchain = BlockchainSim()

# Replay cache: MS2 (hex) -> time after which it can no longer pass the freshness check
seen_login_msgs = {}
_last_purge = 0.0


# METAVERSE_AUTH_STORE=sqlite selects the indexed store of record_store.py, which the
# end-to-end experiments use; the default JSON file is what the demo and tests run on.
STORE = os.environ.get("METAVERSE_AUTH_STORE", "json").lower()


def _sqlite():
    import record_store

    return record_store.get_store(DATA_DIR)


def load_db():
    """Registered users: {HID_i: {avt_i, RID_i, D1, FI_i, x3}}."""
    if STORE == "sqlite":
        return _sqlite()
    return storage.read_json(LOCAL_DB_FILE)


def save_db(data):
    if STORE == "sqlite":
        return  # the SQLite store writes through on assignment
    storage.write_json(LOCAL_DB_FILE, data)


def load_sessions():
    """Unexpired login sessions: {avt_i: {SK, expires}}."""
    if STORE == "sqlite":
        return _sqlite().load_sessions()
    now = time.time()
    return {avt: s for avt, s in storage.read_json(SESSIONS_FILE).items() if s["expires"] > now}


def save_session(avt_i, SK):
    """Records SK_Ui-SSj for the avatar; the avatar authentication phase encrypts under it."""
    if STORE == "sqlite":
        _sqlite().save_session(avt_i, SK.hex(), time.time() + SESSION_TTL)
        return
    with storage.lock:
        sessions = load_sessions()
        sessions[avt_i] = {"SK": SK.hex(), "expires": time.time() + SESSION_TTL}
        storage.write_json(SESSIONS_FILE, sessions)


def is_replay(MS2_hex, T1):
    """True if this exact login message was already accepted within its freshness window."""
    global _last_purge
    now = time.time()
    with storage.lock:
        # Expired entries are purged at most once a second, so the cache costs O(1)
        # amortised per login instead of a pass over every recent message.
        if now - _last_purge >= 1.0:
            for k in [k for k, until in seen_login_msgs.items() if until < now]:
                del seen_login_msgs[k]
            _last_purge = now
        if MS2_hex in seen_login_msgs:
            return True
        seen_login_msgs[MS2_hex] = T1 + TS_WINDOW
        return False


def find_login_record(db, MS1_bytes, MS2_bytes, T1):
    """
    Identifies the user behind an anonymous login request {MS1, MS2, T1}.
    For each registered (RID_i, D1), unmask MS1 and recompute MS2; only the
    right record yields a match. No identifier crosses the public channel.
    Returns (record, avt_i, x4) or None.
    """
    for rec in db.values():
        RID_i = bytes.fromhex(rec["RID_i"])
        D1 = bytes.fromhex(rec["D1"])
        # (avt_i || x4) = MS1 XOR h(RID_i || D1 || T1)
        avt_and_x4 = mask(MS1_bytes, RID_i, D1, T1)
        # Format: [2-byte big-endian avt_len][avt_bytes][x4 (NONCE_LEN bytes)]
        avt_len = int.from_bytes(avt_and_x4[:2], "big")
        if 2 + avt_len + NONCE_LEN != len(avt_and_x4):
            continue
        try:
            avt_i = avt_and_x4[2 : 2 + avt_len].decode("utf-8")
        except UnicodeDecodeError:
            continue
        x4 = avt_and_x4[2 + avt_len :]
        # MS2' = h(RID_i || D1 || avt'_i || x'_4 || T1) =? MS2
        if hmac.compare_digest(h(RID_i, D1, avt_i, x4, T1), MS2_bytes) and avt_i == rec["avt_i"]:
            return rec, avt_i, x4
    return None


# ---------------------------------------------------------
# The repaired variant (R1 and R2)
# ---------------------------------------------------------
# Section V-6 of the paper claims perfect forward security, on the grounds that an
# adversary holding every long-term secret still cannot compute SK because D1, D2 and
# RID_i never cross the public channel. D1 and RID_i are themselves long-term values and
# Section IV-B stores both in the clear here, so the argument does not hold, and Table V
# shows why none could: login performs no point multiplication on either side.
#
# Two changes, both additive -- a request without a "P" field still takes the published
# path, so both versions run against one server and can be compared directly:
#
#   R1  an ephemeral Diffie-Hellman value replaces the per-session nonce rather than
#       being added to it. x4 becomes the user's ephemeral point R_u and x5 the server's
#       R_s, and the shared secret Z enters SK. The server discards its ephemeral scalar
#       before replying, so the values it keeps no longer determine the session key.
#
#   R2  MSG1 carries a one-time pseudonym the server resolves in a single lookup instead
#       of unmasking MS1 against every registered record. It ratchets on each success,
#       P^(k+1) = h(P^(k) || SK), and the server accepts the current and the next so a
#       client whose MSG2 was lost can retry with the one it still holds.
POINT_LEN = 33  # compressed SEC1 point on P-256
PSEUDONYM_SEED = b"\x00"


# One account may be used from several devices. A single chain cannot serve them: each
# device ratchets its own copy, so all but the last to log in fall out of the two-value
# window for good (bench/loadtest.py devices). Each device therefore gets its own chain,
# P_d^(0) = h(RID_i || D1 || d) for device slot d, all indexed; slot 0 is the original
# single chain (P_cur, P_next), slots 1..PSEUDONYM_SLOTS-1 live in rec["slots"].
PSEUDONYM_SLOTS = 8


def initial_pseudonym(RID_i, D1, slot=0):
    """P_d^(0). Both sides derive it from the credentials registration already issues."""
    return h(RID_i, D1, PSEUDONYM_SEED if slot == 0 else bytes([slot]))


def pseudonym_entries(rec):
    """(pseudonym, slot) for every value the server accepts for this record."""
    out = [(rec.get("P_cur"), 0), (rec.get("P_next"), 0)]
    for d, pair in (rec.get("slots") or {}).items():
        out += [(pair[0], int(d)), (pair[1], int(d))]
    return [(P, d) for P, d in out if P]


def find_login_by_pseudonym(db, P_hex):
    """
    Resolves MSG1's pseudonym to one record, and returns (HID_i, record, slot) or None.

    The index is rebuilt from the JSON store on each call because that is how this demo
    persists its state; a deployment would index the column. Either way the protocol
    forces exactly one per-record check, which is what Table V counts and what
    bench/scalability.py measures.
    """
    if hasattr(db, "by_pseudonym"):  # the indexed store: one lookup
        return db.by_pseudonym(P_hex)
    index = {}
    for HID_i, rec in db.items():
        for P, d in pseudonym_entries(rec):
            index[P] = (HID_i, d)
    hit = index.get(P_hex)
    return (hit[0], db[hit[0]], hit[1]) if hit is not None else None


def login_repaired(db, P_hex, MS1_bytes, MS2_bytes, T1):
    """
    The repaired login. Returns (response body, HTTP status).

        MSG1' = {P, MS1, MS2, T1}   MS1 = (avt_i || R_u) XOR h(RID_i || D1 || T1)
                                    MS2 = h(RID_i || D1 || avt_i || R_u || T1)
        MSG2' = {MS3, MS4, T2}      MS3 = (D2 || R_s) XOR h(avt_i || D1 || T2)
                                    D2  = h(avt_i || SID_j || R_s)
                                    SK  = h(avt_i || R_u || D2 || R_s || SID_j || D1 || Z)
                                    MS4 = h(D2 || R_s || D1 || SK || T2)
    """
    found = find_login_by_pseudonym(db, P_hex)
    if found is None:
        print("[SERVER] [ERROR] Unknown pseudonym.")
        return {"error": "Authentication failed"}, 401
    HID_i, rec, slot = found
    RID_i, D1 = bytes.fromhex(rec["RID_i"]), bytes.fromhex(rec["D1"])

    body = mask(MS1_bytes, RID_i, D1, T1)
    avt_len = int.from_bytes(body[:2], "big")
    if 2 + avt_len + POINT_LEN != len(body):
        return {"error": "Authentication failed"}, 401
    try:
        avt_i = body[2 : 2 + avt_len].decode("utf-8")
    except UnicodeDecodeError:
        return {"error": "Authentication failed"}, 401
    R_u_bytes = body[2 + avt_len :]
    if avt_i != rec["avt_i"] or not hmac.compare_digest(h(RID_i, D1, avt_i, R_u_bytes, T1), MS2_bytes):
        print("[SERVER] [ERROR] MS2 verification failed.")
        return {"error": "Authentication failed"}, 401

    # The point has to be validated before it is used: an unchecked peer point is an
    # invalid-curve attack on the very operation this repair adds.
    try:
        R_u = ECCurveSim.point_from_bytes(R_u_bytes)
    except (ValueError, TypeError):
        print("[SERVER] [ERROR] Ephemeral point is not on the curve.")
        return {"error": "Invalid ephemeral point"}, 401

    if is_replay(MS2_bytes.hex(), float(T1)):
        return {"error": "Replayed request"}, 401

    print("  [SERVER] [+] Ephemeral key agreement and session key...")
    r_s = ECCurveSim.generate_private_key()
    R_s = ECCurveSim.point_to_bytes(ECCurveSim.derive_public_key(r_s))
    Z = ECCurveSim.derive_shared_secret(r_s, R_u)
    del r_s  # nothing that outlives this request may determine SK

    T2 = str(time.time())
    D2 = h(avt_i, SID_J, R_s)
    MS3 = mask(D2 + R_s, avt_i, D1, T2)
    SK = h(avt_i, R_u_bytes, D2, R_s, SID_J, D1, Z)
    MS4 = h(D2, R_s, D1, SK, T2)

    # Ratchet, keeping the pseudonym just used acceptable until the client proves it
    # received MSG2 by presenting the next one.
    nxt = h(bytes.fromhex(P_hex), SK).hex()
    if slot == 0:
        rec["P_cur"], rec["P_next"] = P_hex, nxt
    else:
        rec["slots"][str(slot)] = [P_hex, nxt]
    db[HID_i] = rec
    save_db(db)
    save_session(avt_i, SK)
    print(f"      Session Key (SK): {SK.hex()[:16]}... (forward secret)")
    return {"MS3": MS3.hex(), "MS4": MS4.hex(), "T2": T2}, 200


# ---------------------------------------------------------
# Phase 1: Initialization (paper Section IV-A)
# SS_j samples sk_SSj in Z_q and derives PK_SSj = sk_SSj * P.
# The keypair is persisted so RID_i values stay valid across restarts.
# ---------------------------------------------------------
def load_or_create_server_keys():
    if os.path.exists(SERVER_KEYS_FILE):
        with open(SERVER_KEYS_FILE, "rb") as f:
            return ECCurveSim.deserialize_private_key(f.read())
    sk = ECCurveSim.generate_private_key()
    with open(SERVER_KEYS_FILE, "wb") as f:
        f.write(ECCurveSim.serialize_private_key(sk))
    return sk


sk_SSj_key = load_or_create_server_keys()
sk_SSj = ECCurveSim.private_scalar_bytes(sk_SSj_key)
PK_SSj = ECCurveSim.serialize_public_key(ECCurveSim.derive_public_key(sk_SSj_key))


# ---------------------------------------------------------
# Endpoints
# ---------------------------------------------------------


@app.route("/api/ping", methods=["GET"])
def ping():
    return jsonify({"status": "success", "message": "Connected to Scenario Server!"})


@app.route("/api/params", methods=["GET"])
def params():
    """
    Public system parameters {Ep, q, G, P, PK_SSj, SID_j, h(.)} published after initialization.
    """
    return jsonify(
        {"server_time": time.time(), "curve": "secp256r1", "hash": "sha256", "SID_j": SID_J, "PK_SSj": PK_SSj}
    )


@app.route("/api/register", methods=["POST"])
def register():
    """
    Phase 2: User Registration
    Receives: {HID_i, PK_i, avt_i, avatar} over the (assumed) secure registration channel.
    `avatar` is the avatar as presented in the XR registration session; SS_j
    captures Img_i from it itself rather than trusting client-supplied bytes.
    """
    req = request.json or {}
    HID_i = req.get("HID_i")
    PK_i_pem = req.get("PK_i")
    avt_i = req.get("avt_i")
    if not all(isinstance(v, str) and v for v in (HID_i, PK_i_pem, avt_i)):
        return jsonify({"error": "Missing HID_i, PK_i or avt_i"}), 400

    print(f"\n[SERVER] --- Received Registration Request for HID: {HID_i[:16]}... ---")

    try:
        avatar = AvatarConfig.from_dict(req.get("avatar") or {})
        ECCurveSim.deserialize_public_key(PK_i_pem)
    except ValueError as e:
        print(f"[SERVER] [ERROR] {e}")
        return jsonify({"error": str(e)}), 400

    print("  [SERVER] [+] Capturing rendered avatar appearance Img_i from the XR session...")
    Img_i = capture_appearance(avatar)

    print("  [SERVER] [+] Generating nonces (x2, x3) and computing Server Identifiers (RID_i, D1)...")
    # Generate nonces
    x2 = generate_random_nonce()
    x3 = generate_random_nonce()

    # Compute RID_i = h(avt_i || SID_j || sk_SSj), D1 = h(RID_i || x2)
    RID_i = h(avt_i, SID_J, sk_SSj)
    D1 = h(RID_i, x2)

    print("  [SERVER] [+] Deriving First-Image Commitment FI_i = h(Img_i || x3)...")
    FI_i = h(Img_i, x3)

    # Uniqueness of (avt_i, HID_i) against local records and the blockchain, checked
    # and recorded under one lock so two simultaneous registrations cannot both pass.
    # The blockchain only holds (HID_i, PK_i), so avt_i can only be checked locally.
    with storage.lock:
        db = load_db()
        taken = db.by_avatar(avt_i) is not None if hasattr(db, "by_avatar") else any(
            rec["avt_i"] == avt_i for rec in db.values()
        )
        if HID_i in db or taken:
            print("[SERVER] [ERROR] Avatar/Identity already registered locally.")
            return jsonify({"error": "Avatar/Identity already registered locally"}), 409
        if blockchain.retrieve(HID_i) is not None:
            print("[SERVER] [ERROR] Identity already anchored on Blockchain.")
            return jsonify({"error": "Identity already anchored on Blockchain"}), 409

        print("  [SERVER] [+] Storing credentials locally and uploading (HID_i, PK_i) to Blockchain...")
        db[HID_i] = {
            "avt_i": avt_i,
            "RID_i": RID_i.hex(),
            "D1": D1.hex(),
            "FI_i": FI_i.hex(),
            "x3": x3.hex(),
            # R2: the first pseudonym, which the client derives from (RID_i, D1) itself
            "P_cur": initial_pseudonym(RID_i, D1).hex(),
            # further devices of the same account, one chain each
            "slots": {str(d): [initial_pseudonym(RID_i, D1, d).hex(), None] for d in range(1, PSEUDONYM_SLOTS)},
        }
        save_db(db)
        blockchain.upload(HID_i, PK_i_pem)

    # Encrypt (RID_i, D1) with User's Public Key using ECIES
    print("  [SERVER] [+] Encrypting (RID_i, D1) with User's Public Key using true ECIES...")
    K = asym_ENC(PK_i_pem, json.dumps({"RID_i": RID_i.hex(), "D1": D1.hex()}).encode("utf-8")).hex()

    print("  [SERVER] [*] Registration Complete. Sending encrypted payload back to client.")
    return jsonify({"K": K})


@app.route("/api/login", methods=["POST"])
def login():
    """
    Phase 3: Login & Authentication
    Receives: {MS1, MS2, T1} -- exactly the paper's MSG1, with no plaintext identifier.
    """
    req = request.json or {}
    try:
        MS1_bytes = bytes.fromhex(req["MS1"])
        MS2_bytes = bytes.fromhex(req["MS2"])
        T1 = str(req["T1"])
        T1_val = float(T1)
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Malformed login request"}), 400

    print("\n[SERVER] --- Received anonymous Login Request ---")

    print("  [SERVER] [+] Checking Timestamp freshness (T1)...")
    if abs(time.time() - T1_val) > TS_WINDOW:
        print("[SERVER] [ERROR] Timestamp expired.")
        return jsonify({"error": "Timestamp expired"}), 401

    # A request carrying a pseudonym takes the repaired path; one without it takes the
    # published path below, so both versions are reachable on one server.
    if isinstance(req.get("P"), str) and req["P"]:
        print("  [SERVER] [+] Repaired login: resolving the one-time pseudonym...")
        body, status = login_repaired(load_db(), req["P"], MS1_bytes, MS2_bytes, T1)
        return jsonify(body), status

    print("  [SERVER] [+] Unmasking MS1 and verifying MS2 against registered records...")
    match = find_login_record(load_db(), MS1_bytes, MS2_bytes, T1)
    if match is None:
        print("[SERVER] [ERROR] MS2 verification failed! Client authentication rejected.")
        return jsonify({"error": "Authentication failed"}), 401
    user_record, avt_i, x4 = match
    D1 = bytes.fromhex(user_record["D1"])
    print(f"      [OK] MS2 verified -- Client authenticated as avatar {avt_i}.")
    print(f"      Recovered x4: {x4.hex()[:16]}...")

    if is_replay(MS2_bytes.hex(), T1_val):
        print("[SERVER] [ERROR] Replayed login message rejected.")
        return jsonify({"error": "Replayed request"}), 401

    print("  [SERVER] [+] Generating server nonce (x5) and timestamp (T2)...")
    x5 = generate_random_nonce()
    D2 = h(avt_i, SID_J, x5)
    T2 = str(time.time())

    print("  [SERVER] [+] Constructing Challenge Response (MS3, MS4) and Session Key (SK)...")
    # MS3 = (D2 || x5) XOR h(avt_i || D1 || T2); D2 is 32 bytes, x5 is NONCE_LEN bytes
    MS3_bytes = mask(D2 + x5, avt_i, D1, T2)

    # SK = h(avt_i || x4 || D2 || x5 || SID_j || D1)
    SK_Ui_SSj = h(avt_i, x4, D2, x5, SID_J, D1)

    # MS4 = h(D2 || x5 || D1 || SK || T2)
    MS4_bytes = h(D2, x5, D1, SK_Ui_SSj, T2)

    save_session(avt_i, SK_Ui_SSj)
    g.authenticated_avt = avt_i  # available to observers such as the demo console
    print(f"      Session Key (SK): {SK_Ui_SSj.hex()[:16]}...")
    print("  [SERVER] [*] Login Accepted. Sending response to client.")
    return jsonify({"MS3": MS3_bytes.hex(), "MS4": MS4_bytes.hex(), "T2": T2})


# ---------------------------------------------------------
# Phase 4 support: the shared virtual scene and the public channel
# ---------------------------------------------------------
# Neither is authenticated: the scene is whatever each client renders, and the
# channel is a Dolev-Yao network the adversary can read, inject into and
# replay on. All security comes from the protocol messages themselves.
state_lock = threading.Lock()
mail_arrived = threading.Condition(state_lock)  # wakes long-polling receivers
scene = {}  # avt -> avatar config as currently rendered in the scene
mailboxes = {}  # avt -> list of {"type", "from", "body", "at"}

# Network tap: a simulated network adversary may capture every message addressed
# to an avatar (the channel is Dolev-Yao). Used by the demo's takeover attack.
interceptors = {}  # avt -> callable(msg_type, body)


def deliver(to, msg_type, sender, body):
    tap = interceptors.get(to)
    if tap is not None:
        tap(msg_type, body)
        return
    with state_lock:
        mailboxes.setdefault(to, []).append(
            {"type": msg_type, "from": sender, "body": body, "at": time.time()}
        )
        mail_arrived.notify_all()


@app.route("/api/scene/<avt>", methods=["PUT"])
def scene_render(avt):
    """A client renders an avatar under the name `avt` (no authentication, as in a real scene)."""
    try:
        config = AvatarConfig.from_dict(request.json or {})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    with state_lock:
        scene[avt] = config.to_dict()
    return jsonify({"status": "rendered"})


@app.route("/api/scene/<avt>", methods=["DELETE"])
def scene_leave(avt):
    """The avatar leaves the scene."""
    with state_lock:
        scene.pop(avt, None)
    return jsonify({"status": "left"})


@app.route("/api/scene/<avt>", methods=["GET"])
def scene_view(avt):
    """What any observer sees when looking at avatar `avt` in the scene."""
    with state_lock:
        config = scene.get(avt)
    if config is None:
        return jsonify({"error": "Avatar not in scene"}), 404
    return jsonify(config)


@app.route("/api/channel/send", methods=["POST"])
def channel_send():
    req = request.json or {}
    if not all(isinstance(req.get(k), str) for k in ("to", "from", "type")):
        return jsonify({"error": "Malformed message"}), 400
    deliver(req["to"], req["type"], req["from"], req.get("body"))
    return jsonify({"status": "sent"})


@app.route("/api/channel/recv", methods=["GET"])
def channel_recv():
    """
    Pops the oldest message of `type` for `to` that arrived after `since`.
    With `wait` (seconds, max 10) the request is held open until a message
    arrives -- long polling, so idle clients do not hammer the server.
    """
    to, msg_type = request.args.get("to"), request.args.get("type")
    since = float(request.args.get("since", 0))
    deadline = time.time() + min(max(float(request.args.get("wait", 0)), 0), 10)
    with mail_arrived:
        while True:
            box = mailboxes.get(to, [])
            for i, msg in enumerate(box):
                if msg["type"] == msg_type and msg["at"] >= since:
                    return jsonify(box.pop(i))
            remaining = deadline - time.time()
            if remaining <= 0:
                return jsonify({}), 204
            mail_arrived.wait(remaining)


@app.route("/api/blockchain/<HID>", methods=["GET"])
def blockchain_read(HID):
    """Public ledger read: PK for a pseudo-identity HID."""
    PK = blockchain.retrieve(HID)
    if PK is None:
        return jsonify({"error": "HID not on chain"}), 404
    return jsonify({"HID": HID, "PK": PK})


def find_record_by_avatar(db, avt):
    if hasattr(db, "by_avatar"):
        return db.by_avatar(avt)
    for rec in db.values():
        if rec["avt_i"] == avt:
            return rec
    return None


@app.route("/api/interact/notify", methods=["POST"])
def interact_notify():
    """
    Phase 4, step 2: Ui notifies SS_j that it wants to interact with Uj.
    Receives: {avt_i, avt_j, T, tag} with tag = h(SK_Ui-SSj || "notify" || avt_i || avt_j || T).

    The tag is our addition. Section IV-D of the paper says only that "Ui notifies the
    SS_j" and gives no message format for it, so as specified anyone can make the server
    distribute both parties' commitments for any pair of avatars, and learn from whether
    it succeeds which avatars are logged in. Avatar names are public, so that is a
    presence oracle on every user in the scene, and it sits badly with the anonymity and
    nontraceability of Section V-2.

    Adding the tag is not by itself enough: checking the initiator's session before the
    tag leaks the same bit to a caller that has not authenticated. The order below is
    what closes it.

    SS_j distributes the registered first-image commitments, each encrypted
    under the recipient's login session key:
        D3 = ENC_{SK_Uj-SSj}(FI_i || x3_j)  -> Uj
        D4 = ENC_{SK_Ui-SSj}(FI_j || x3_i)  -> Ui
    Each party gets the counterpart's commitment plus its OWN nonce x3, so it
    can recompute its own commitment from the image the counterpart captured.
    """
    req = request.json or {}
    try:
        avt_i, avt_j = str(req["avt_i"]), str(req["avt_j"])
        T = str(req["T"])
        tag = bytes.fromhex(req["tag"])
        T_val = float(T)
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Malformed notification"}), 400

    print(f"\n[SERVER] --- Interaction notification: {avt_i} -> {avt_j} ---")
    if abs(time.time() - T_val) > TS_WINDOW:
        return jsonify({"error": "Timestamp expired"}), 401

    sessions = load_sessions()

    # Whether an avatar is logged in must not be observable to a caller that has not
    # authenticated. Avatar names are public -- everyone in the scene can read them -- so
    # a reply that distinguishes "no session" from "bad tag" is a presence oracle on any
    # name. Check the tag first, against a throwaway key when there is no session, and
    # give one answer for every unauthenticated outcome.
    SK_i = bytes.fromhex(sessions[avt_i]["SK"]) if avt_i in sessions else generate_random_nonce(32)
    if avt_i not in sessions or not hmac.compare_digest(h(SK_i, "notify", avt_i, avt_j, T), tag):
        print("[SERVER] [ERROR] Notification tag invalid.")
        return jsonify({"error": "Notification authentication failed"}), 401
    # Past this point the caller holds a live session key, so it may be told why a
    # request for a particular counterpart cannot be served.
    if avt_j not in sessions:
        return jsonify({"error": "Target avatar has no active session"}), 404
    SK_j = bytes.fromhex(sessions[avt_j]["SK"])

    db = load_db()
    rec_i, rec_j = find_record_by_avatar(db, avt_i), find_record_by_avatar(db, avt_j)
    FI_i, x3_i = bytes.fromhex(rec_i["FI_i"]), bytes.fromhex(rec_i["x3"])
    FI_j, x3_j = bytes.fromhex(rec_j["FI_i"]), bytes.fromhex(rec_j["x3"])

    print("  [SERVER] [+] Encrypting first-image commitments D3 -> Uj, D4 -> Ui...")
    D3 = sym_ENC(SK_j, FI_i + x3_j)
    D4 = sym_ENC(SK_i, FI_j + x3_i)
    deliver(avt_j, "D3", "SS", {"D3": D3.hex(), "peer": avt_i})
    return jsonify({"D4": D4.hex()})


@app.route("/api/scene", methods=["GET"])
def scene_list():
    """Everyone currently visible in the scene."""
    with state_lock:
        return jsonify({"avatars": dict(scene)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Scenario Server SS_j (protocol only; the demo console is src/demo/console.py)"
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--debug", action="store_true", help="Enable the Flask debugger (never on an untrusted network)"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Starting Scenario Server (Laptop).")
    print(f"Server Identity: {SID_J}")
    print(f"Server Public Key PK_SSj loaded from {os.path.basename(SERVER_KEYS_FILE)}")
    print(f"Local IP for Mobile Client: {lan_ip()}:{args.port}")
    print("=" * 60)
    serve(app, args.port, debug=args.debug)
