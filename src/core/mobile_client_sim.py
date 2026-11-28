"""
User device SD_i (paper Section IV), as a command-line client.

Implements the user side of registration (IV-B), login and mutual
authentication (IV-C), and avatar-to-avatar authentication (IV-D), talking to
the scenario server over HTTP. The web demo's device agent (device_app.py)
calls the same functions.

Usage: python mobile_client_sim.py <register|login|interact> <SERVER[:PORT]> [options]
"""

import argparse
import hmac
import json
import os
import sys
import time

import requests

import storage
from avatar_sim import AvatarConfig, capture_appearance
from biometric_sim import create_biometric_template, rescan_biometric
from config import (
    DATA_DIR,
    DEFAULT_PORT,
    FACE_BITS,
    FACE_ENROL_FRAMES,
    FACE_LOGIN_FRAMES,
    INTERACT_TIMEOUT,
    NONCE_LEN,
    TS_WINDOW,
)
from crypto_utils import (
    FE_T,
    ECCurveSim,
    Gen_BIO,
    Gen_FACE,
    Rep_BIO,
    Rep_FACE,
    asym_DEC,
    face_code_capacity,
    generate_random_nonce,
    h,
    mask,
    sym_DEC,
    sym_ENC,
    xor_bytes,
)

CLIENT_DB_FILE = os.path.join(DATA_DIR, "client_db.json")


def save_client_db(data):
    storage.write_json(CLIENT_DB_FILE, data)


def load_client_db():
    """Profiles registered on this device: {profile: stored SD_i values}."""
    return storage.read_json(CLIENT_DB_FILE)


def base_url(server):
    """Accepts "IP", "IP:PORT", or a full base URL such as https://host.example.com."""
    if server.startswith(("http://", "https://")):
        return server.rstrip("/")
    return f"http://{server}" if ":" in server else f"http://{server}:{DEFAULT_PORT}"


def fetch_params(server):
    """Retrieves the public system parameters published in the Initialization phase."""
    resp = requests.get(f"{base_url(server)}/api/params", timeout=5)
    resp.raise_for_status()
    return resp.json()


def default_avatar_seed(avt_i):
    """Deterministic avatar design for an avatar name when --avatar-seed is not given."""
    return int.from_bytes(h("avatar-seed", avt_i)[:4], "big")


def sk_storage_key(ID_i, PW_i, r_i):
    """Key protecting sk_i at rest; domain-separated from the h(ID_i || PW_i || r_i) mask."""
    return h("sk_i-at-rest", ID_i, PW_i, r_i)


def unlock_private_key(user, ID_i, PW_i, r_i):
    """Recovers sk_i from the local DB. Raises on wrong credentials (AES-GCM tag check)."""
    pem = sym_DEC(sk_storage_key(ID_i, PW_i, r_i), bytes.fromhex(user["enc_sk_i"]))
    return ECCurveSim.deserialize_private_key(pem)


def _face_frames(args, n_frames):
    """Camera frames for this operation: handed in by the web demo, or grabbed from the webcam (--camera)."""
    frames = getattr(args, "face_frames", None)
    if frames:
        return frames
    if getattr(args, "camera", False):
        import biometric_camera

        print(f"  [+] Capturing {n_frames} frames from the webcam — look at the camera...")
        return biometric_camera.capture_from_webcam(n_frames)
    return None


def run_register(args):
    url = f"{base_url(args.server)}/api/register"

    # 1. Start Computation Timer
    start_comp = time.time()

    # --- User Inputs ---
    # In a real system, ID_i and PW_i are typed by the user,
    # and BIO_i is captured by the XR device's camera/sensor.
    ID_i = args.id
    PW_i = args.pw
    avt_i = args.avatar
    avatar_seed = args.avatar_seed if args.avatar_seed is not None else default_avatar_seed(avt_i)
    avatar = AvatarConfig.from_seed(avatar_seed)

    print("\n--- [PHASE 2: REGISTRATION] ---")
    print(f"[*] Starting Registration for User: {ID_i} (profile '{args.user}')")

    frames = _face_frames(args, FACE_ENROL_FRAMES)
    if frames:
        # Real biometrics: camera -> face -> embedding -> face fuzzy extractor
        import biometric_camera

        try:
            template = biometric_camera.template(frames)
        except ValueError as e:
            print(f"[ERROR] {e}")
            return False
        bio_mode = "camera"
        print(f"  [+] Captured face from the camera: {len(frames)} frames -> 128-number embedding")
        print("  [+] Fuzzy Extractor Gen(BIO_i) -> biometric key r_i + helper data sigma_i...")
        r_i, sigma_i = Gen_FACE(template)
    else:
        # Simulated biometrics (biometric_sim.py): a seeded "face" vector
        face_embedding, BIO_i = create_biometric_template(user_seed=args.bio_seed)
        bio_mode = "sim"
        print(f"  [+] Captured Face Embedding (simulated): {face_embedding.shape[0]}-dim vector")
        print(f"      Sample dims: [{', '.join(f'{v:.4f}' for v in face_embedding[:6])}...]")
        print(f"      Quantized BIO_i (32 bytes): {BIO_i.hex()[:32]}...")
        print("  [+] Fuzzy Extractor Gen(BIO_i) -> biometric key r_i + helper data sigma_i...")
        r_i, sigma_i = Gen_BIO(BIO_i)
    print(f"      r_i (biometric key): {r_i.hex()[:16]}...")

    # Random selection
    print("  [+] Generating random nonce (x1) and ECC Keypair (sk_i, PK_i)...")
    x1 = generate_random_nonce()
    sk_i = ECCurveSim.generate_private_key()
    PK_i = ECCurveSim.derive_public_key(sk_i)
    PK_i_pem = ECCurveSim.serialize_public_key(PK_i)

    # Compute HID
    HID_i_hex = h(ID_i, r_i, x1).hex()
    print(f"  [+] Computed Pseudo-Identity HID_i = h(ID_i || r_i || x1) -> {HID_i_hex[:16]}...")

    # Stop Computation Timer (Phase 1)
    comp_time_1 = time.time() - start_comp

    payload = {
        "HID_i": HID_i_hex,
        "PK_i": PK_i_pem,
        "avt_i": avt_i,
        # Avatar as presented in the XR registration session; SS_j captures Img_i from it
        "avatar": avatar.to_dict(),
    }

    print(f"  [+] Presenting avatar design (seed {avatar_seed}) for first-image capture...")
    print("[*] Sending Registration Request to Server (HID_i, PK_i, avt_i, avatar)...")
    start_net = time.time()
    resp = requests.post(url, json=payload)
    net_time = time.time() - start_net

    if resp.status_code != 200:
        print(f"[ERROR] Registration Failed: {resp.text}")
        return False

    data = resp.json()
    K = data["K"]

    # Resume Computation Timer
    start_comp2 = time.time()

    # Decrypt using User's Private Key (ECIES)
    print("  [+] Received Server Payload. Decrypting ECIES payload with Private Key (sk_i)...")
    decrypted_bytes = asym_DEC(sk_i, bytes.fromhex(K))
    dec_data = json.loads(decrypted_bytes.decode("utf-8"))

    RID_i = bytes.fromhex(dec_data["RID_i"])
    D1 = bytes.fromhex(dec_data["D1"])
    print("      Successfully recovered RID_i and D1!")

    print("  [+] Masking parameters via XOR (HRID_i, HD1) and computing local integrity (UG_i)...")
    HRID_i = xor_bytes(RID_i, h(ID_i, PW_i, r_i))
    HD1 = xor_bytes(D1, h(ID_i, PW_i, r_i))
    UG_i = h(RID_i, D1, PW_i, r_i, avt_i)

    # Store what the paper specifies: {HID_i, sigma_i, avt_i, HRID_i, HD1, UG_i}
    # ID_i, PW_i, BIO_i are NEVER stored -- user must re-provide them at login.
    # Deviation: sk_i is also kept, because avatar authentication needs D8 = D7 * sk_i,
    # but only encrypted under a key derived from (ID_i, PW_i, r_i).
    # The face embedding seed is stored only for simulation (to re-generate the same face).
    print("  [+] Storing masked parameters securely in local device DB...")
    print("      NOTE: ID_i, PW_i, BIO_i are NOT stored (per paper's security model)")
    profile = {
        "HID_i": HID_i_hex,
        "sigma_i": sigma_i.hex(),
        "avt_i": avt_i,
        "HRID_i": HRID_i.hex(),
        "HD1": HD1.hex(),
        "UG_i": UG_i.hex(),
        "enc_sk_i": sym_ENC(sk_storage_key(ID_i, PW_i, r_i), ECCurveSim.serialize_private_key(sk_i)).hex(),
        # The user's own avatar design (public: it is rendered to everyone in the scene)
        "avatar": avatar.to_dict(),
        # Which fuzzy extractor sigma_i belongs to: "camera" (real face) or "sim"
        "bio_mode": bio_mode,
        # The repaired login's first pseudonym, derived from what the server just issued.
        # It is not new secret material: anyone holding (RID_i, D1) can recompute it.
        "P": h(RID_i, D1, b"\x00").hex(),
    }
    if bio_mode == "sim":
        # Simulation-only: the seed lets login re-generate the same "face" with noise
        profile["_sim_embedding_seed"] = args.bio_seed
    with storage.lock:  # read-modify-write of the device's profile file
        db = load_client_db()
        db[args.user] = profile
        save_client_db(db)

    comp_time_2 = time.time() - start_comp2

    print("\n[SUCCESS] Registration Complete!")
    print(f"  - Computation Time: {(comp_time_1 + comp_time_2) * 1000:.2f} ms")
    print(f"  - Network/Server Time: {net_time * 1000:.2f} ms")
    print(f"  - Identity Anchored to HID: {HID_i_hex[:10]}...")
    return True


def run_login(args):
    url = f"{base_url(args.server)}/api/login"

    db = load_client_db()
    if args.user not in db:
        print(f"[ERROR] No registered profile '{args.user}' found. Run register first.")
        return False

    user = db[args.user]
    HID_i_hex = user["HID_i"]
    SID_j = fetch_params(args.server)["SID_j"]

    print("\n--- [PHASE 3: LOGIN & AUTHENTICATION] ---")
    print(f"[*] Initiating Login for profile '{args.user}' (HID stays on device)...")

    start_comp = time.time()

    # --- User re-provides credentials at login (NOT read from DB) ---
    # In a real system, the user types ID/PW and the camera re-captures their face.
    ID_i = args.id
    PW_i = args.pw

    sigma_i = bytes.fromhex(user["sigma_i"])
    try:
        if user.get("bio_mode") == "camera":
            # Real biometrics: a fresh capture of the face
            import biometric_camera

            frames = _face_frames(args, FACE_LOGIN_FRAMES)
            if not frames:
                print(
                    "[ERROR] This profile was enrolled with a camera: log in with --camera (or the web demo)"
                )
                return False
            print(f"  [+] Captured face from the camera: {len(frames)} frames")
            print("  [+] Running Fuzzy Extractor Rep(BIO'_i, sigma_i) to reproduce Biometric Key (r_i)...")
            r_i = Rep_FACE(biometric_camera.template(frames), sigma_i)
            bio_note = f"camera, up to {face_code_capacity()} of {FACE_BITS} bits may differ"
        else:
            # Simulated biometrics: re-scan the seeded "face" with noise
            embedding_seed = args.bio_seed if args.bio_seed is not None else user["_sim_embedding_seed"]
            original_embedding, original_bio = create_biometric_template(user_seed=embedding_seed)
            noisy_embedding, noisy_bio, byte_errors, cosine_sim = rescan_biometric(original_embedding)
            print("  [+] Biometric Re-scan (simulating noisy face capture)...")
            print(f"      Original quantized: {original_bio.hex()[:32]}...")
            print(f"      Re-scan quantized:  {noisy_bio.hex()[:32]}...")
            # Diagnostics only: a real device never sees the enrolled template, so the
            # Fuzzy Extractor alone decides whether the re-scan is close enough.
            print(f"      [sim] Byte errors vs enrolment: {byte_errors}/32  (RS tolerance: <={FE_T})")
            print(f"      [sim] Cosine similarity: {cosine_sim:.6f}  (same person: >0.85)")
            print("  [+] Running Fuzzy Extractor Rep(BIO'_i, sigma_i) to reproduce Biometric Key (r_i)...")
            r_i = Rep_BIO(noisy_bio, sigma_i)
            bio_note = f"{byte_errors}/{FE_T} bytes"
    except ValueError as e:
        print(f"[ERROR] {e}")
        print("        Biometric does not match the enrolled template. Aborting login.")
        return False
    print(f"      Recovered r_i: {r_i.hex()[:16]}...")

    # Unmask stored credentials: RID'_i = HRID_i XOR h(ID_i || PW_i || r'_i)
    print("  [+] Unmasking stored credentials using local XOR...")
    RID_i = xor_bytes(bytes.fromhex(user["HRID_i"]), h(ID_i, PW_i, r_i))
    D1 = xor_bytes(bytes.fromhex(user["HD1"]), h(ID_i, PW_i, r_i))

    # Local Integrity Check: UG'_i = h(RID'_i || D'_1 || PW_i || r'_i || avt_i) =? UG_i
    print("  [+] Verifying Local Integrity Hash (UG_i)...")
    UG_i_calc = h(RID_i, D1, PW_i, r_i, user["avt_i"])
    if not hmac.compare_digest(UG_i_calc, bytes.fromhex(user["UG_i"])):
        print("[ERROR] Local Integrity Check Failed!")
        print("        Wrong ID, password, or biometric. Aborting login.")
        return False
    print("      [OK] UG_i matches -- credentials verified locally.")
    sk_i = unlock_private_key(user, ID_i, PW_i, r_i)

    repaired = bool(getattr(args, "repaired", False)) and user.get("P")
    if repaired:
        print("  [+] Repaired login: ephemeral key r_u, point R_u, and the one-time pseudonym...")
        r_u = ECCurveSim.generate_private_key()
        carried = ECCurveSim.point_to_bytes(ECCurveSim.derive_public_key(r_u))
    else:
        print("  [+] Generating random nonce (x4) and constructing Login Payload (MS1, MS2, T1)...")
        r_u, carried = None, generate_random_nonce()
    T1 = str(time.time())

    # MS1 & MS2 (per paper Section IV-C; the repaired login carries R_u where x4 was)
    # Use length-prefix to encode avt_i so server can recover exact boundary
    avt_bytes = user["avt_i"].encode("utf-8")
    avt_and_x4 = len(avt_bytes).to_bytes(2, "big") + avt_bytes + carried
    MS1 = mask(avt_and_x4, RID_i, D1, T1)
    MS2 = h(RID_i, D1, user["avt_i"], carried, T1)

    comp_time_1 = time.time() - start_comp

    # MSG1 = {MS1, MS2, T1}: no identifier is sent, so logins are unlinkable
    payload = {"MS1": MS1.hex(), "MS2": MS2.hex(), "T1": T1}
    if repaired:
        payload["P"] = user["P"]

    print("[*] Sending Login Request to Server...")
    start_net = time.time()
    resp = requests.post(url, json=payload)
    net_time = time.time() - start_net

    if resp.status_code != 200:
        print(f"[ERROR] Login Failed: {resp.text}")
        return False

    data = resp.json()
    T2 = data["T2"]
    MS3_hex = data["MS3"]
    MS4_hex = data["MS4"]

    start_comp2 = time.time()

    # Check T2 freshness
    print("  [+] Server response received. Checking Timestamp freshness (T2)...")
    if abs(time.time() - float(T2)) > TS_WINDOW:
        print("[ERROR] Server timestamp T2 expired!")
        return False

    # Recover (D2 || x5) = MS3 XOR h(avt_i || D1 || T2)
    print("  [+] Recovering (D2 || x5) by XOR unmasking MS3...")
    D2_x5 = mask(bytes.fromhex(MS3_hex), user["avt_i"], D1, T2)

    # D2 is 32 bytes (SHA-256 output); x5 is NONCE_LEN bytes, or a 33-byte point when
    # the repaired login replaced it with the server's ephemeral R_s.
    D2 = D2_x5[:32]
    second = D2_x5[32:] if repaired else D2_x5[32 : 32 + NONCE_LEN]

    # SK = h(avt_i || x4 || D2 || x5 || SID_j || D1), with the Diffie-Hellman shared
    # secret Z appended when the repaired login is in use.
    print("  [+] Deriving Mutual Session Key (SK) locally...")
    if repaired:
        Z = ECCurveSim.derive_shared_secret(r_u, ECCurveSim.point_from_bytes(second))
        SK_bytes = h(user["avt_i"], carried, D2, second, SID_j, D1, Z)
        del r_u  # the client discards its ephemeral scalar too
    else:
        SK_bytes = h(user["avt_i"], carried, D2, second, SID_j, D1)

    # Verify MS4: MS4' = h(D2 || x5 || D1 || SK || T2)  =? MS4
    print("  [+] Verifying Server's Response Hash (MS4)...")
    MS4_calc = h(D2, second, D1, SK_bytes, T2)
    if not hmac.compare_digest(MS4_calc, bytes.fromhex(MS4_hex)):
        print("[ERROR] MS4 verification failed! Server response is invalid.")
        return False
    print("      [OK] MS4 matches -- Server authenticated successfully.")

    if repaired:
        # Only now, with the server authenticated, does the pseudonym advance.
        with storage.lock:
            db = load_client_db()
            db[args.user]["P"] = h(bytes.fromhex(payload["P"]), SK_bytes).hex()
            save_client_db(db)

    SK = SK_bytes.hex()

    comp_time_2 = time.time() - start_comp2

    print("\n[SUCCESS] Login & Mutual Auth Complete!")
    print(f"  - Computation Time: {(comp_time_1 + comp_time_2) * 1000:.2f} ms")
    print(f"  - Network/Server Time: {net_time * 1000:.2f} ms")
    print(f"  - Biometric: {bio_note}")
    print(f"  - Established Session Key (SK): {SK[:16]}...")
    # In-memory session state for the avatar authentication phase
    return {
        "avt_i": user["avt_i"],
        "HID_i": HID_i_hex,
        "SK": SK_bytes,
        "sk_i": sk_i,
        "avatar": user["avatar"],
    }


# ---------------------------------------------------------
# Phase 4: Avatar-to-Avatar Authentication (paper Section IV-D)
# ---------------------------------------------------------
REPLAY_FILE = os.path.join(DATA_DIR, "client_replay.json")


class InteractionError(Exception):
    """Avatar-to-avatar authentication failed or timed out."""

    pass


def seen_before(user, value_hex, T):
    """Per-profile replay cache for MS5: rejects a value already accepted inside its window."""
    now = time.time()
    with storage.lock:
        cache = storage.read_json(REPLAY_FILE)
        mine = {k: until for k, until in cache.get(user, {}).items() if until > now}
        if value_hex in mine:
            return True
        mine[value_hex] = float(T) + TS_WINDOW
        cache[user] = mine
        storage.write_json(REPLAY_FILE, cache)
    return False


class Channel:
    """Client view of the scene, the public channel and the blockchain, all hosted by SS_j."""

    def __init__(self, server, me):
        self.url = base_url(server)
        self.me = me
        # Only accept messages that arrive after we joined (server clock)
        self.since = fetch_params(server)["server_time"]
        self.http = requests.Session()  # keep-alive: one connection instead of one per poll

    def render(self, avatar_dict):
        self.http.put(f"{self.url}/api/scene/{self.me}", json=avatar_dict, timeout=5).raise_for_status()

    def leave(self):
        try:
            self.http.delete(f"{self.url}/api/scene/{self.me}", timeout=5)
        except requests.RequestException:
            pass

    def capture(self, avt):
        """Looks at avatar `avt` in the scene and captures its appearance features Img."""
        resp = self.http.get(f"{self.url}/api/scene/{avt}", timeout=5)
        if resp.status_code != 200:
            raise InteractionError(f"Avatar {avt} is not visible in the scene")
        return capture_appearance(AvatarConfig.from_dict(resp.json()))

    def send(self, to, msg_type, body):
        self.http.post(
            f"{self.url}/api/channel/send",
            json={"to": to, "from": self.me, "type": msg_type, "body": body},
            timeout=5,
        ).raise_for_status()

    def recv(self, msg_type, expect_from=None, timeout=INTERACT_TIMEOUT):
        deadline = time.time() + timeout
        while time.time() < deadline:
            wait = max(0.0, min(3.0, deadline - time.time()))
            resp = self.http.get(
                f"{self.url}/api/channel/recv",
                timeout=wait + 5,
                params={"to": self.me, "type": msg_type, "since": self.since, "wait": wait},
            )
            if resp.status_code == 200:
                msg = resp.json()
                if expect_from is None or msg["from"] == expect_from:
                    return msg
                print(f"      [!] Ignoring '{msg_type}' claiming to be from {msg['from']}")
            else:
                time.sleep(0.1)
        raise InteractionError(f"Timed out waiting for '{msg_type}'")

    def lookup_pk(self, HID):
        """Retrieves PK from the blockchain using HID."""
        resp = self.http.get(f"{self.url}/api/blockchain/{HID}", timeout=5)
        if resp.status_code != 200:
            raise InteractionError("HID not found on blockchain")
        return ECCurveSim.deserialize_public_key(resp.json()["PK"])


def check_fresh(T, name):
    if abs(time.time() - float(T)) > TS_WINDOW:
        raise InteractionError(f"Timestamp {name} is not fresh")


def split_commitment(plaintext):
    """DEC(D3/D4) = FI (32 bytes) || x3 (NONCE_LEN bytes)"""
    return plaintext[:32], plaintext[32 : 32 + NONCE_LEN]


def interact_initiate(session, ch, avt_j):
    """Ui's side: steps 1, 4 and 6."""
    avt_i, SK_i, sk_i = session["avt_i"], session["SK"], session["sk_i"]
    comp = 0.0

    # Step 1: capture Img_j of avt_j and send the interaction request; notify SS_j
    print(f"  [1] Capturing appearance Img_j of {avt_j} and sending interaction request...")
    Img_j = ch.capture(avt_j)
    ch.send(avt_j, "request", {"Img_j": Img_j.hex(), "HID_i": session["HID_i"], "avt_i": avt_i})
    T = str(time.time())
    resp = requests.post(
        f"{ch.url}/api/interact/notify",
        json={"avt_i": avt_i, "avt_j": avt_j, "T": T, "tag": h(SK_i, "notify", avt_i, avt_j, T).hex()},
        timeout=5,
    )
    if resp.status_code != 200:
        raise InteractionError(f"SS_j refused notification: {resp.text.strip()}")
    D4 = bytes.fromhex(resp.json()["D4"])

    # Step 4: on {Img_i, HID_j, avt_j}, prove possession of our commitment
    reply = ch.recv("reply", expect_from=avt_j)["body"]
    print("  [4] Received counterpart's capture of us; computing (D5, MS5)...")
    PK_j = ch.lookup_pk(reply["HID_j"])  # network I/O, kept out of the timed section
    t0 = time.perf_counter()
    FI_j, x3_i = split_commitment(sym_DEC(SK_i, D4))
    FI_i_prime = h(bytes.fromhex(reply["Img_i"]), x3_i)  # FI'_i = h(Img_i || x3)
    x6 = ECCurveSim.generate_private_key()
    D5 = ECCurveSim.point_to_bytes(ECCurveSim.derive_public_key(x6))  # D5 = x6 * P
    D6 = ECCurveSim.derive_shared_secret(x6, PK_j)  # D6 = x6 * PK_j
    T4 = str(time.time())
    MS5 = h(avt_j, D6, FI_i_prime, T4)
    comp += time.perf_counter() - t0
    ch.send(avt_j, "auth1", {"D5": D5.hex(), "MS5": MS5.hex(), "T4": T4})

    # Step 6: verify Uj
    msg = ch.recv("auth2", expect_from=avt_j)["body"]
    print("  [6] Received (D7, MS6, T5); verifying counterpart...")
    t0 = time.perf_counter()
    check_fresh(msg["T5"], "T5")
    D7 = ECCurveSim.point_from_bytes(bytes.fromhex(msg["D7"]))
    D8 = ECCurveSim.derive_shared_secret(sk_i, D7)  # D8 = D7 * sk_i
    SK_ij = h(D6, D8)
    MS6_calc = h(avt_i, D8, SK_ij, FI_j, msg["T5"])
    comp += time.perf_counter() - t0
    if not hmac.compare_digest(MS6_calc, bytes.fromhex(msg["MS6"])):
        raise InteractionError("MS6 mismatch: counterpart is not the genuine registered avatar")
    print(f"      [OK] MS6 verified -- {avt_j} authenticated.")
    return SK_ij, comp


def interact_respond(session, ch, request_msg=None):
    """Uj's side: steps 3 and 5. `request_msg` is the step-1 message if already received."""
    avt_j, SK_j, sk_j = session["avt_i"], session["SK"], session["sk_i"]
    comp = 0.0

    if request_msg is None:
        print(f"  [*] {avt_j} waiting for an interaction request...")
        request_msg = ch.recv("request")["body"]
    avt_i = request_msg["avt_i"]
    print(f"  [*] Request from {avt_i}; waiting for D3 from SS_j...")
    while True:
        d3_msg = ch.recv("D3", expect_from="SS")["body"]
        if d3_msg["peer"] == avt_i:
            break
    D3 = bytes.fromhex(d3_msg["D3"])

    # Step 3: capture Img_i of avt_i and send it back
    print(f"  [3] Capturing appearance Img_i of {avt_i} and replying...")
    Img_i = ch.capture(avt_i)
    ch.send(avt_i, "reply", {"Img_i": Img_i.hex(), "HID_j": session["HID_i"], "avt_j": avt_j})

    # Step 5: verify Ui, then answer
    msg = ch.recv("auth1", expect_from=avt_i)["body"]
    print("  [5] Received (D5, MS5, T4); verifying initiator...")
    check_fresh(msg["T4"], "T4")
    if seen_before(avt_j, msg["MS5"], msg["T4"]):
        raise InteractionError("Replayed MS5 rejected")
    PK_i = ch.lookup_pk(request_msg["HID_i"])  # I/O above is kept out of the timed section
    t0 = time.perf_counter()
    FI_i, x3_j = split_commitment(sym_DEC(SK_j, D3))
    D5 = ECCurveSim.point_from_bytes(bytes.fromhex(msg["D5"]))
    D6 = ECCurveSim.derive_shared_secret(sk_j, D5)  # D6 = D5 * sk_j
    if not hmac.compare_digest(h(avt_j, D6, FI_i, msg["T4"]), bytes.fromhex(msg["MS5"])):
        raise InteractionError("MS5 mismatch: initiator is not the genuine registered avatar")
    print(f"      [OK] MS5 verified -- {avt_i} authenticated.")

    FI_j_prime = h(bytes.fromhex(request_msg["Img_j"]), x3_j)  # FI'_j = h(Img_j || x3)
    x7 = ECCurveSim.generate_private_key()
    D7 = ECCurveSim.point_to_bytes(ECCurveSim.derive_public_key(x7))  # D7 = x7 * P
    D8 = ECCurveSim.derive_shared_secret(x7, PK_i)  # D8 = x7 * PK_i
    SK_ij = h(D6, D8)
    T5 = str(time.time())
    MS6 = h(avt_i, D8, SK_ij, FI_j_prime, T5)
    comp += time.perf_counter() - t0
    ch.send(avt_i, "auth2", {"D7": D7.hex(), "MS6": MS6.hex(), "T5": T5})
    return SK_ij, comp


def run_interact_session(session, server, peer=None, ch=None, request_msg=None, keep_scene=False):
    """
    Phase IV-D for a session that is already logged in: initiate with `peer`, or
    respond (to `request_msg` if it was already received on `ch`).
    Returns {"SK_ij", "comp_ms", "peer"} or False.
    """
    print("\n--- [PHASE 4: AVATAR AUTHENTICATION] ---")
    own_channel = ch is None
    if own_channel:
        ch = Channel(server, session["avt_i"])
        ch.render(session["avatar"])
        print(f"[*] {session['avt_i']} entered the scene.")
    try:
        if peer:
            SK_ij, comp = interact_initiate(session, ch, peer)
        else:
            if request_msg is not None:
                peer = request_msg["avt_i"]
            SK_ij, comp = interact_respond(session, ch, request_msg)
    except (InteractionError, ValueError) as e:
        print(f"[ERROR] Avatar authentication failed: {e}")
        return False
    finally:
        if own_channel and not keep_scene:
            ch.leave()

    print("\n[SUCCESS] Avatar-to-Avatar Mutual Authentication Complete!")
    print(f"  - Protocol Computation Time: {comp * 1000:.2f} ms")
    print(f"  - Established Avatar Session Key (SK_ij): {SK_ij.hex()[:16]}...")
    return {"SK_ij": SK_ij, "comp_ms": comp * 1000, "peer": peer}


def run_interact(args):
    """Logs in, joins the scene, then authenticates as initiator (--peer) or responder (--listen)."""
    if bool(args.peer) == bool(args.listen):
        print("[ERROR] interact needs exactly one of --peer AVATAR or --listen")
        return False
    session = run_login(args)
    if not session:
        return False
    return run_interact_session(session, args.server, peer=args.peer)


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Mobile Client (SD_i) simulator")
    parser.add_argument("command", choices=["register", "login", "interact"])
    parser.add_argument("server", help="Scenario Server address, as IP or IP:PORT")
    parser.add_argument(
        "--user", default="user_01", help="Local profile name in the client DB (not sent to the server)"
    )
    parser.add_argument("--id", default="user_01_avatar", help="Identity ID_i")
    parser.add_argument("--pw", default="SecretPass123", help="Password PW_i")
    parser.add_argument("--avatar", default="Avatar_ID_1001", help="Avatar identity avt_i")
    parser.add_argument(
        "--avatar-seed",
        type=int,
        default=None,
        help="Avatar design seed at registration (default: derived from --avatar)",
    )
    parser.add_argument(
        "--bio-seed",
        type=int,
        default=None,
        help="Simulated face identity (register: default 42; login: default = enrolled face)",
    )
    parser.add_argument(
        "--camera",
        action="store_true",
        help="use the webcam for the face (real biometrics) instead of --bio-seed",
    )
    parser.add_argument(
        "--repaired",
        action="store_true",
        help="login with the repaired MSG1: a one-time pseudonym and an ephemeral "
        "Diffie-Hellman value in place of the nonce x4 (see server.login_repaired)",
    )
    parser.add_argument("--peer", help="interact: avatar to authenticate with (initiator)")
    parser.add_argument("--listen", action="store_true", help="interact: wait for a request (responder)")
    args = parser.parse_args(argv)
    if args.command == "register" and args.bio_seed is None:
        args.bio_seed = 42
    return args


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    handlers = {"register": run_register, "login": run_login, "interact": run_interact}
    ok = handlers[args.command](args)
    sys.exit(0 if ok else 1)
