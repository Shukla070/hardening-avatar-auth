"""
Shared configuration for the Scenario Server and the Mobile Client.
Values that both sides must agree on live here so they never drift apart.
"""

import os

# Unique identifier SID_j of this Scenario Server (paper Section IV-A)
SID_J = "ScenarioServer_VirtualClassroom_01"

# Network
DEFAULT_PORT = 5000

# Random values x_i in Z_q*: the paper sizes them at 160 bits (Section VI-C)
NONCE_LEN = 20

# Permissible time threshold (delta T) for timestamp freshness checks, in seconds
TS_WINDOW = 30

# Lifetime of a login session key SK_Ui-SSj on the server, in seconds
SESSION_TTL = 3600

# How long an avatar waits for its counterpart's next message during
# avatar-to-avatar authentication, in seconds
INTERACT_TIMEOUT = 30

# Real (camera) biometrics -- see biometric_camera.py and crypto_utils.Gen_FACE
# Face models (OpenCV model zoo), downloaded on first use; git-ignored
MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models"))
FACE_BITS = 63  # reliable embedding dimensions kept per user = BCH code length
FACE_BCH_K = 16  # BCH(63, 16) corrects up to 11 flipped bits
FACE_ENROL_FRAMES = 5  # frames averaged at registration
FACE_LOGIN_FRAMES = 3  # frames averaged at login

# Persistent state (databases, simulated blockchain, server keys).
# METAVERSE_AUTH_DATA_DIR overrides the location (the test suite uses a temp dir).
DATA_DIR = os.path.abspath(
    os.environ.get("METAVERSE_AUTH_DATA_DIR") or os.path.join(os.path.dirname(__file__), "..", "..", "data")
)
os.makedirs(DATA_DIR, exist_ok=True)
