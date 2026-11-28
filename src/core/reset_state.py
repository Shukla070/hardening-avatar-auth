"""
Wipes all runtime state: server DB, client DB, simulated blockchain and server keys.

Usage: python reset_state.py [--keep-keys]
"""

import os
import sys

from config import DATA_DIR

STATE_FILES = [
    "server_db.json",
    "server_sessions.json",
    "client_db.json",
    "client_replay.json",
    "blockchain.json",
]
KEY_FILES = ["server_keys.pem"]

if __name__ == "__main__":
    targets = STATE_FILES if "--keep-keys" in sys.argv else STATE_FILES + KEY_FILES
    for name in targets:
        path = os.path.join(DATA_DIR, name)
        if os.path.exists(path):
            os.remove(path)
            print(f"[-] Removed {name}")
    print("[*] State reset complete.")
