"""
Simulated blockchain ledger.

Holds only (HID_i, PK_i) pairs -- a pseudo-identity and a public key per user --
which keeps activity unlinkable across scenario servers (paper Section III-A).
Stored as a JSON file; append-only: an HID can be anchored once.
"""

import os

import storage
from config import DATA_DIR

BLOCKCHAIN_FILE = os.path.join(DATA_DIR, "blockchain.json")


class BlockchainSim:
    """Public ledger mapping HID_i -> PK_i; avoids a single point of failure and gives auditability."""

    def __init__(self):
        with storage.lock:
            if not os.path.exists(BLOCKCHAIN_FILE):
                storage.write_json(BLOCKCHAIN_FILE, {})

    def upload(self, HID_i, PK_i):
        """Anchors a pseudo-identity and its public key. Raises ValueError if HID_i is already anchored."""
        with storage.lock:
            data = storage.read_json(BLOCKCHAIN_FILE)
            if HID_i in data:
                raise ValueError(f"Blockchain Immutability Error: HID {HID_i} is already anchored.")
            data[HID_i] = PK_i
            storage.write_json(BLOCKCHAIN_FILE, data)
        return True, "Uploaded to blockchain successfully."

    def retrieve(self, hid):
        """Returns the public key anchored under `hid`, or None."""
        return storage.read_json(BLOCKCHAIN_FILE).get(hid)

    def all_entries(self):
        """The whole ledger, {HID: PK}."""
        return storage.read_json(BLOCKCHAIN_FILE)
