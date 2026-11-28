"""
JSON file storage shared by the server, the simulated blockchain and the clients.

The web apps serve requests on several threads at once. Every read and write of
a data file goes through `lock`, and read-modify-write sequences hold it for the
whole sequence (`with storage.lock: ...`), so two simultaneous requests can
neither lose each other's update nor read a half-written file.
"""

import json
import os
import threading

lock = threading.RLock()


def read_json(path, default=None):
    """Returns the parsed contents of `path`, or `default` ({} if None) if it does not exist."""
    with lock:
        if not os.path.exists(path):
            return {} if default is None else default
        with open(path, encoding="utf-8") as f:
            return json.load(f)


def write_json(path, data, indent=4):
    """Replaces the contents of `path` with `data`."""
    with lock, open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent)
