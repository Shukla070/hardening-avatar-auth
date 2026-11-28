"""
Records what this device actually sends and receives, for the device page.

Every HTTP request the device makes goes through requests.Session.request;
install() wraps it once, and the protocol messages among that traffic are
turned into readable entries (direction, counterpart, message, fields).
Housekeeping traffic -- health checks, heartbeats to the demo console, idle
mailbox polls -- is ignored. Nothing here changes what is sent.
"""

import collections
import itertools
import json
import threading
import time
from urllib.parse import urlparse

import requests

_lock = threading.Lock()
_entries = collections.deque(maxlen=200)
_ids = itertools.count(1)

# Avatar-to-avatar messages on the public channel (paper Fig. 4)
CHANNEL_TITLES = {
    "request": "1 · Authentication request",
    "reply": "3 · Appearance capture",
    "auth1": "4 · Authentication proof",
    "auth2": "5 · Authentication proof",
    "D3": "Encrypted commitment (D3)",
}


def _short(value):
    """A readable, shortened rendering of one field value, plus its size."""
    if isinstance(value, dict):
        return {"v": "avatar design parameters", "size": len(json.dumps(value))}
    text = str(value)
    if text.startswith("-----BEGIN PUBLIC KEY-----"):
        return {"v": "EC public key (P-256)", "size": len(text)}
    if len(text) > 16 and all(c in "0123456789abcdef" for c in text):
        return {"v": text[:12] + "…", "size": len(text) // 2}
    try:  # timestamps travel as decimal strings
        stamp = float(text)
        if stamp > 1e9:
            return {
                "v": time.strftime("%H:%M:%S", time.localtime(stamp)) + f".{int(stamp * 1000) % 1000:03d}",
                "size": len(text),
            }
    except ValueError:
        pass
    return {"v": text, "size": len(text)}


def _add(direction, peer, title, fields=None, note=None, ok=True, size=None):
    fields = fields or {}
    with _lock:
        _entries.append(
            {
                "id": next(_ids),
                "at": time.time(),
                "dir": direction,
                "peer": peer,
                "title": title,
                "ok": ok,
                "note": note,
                "size": size if size is not None else len(json.dumps(fields)),
                "fields": [dict(name=k, **_short(v)) for k, v in fields.items()],
            }
        )


def _json(resp):
    try:
        return resp.json()
    except ValueError:
        return {}


def _record(method, url, kwargs, resp):
    path = urlparse(url).path
    body = kwargs.get("json") or {}
    ok = resp.status_code < 400
    data = _json(resp) if resp.status_code != 204 else {}
    error = data.get("error") if isinstance(data, dict) else None

    if path == "/api/register" and method == "POST":
        _add("out", "Server", "Registration request", body, note="sent over the registration channel")
        if ok:
            _add(
                "in",
                "Server",
                "Encrypted login credentials",
                data,
                note="only this device's private key opens K",
            )
        else:
            _add("in", "Server", "Registration rejected", note=error, ok=False)

    elif path == "/api/login" and method == "POST":
        _add("out", "Server", "Login request", body, note="contains no username and no password")
        if ok:
            _add("in", "Server", "Server's authentication response", data, note="checked here via MS4")
        else:
            _add("in", "Server", "Login rejected", note=error, ok=False)

    elif path == "/api/interact/notify" and method == "POST":
        _add("out", "Server", "Authentication notice", body, note=f"asks to authenticate {body.get('avt_j')}")
        if ok:
            _add(
                "in",
                "Server",
                "Encrypted commitment (D4)",
                data,
                note="encrypted under this device's session key",
            )
        else:
            _add("in", "Server", "Notice rejected", note=error, ok=False)

    elif path == "/api/channel/send" and method == "POST" and ok:
        _add(
            "out",
            body.get("to", "?"),
            CHANNEL_TITLES.get(body.get("type"), body.get("type", "?")),
            body.get("body") or {},
            note="via the public channel",
        )

    elif path == "/api/channel/recv" and method == "GET" and resp.status_code == 200:
        sender = "Server" if data.get("from") == "SS" else data.get("from", "?")
        fields = {k: v for k, v in (data.get("body") or {}).items() if k != "peer"}
        _add(
            "in",
            sender,
            CHANNEL_TITLES.get(data.get("type"), data.get("type", "?")),
            fields,
            note="via the public channel"
            if sender != "Server"
            else "encrypted under this device's session key",
        )

    elif path.startswith("/api/blockchain/") and method == "GET":
        hid = path.rsplit("/", 1)[-1]
        _add("out", "Blockchain", "Public-key lookup", {"HID": hid})
        if ok:
            _add("in", "Blockchain", "Public key", {"PK": data.get("PK", "")})


def install():
    """Wraps requests.Session.request (idempotent)."""
    if getattr(requests.Session.request, "_wire_tap", False):
        return
    real = requests.Session.request

    def tapped(self, method, url, *args, **kwargs):
        resp = real(self, method, url, *args, **kwargs)
        try:
            _record(method.upper(), url, kwargs, resp)
        except Exception:  # noqa: BLE001 -- the display must never break the protocol
            pass
        return resp

    tapped._wire_tap = True
    requests.Session.request = tapped


def entries(after=0):
    with _lock:
        return [e for e in _entries if e["id"] > after]
