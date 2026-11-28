"""
An indexed SQLite store for SS_j's user records and sessions.

The default store (storage.py) keeps every record in one JSON file and rewrites the whole
file on each change. That is fine for the demo, but it makes every login cost O(N) in I/O
whatever the protocol does, so an end-to-end measurement of the server could not tell an
O(1) login from an O(N) one. This store is selected with METAVERSE_AUTH_STORE=sqlite and
is what the revision's end-to-end experiments run on (bench/loadtest.py):

  * a record is read or written by key in O(log N);
  * every pseudonym the server accepts -- current and next, for each device slot -- is a
    row of an indexed table, so resolving MSG1's pseudonym is one indexed lookup;
  * the published login still has to scan, because MSG1 carries nothing to index on;
    values() streams the rows for it, which is the scan the protocol forces.

It behaves as the dict the server code already uses (MutableMapping of HID_i -> record),
so server.py needs no other change: assignment writes through, save_db() is a no-op.
"""

import json
import os
import sqlite3
import threading
import time
from collections.abc import MutableMapping

_local = threading.local()


class SqliteRecords(MutableMapping):
    def __init__(self, path):
        self.path = path
        conn = self._conn()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                HID TEXT PRIMARY KEY, avt TEXT, P_cur TEXT, P_next TEXT, rec TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS users_avt ON users(avt);
            CREATE INDEX IF NOT EXISTS users_pcur ON users(P_cur);
            CREATE INDEX IF NOT EXISTS users_pnext ON users(P_next);
            CREATE TABLE IF NOT EXISTS pseudonyms (P TEXT PRIMARY KEY, HID TEXT NOT NULL, slot INTEGER);
            CREATE INDEX IF NOT EXISTS pseudonyms_hid ON pseudonyms(HID);
            CREATE TABLE IF NOT EXISTS sessions (avt TEXT PRIMARY KEY, SK TEXT, expires REAL);
            """
        )
        conn.commit()

    def _conn(self):
        conns = getattr(_local, "conns", None)
        if conns is None:
            conns = _local.conns = {}
        conn = conns.get(self.path)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conns[self.path] = conn
        return conn

    # --- MutableMapping -------------------------------------------------
    def __getitem__(self, HID):
        row = self._conn().execute("SELECT rec FROM users WHERE HID = ?", (HID,)).fetchone()
        if row is None:
            raise KeyError(HID)
        return json.loads(row[0])

    @staticmethod
    def _entries(rec):
        out = [(rec.get("P_cur"), 0), (rec.get("P_next"), 0)]
        for d, pair in (rec.get("slots") or {}).items():
            out += [(pair[0], int(d)), (pair[1], int(d))]
        return [(P, d) for P, d in out if P]

    def __setitem__(self, HID, rec):
        conn = self._conn()
        conn.execute("BEGIN")
        conn.execute("DELETE FROM pseudonyms WHERE HID = ?", (HID,))
        conn.executemany("INSERT OR REPLACE INTO pseudonyms (P, HID, slot) VALUES (?, ?, ?)",
                         [(P, HID, d) for P, d in self._entries(rec)])
        self._conn().execute(
            "INSERT INTO users (HID, avt, P_cur, P_next, rec) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(HID) DO UPDATE SET avt = excluded.avt, P_cur = excluded.P_cur, "
            "P_next = excluded.P_next, rec = excluded.rec",
            (HID, rec.get("avt_i"), rec.get("P_cur"), rec.get("P_next"), json.dumps(rec)),
        )
        conn.execute("COMMIT")

    def __delitem__(self, HID):
        self._conn().execute("DELETE FROM users WHERE HID = ?", (HID,))

    def __iter__(self):
        for (HID,) in self._conn().execute("SELECT HID FROM users"):
            yield HID

    def __len__(self):
        return self._conn().execute("SELECT COUNT(*) FROM users").fetchone()[0]

    def __contains__(self, HID):
        return self._conn().execute("SELECT 1 FROM users WHERE HID = ?", (HID,)).fetchone() is not None

    def values(self):
        for (rec,) in self._conn().execute("SELECT rec FROM users"):
            yield json.loads(rec)

    def items(self):
        for HID, rec in self._conn().execute("SELECT HID, rec FROM users"):
            yield HID, json.loads(rec)

    # --- indexed lookups ---------------------------------------------------
    def by_pseudonym(self, P_hex):
        """(HID, record, device slot) for an accepted pseudonym: one indexed lookup."""
        row = self._conn().execute(
            "SELECT u.HID, u.rec, p.slot FROM pseudonyms p JOIN users u ON u.HID = p.HID WHERE p.P = ?",
            (P_hex,),
        ).fetchone()
        return (row[0], json.loads(row[1]), row[2]) if row else None

    def by_avatar(self, avt):
        row = self._conn().execute("SELECT rec FROM users WHERE avt = ? LIMIT 1", (avt,)).fetchone()
        return json.loads(row[0]) if row else None

    def bulk_insert(self, rows):
        """rows: iterable of (HID, rec). For populating large test stores quickly."""
        conn = self._conn()
        conn.execute("BEGIN")
        rows = list(rows)
        conn.executemany(
            "INSERT OR REPLACE INTO users (HID, avt, P_cur, P_next, rec) VALUES (?, ?, ?, ?, ?)",
            ((HID, r.get("avt_i"), r.get("P_cur"), r.get("P_next"), json.dumps(r)) for HID, r in rows),
        )
        conn.executemany(
            "INSERT OR REPLACE INTO pseudonyms (P, HID, slot) VALUES (?, ?, ?)",
            ((P, HID, d) for HID, r in rows for P, d in self._entries(r)),
        )
        conn.execute("COMMIT")

    # --- sessions ------------------------------------------------------------
    def save_session(self, avt, SK_hex, expires):
        self._conn().execute(
            "INSERT INTO sessions (avt, SK, expires) VALUES (?, ?, ?) "
            "ON CONFLICT(avt) DO UPDATE SET SK = excluded.SK, expires = excluded.expires",
            (avt, SK_hex, expires),
        )

    def load_sessions(self):
        now = time.time()
        return {
            avt: {"SK": SK, "expires": exp}
            for avt, SK, exp in self._conn().execute("SELECT avt, SK, expires FROM sessions WHERE expires > ?", (now,))
        }


_store = None


def get_store(data_dir):
    global _store
    path = os.path.join(data_dir, "server_db.sqlite")
    if _store is None or _store.path != path:
        _store = SqliteRecords(path)
    return _store
