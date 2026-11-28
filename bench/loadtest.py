"""End-to-end experiments over HTTP (reviewers R1.2 and R4.4).

The server runs as its own process under waitress, on the indexed SQLite store
(METAVERSE_AUTH_STORE=sqlite, src/core/record_store.py), and clients talk to it over
loopback HTTP, optionally through a fault-injecting proxy. Each experiment is a separate
sub-command so that each finishes in under three minutes; results accumulate in
bench/results/loadtest_<label>.json.

  scale      login latency against the number of registered users N, both login paths,
             genuine and forged (R1.2: does O(1) survive end to end?)
  load       throughput and latency percentiles against the number of concurrent
             clients, both paths, at N = 10,000
  delay      one-way delay injected by the proxy (0-500 ms), and client clock offset
             against the freshness window (0-60 s)
  loss       MSG1 or MSG2 dropped with probability q; the client retries with the same
             pseudonym (the two-slot window) -- success, attempts, desynchronisation
  devices    one account used from m devices, each holding its own copy of the
             pseudonym chain -- the limit of a two-slot window

The fuzzy extractor runs on the device and is constant per login (Tf, bench/rigor.py);
it is left out here so that what varies is the server and the network.
"""

import argparse
import json
import multiprocessing as mp
import os
import random
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src", "core"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import requests  # noqa: E402

RESULTS = os.path.join(ROOT, "bench", "results")
NONCE_LEN = 20
SID_J = None  # filled from /api/params


# ---------------------------------------------------------
# Server process
# ---------------------------------------------------------
def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Server:
    def __init__(self, n_users, n_known=64, threads=8):
        self.dir = tempfile.mkdtemp(prefix="mvauth_")
        self.port = free_port()
        env = dict(os.environ, METAVERSE_AUTH_DATA_DIR=self.dir, METAVERSE_AUTH_STORE="sqlite")
        os.environ.update(METAVERSE_AUTH_DATA_DIR=self.dir, METAVERSE_AUTH_STORE="sqlite")
        self.known = populate(self.dir, n_users, n_known)
        code = (
            "import sys, os; sys.path.insert(0, %r); import server, waitress;"
            "waitress.serve(server.app, host='127.0.0.1', port=%d, threads=%d, ident='bench')"
            % (os.path.join(ROOT, "src", "core"), self.port, threads)
        )
        self.proc = subprocess.Popen(
            [sys.executable, "-c", code], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        url = f"http://127.0.0.1:{self.port}"
        for _ in range(200):
            try:
                global SID_J
                SID_J = requests.get(url + "/api/params", timeout=1).json()["SID_j"]
                break
            except requests.RequestException:
                time.sleep(0.05)
        self.url = url

    def stop(self):
        self.proc.terminate()
        self.proc.wait(5)
        shutil.rmtree(self.dir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.stop()


def populate(data_dir, n_users, n_known):
    """N synthetic records, with n_known accounts whose credentials the clients hold,
    spread uniformly through the table so the published scan finds them at random depth."""
    import record_store
    from crypto_utils import h

    def initial(rid, d1, slot=0):
        return h(rid, d1, b"\x00" if slot == 0 else bytes([slot]))

    store = record_store.SqliteRecords(os.path.join(data_dir, "server_db.sqlite"))
    known_at = set(random.sample(range(max(n_users, n_known)), n_known))
    rows, known = [], []
    for i in range(max(n_users, n_known)):
        rid, d1 = secrets.token_bytes(32), secrets.token_bytes(32)
        avt = f"avt{i}"
        rows.append(
            (
                secrets.token_hex(32),
                {
                    "avt_i": avt,
                    "RID_i": rid.hex(),
                    "D1": d1.hex(),
                    "FI_i": secrets.token_hex(32),
                    "x3": secrets.token_hex(20),
                    "P_cur": initial(rid, d1).hex(),
                    "slots": {str(d): [initial(rid, d1, d).hex(), None] for d in range(1, 8)},
                },
            )
        )
        if i in known_at:
            known.append({"avt_i": avt, "RID_i": rid.hex(), "D1": d1.hex(), "P": initial(rid, d1).hex(),
                          "slot_P": [initial(rid, d1, d).hex() for d in range(8)]})
    store.bulk_insert(rows)
    return known


# ---------------------------------------------------------
# Client
# ---------------------------------------------------------
def build_msg1(acct, hardened, t_offset=0.0):
    from crypto_utils import ECCurveSim, h, mask

    rid, d1 = bytes.fromhex(acct["RID_i"]), bytes.fromhex(acct["D1"])
    avt = acct["avt_i"]
    if hardened:
        r_u = ECCurveSim.generate_private_key()
        carried = ECCurveSim.point_to_bytes(ECCurveSim.derive_public_key(r_u))
    else:
        r_u, carried = None, secrets.token_bytes(NONCE_LEN)
    T1 = str(time.time() + t_offset)
    ab = avt.encode()
    body = {
        "MS1": mask(len(ab).to_bytes(2, "big") + ab + carried, rid, d1, T1).hex(),
        "MS2": h(rid, d1, avt, carried, T1).hex(),
        "T1": T1,
    }
    if hardened:
        body["P"] = acct["P"]
    return body, (r_u, carried)


def finish(acct, hardened, eph, resp):
    """Processes MSG2: verifies MS4, derives SK, ratchets the pseudonym. True on success."""
    import hmac

    from crypto_utils import ECCurveSim, h, mask

    d1 = bytes.fromhex(acct["D1"])
    avt = acct["avt_i"]
    r_u, carried = eph
    body = mask(bytes.fromhex(resp["MS3"]), avt, d1, resp["T2"])
    D2, second = body[:32], body[32:]
    if hardened:
        Z = ECCurveSim.derive_shared_secret(r_u, ECCurveSim.point_from_bytes(second))
        SK = h(avt, carried, D2, second, SID_J, d1, Z)
    else:
        second = second[:NONCE_LEN]
        SK = h(avt, carried, D2, second, SID_J, d1)
    if not hmac.compare_digest(h(D2, second, d1, SK, resp["T2"]), bytes.fromhex(resp["MS4"])):
        return False
    if hardened:
        acct["P"] = h(bytes.fromhex(acct["P"]), SK).hex()
    return True


def login(sess, url, acct, hardened, timeout=10.0, t_offset=0.0):
    """One login attempt. Returns ('ok'|'rejected'|'lost', seconds)."""
    body, eph = build_msg1(acct, hardened, t_offset)
    t0 = time.perf_counter()
    try:
        r = sess.post(url + "/api/login", json=body, timeout=timeout)
    except requests.RequestException:
        return "lost", time.perf_counter() - t0
    dt = time.perf_counter() - t0
    if r.status_code != 200:
        return "rejected", dt
    return ("ok" if finish(acct, hardened, eph, r.json()) else "rejected"), dt


def forged(sess, url, hardened):
    body = {"MS1": secrets.token_hex(54), "MS2": secrets.token_hex(32), "T1": str(time.time())}
    if hardened:
        body["P"] = secrets.token_hex(32)
    t0 = time.perf_counter()
    r = sess.post(url + "/api/login", json=body, timeout=60)
    return r.status_code, time.perf_counter() - t0


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def summary(lat):
    return {
        "n": len(lat),
        "mean_ms": 1000 * sum(lat) / len(lat) if lat else None,
        "p50_ms": 1000 * pct(lat, 0.5) if lat else None,
        "p95_ms": 1000 * pct(lat, 0.95) if lat else None,
        "p99_ms": 1000 * pct(lat, 0.99) if lat else None,
    }


# ---------------------------------------------------------
# Fault-injecting proxy (one HTTP request per connection)
# ---------------------------------------------------------
class Proxy:
    """Delays each direction by `delay` s (+ uniform jitter) and drops the request (MSG1)
    with probability q_req or the response (MSG2) with probability q_resp. A dropped message
    is never delivered, so the client sees a timeout -- TCP retransmission hides single
    packet losses, and what a protocol sees of persistent loss is a missing message."""

    def __init__(self, target_port, delay=0.0, jitter=0.0, q_req=0.0, q_resp=0.0, seed=1):
        self.tp, self.delay, self.jitter, self.q_req, self.q_resp = target_port, delay, jitter, q_req, q_resp
        self.rng = random.Random(seed)
        self.lock = threading.Lock()
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(256)
        self.port = self.sock.getsockname()[1]
        self.stats = {"req_dropped": 0, "resp_dropped": 0, "forwarded": 0}
        threading.Thread(target=self._accept, daemon=True).start()

    def _rand(self):
        with self.lock:
            return self.rng.random(), self.rng.random(), self.rng.random()

    @staticmethod
    def _read_http(conn):
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = conn.recv(65536)
            if not chunk:
                return data
            data += chunk
        head, rest = data.split(b"\r\n\r\n", 1)
        length = 0
        for line in head.split(b"\r\n"):
            if line.lower().startswith(b"content-length:"):
                length = int(line.split(b":")[1])
        while len(rest) < length:
            chunk = conn.recv(65536)
            if not chunk:
                break
            rest += chunk
        return head + b"\r\n\r\n" + rest

    def _accept(self):
        while True:
            c, _ = self.sock.accept()
            threading.Thread(target=self._handle, args=(c,), daemon=True).start()

    def _handle(self, c):
        try:
            u1, u2, uj = self._rand()
            req = self._read_http(c)
            if u1 < self.q_req:
                with self.lock:
                    self.stats["req_dropped"] += 1
                time.sleep(30)
                return
            time.sleep(self.delay + uj * self.jitter)
            s = socket.create_connection(("127.0.0.1", self.tp))
            s.sendall(req)
            resp = self._read_http(s)
            s.close()
            if u2 < self.q_resp:
                with self.lock:
                    self.stats["resp_dropped"] += 1
                time.sleep(30)
                return
            time.sleep(self.delay + uj * self.jitter)
            c.sendall(resp)
            with self.lock:
                self.stats["forwarded"] += 1
        except OSError:
            pass
        finally:
            c.close()


def closing_session():
    s = requests.Session()
    s.headers["Connection"] = "close"
    return s


# ---------------------------------------------------------
# Experiments
# ---------------------------------------------------------
def exp_scale(args):
    out = []
    for N in args.N:
        reps = max(10, min(200, int(2_000_000 / max(N, 1) * 0.2)))
        with Server(N) as srv:
            s = requests.Session()
            for hardened in (False, True):
                accts = [dict(a) for a in srv.known]
                lat_g = []
                for i in range(reps):
                    res, dt = login(s, srv.url, accts[i % len(accts)], hardened)
                    assert res == "ok", res
                    lat_g.append(dt)
                lat_f = []
                for _ in range(reps):
                    code, dt = forged(s, srv.url, hardened)
                    assert code == 401
                    lat_f.append(dt)
                row = {"N": N, "path": "hardened" if hardened else "published",
                       "genuine": summary(lat_g), "forged": summary(lat_f)}
                print(json.dumps(row), flush=True)
                out.append(row)
    return out


def _load_worker(url, accts, hardened, seconds, q):
    import random as _r

    s = requests.Session()
    lat, ok, bad = [], 0, 0
    end = time.time() + seconds
    while time.time() < end:
        a = _r.choice(accts)
        res, dt = login(s, url, a, hardened)
        if res == "ok":
            ok += 1
            lat.append(dt)
        else:
            bad += 1
    q.put((lat, ok, bad, accts))


def exp_load(args):
    out = []
    with Server(args.N[0], n_known=256, threads=args.threads) as srv:
        for hardened in args.paths:
            for c in args.clients:
                # each worker gets its own accounts: one device per account
                per = max(1, len(srv.known) // c)
                q = mp.Queue()
                procs = [
                    mp.Process(target=_load_worker,
                               args=(srv.url, [dict(a) for a in srv.known[i * per:(i + 1) * per]] or [dict(srv.known[i % len(srv.known)])],
                                     hardened, args.seconds, q))
                    for i in range(c)
                ]
                t0 = time.time()
                for p in procs:
                    p.start()
                res = [q.get() for _ in procs]
                for p in procs:
                    p.join()
                # carry each account's ratcheted pseudonym into the next run
                latest = {a["avt_i"]: a for r in res for a in r[3]}
                for a in srv.known:
                    if a["avt_i"] in latest:
                        a["P"] = latest[a["avt_i"]]["P"]
                wall = time.time() - t0
                lat = [x for r in res for x in r[0]]
                ok, bad = sum(r[1] for r in res), sum(r[2] for r in res)
                row = {"N": args.N[0], "path": "hardened" if hardened else "published", "clients": c,
                       "ok": ok, "failed": bad, "throughput_per_s": ok / args.seconds, **summary(lat)}
                print(json.dumps(row), flush=True)
                out.append(row)
    return out


def exp_delay(args):
    out = []
    with Server(args.N[0]) as srv:
        for hardened in (False, True):
            for d in args.delays:
                px = Proxy(srv.port, delay=d / 1000, jitter=d / 1000 * 0.2)
                url = f"http://127.0.0.1:{px.port}"
                s = closing_session()
                accts = [dict(a) for a in srv.known]
                lat, ok = [], 0
                n = 30
                for i in range(n):
                    res, dt = login(s, url, accts[i % len(accts)], hardened)
                    ok += res == "ok"
                    lat.append(dt)
                row = {"kind": "delay", "path": "hardened" if hardened else "published", "one_way_ms": d,
                       "accepted": ok / n, **summary(lat)}
                print(json.dumps(row), flush=True)
                out.append(row)
            for off in args.offsets:
                s = requests.Session()
                accts = [dict(a) for a in srv.known]
                n, ok = 20, 0
                for i in range(n):
                    res, _ = login(s, srv.url, accts[i % len(accts)], hardened, t_offset=-off)
                    ok += res == "ok"
                row = {"kind": "offset", "path": "hardened" if hardened else "published",
                       "delay_plus_skew_s": off, "accepted": ok / n}
                print(json.dumps(row), flush=True)
                out.append(row)
    return out


def exp_loss(args):
    """Each account logs in `rounds` times through the proxy; a lost message is retried up to
    `retries` times with a fresh MSG1 under the SAME pseudonym (the client cannot ratchet
    without MSG2). Desynchronisation = the client's pseudonym is no longer one of the two
    the server holds, so it can never log in again by pseudonym."""
    out = []
    import record_store

    for direction in ("request", "response"):
        for q in args.losses:
            with Server(args.N[0], n_known=16) as srv:
                px = Proxy(srv.port, q_req=q if direction == "request" else 0.0,
                           q_resp=q if direction == "response" else 0.0, seed=int(q * 1000) + 7)
                url = f"http://127.0.0.1:{px.port}"
                s = closing_session()
                accts = [dict(a) for a in srv.known]
                logins_ok = logins_failed = attempts = 0
                lat = []
                for rnd in range(args.rounds):
                    for a in accts:
                        t0 = time.perf_counter()
                        for k in range(args.retries + 1):
                            attempts += 1
                            res, _ = login(s, url, a, True, timeout=args.timeout)
                            if res == "ok":
                                logins_ok += 1
                                lat.append(time.perf_counter() - t0)
                                break
                            if res == "rejected":
                                break
                        else:
                            logins_failed += 1
                            continue
                        if res == "rejected":
                            logins_failed += 1
                store = record_store.SqliteRecords(os.path.join(srv.dir, "server_db.sqlite"))
                desync = sum(1 for a in accts if store.by_pseudonym(a["P"]) is None)
                row = {"direction": direction, "loss": q, "logins": len(accts) * args.rounds,
                       "succeeded": logins_ok, "failed": logins_failed, "attempts": attempts,
                       "desynchronised_accounts": desync, "accounts": len(accts),
                       "proxy": px.stats, **summary(lat)}
                print(json.dumps(row), flush=True)
                out.append(row)
    return out


def exp_devices(args):
    """One account, m devices, each with its own copy of the pseudonym; logins in random
    order. A device whose pseudonym has fallen out of the two-slot window fails for good."""
    out = []
    import record_store

    for m in args.devices:
        with Server(1000, n_known=1) as srv:
            base = srv.known[0]
            # per_device: device d starts its own chain at slot d; shared: every device
            # copies the one chain (the first version's behaviour)
            devs = [dict(base, P=base["slot_P"][d] if args.per_device else base["P"]) for d in range(m)]
            s = requests.Session()
            rng = random.Random(m)
            ok = fail = 0
            dead = set()
            for _ in range(args.rounds):
                d = rng.randrange(m)
                res, _ = login(s, srv.url, devs[d], True)
                if res == "ok":
                    ok += 1
                else:
                    fail += 1
                    dead.add(d)
            store = record_store.SqliteRecords(os.path.join(srv.dir, "server_db.sqlite"))
            alive = sum(1 for dv in devs if store.by_pseudonym(dv["P"]) is not None)
            row = {"chains": "per-device" if args.per_device else "shared", "devices": m, "logins": args.rounds, "succeeded": ok, "failed": fail,
                   "devices_locked_out": m - alive}
            print(json.dumps(row), flush=True)
            out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["scale", "load", "delay", "loss", "devices"])
    ap.add_argument("--label", default="laptop")
    ap.add_argument("--N", type=int, nargs="+", default=[10000])
    ap.add_argument("--clients", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--paths", type=lambda s: s == "hardened", nargs="+", default=[False, True])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=8)
    ap.add_argument("--delays", type=float, nargs="+", default=[0, 50, 100, 250, 500])
    ap.add_argument("--offsets", type=float, nargs="+", default=[0, 10, 25, 29, 31, 60])
    ap.add_argument("--losses", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2])
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=1.0)
    ap.add_argument("--devices", type=int, nargs="+", default=[1, 2, 3, 4, 8])
    ap.add_argument("--per-device", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    fn = {"scale": exp_scale, "load": exp_load, "delay": exp_delay, "loss": exp_loss, "devices": exp_devices}
    rows = fn[args.experiment](args)
    path = os.path.join(RESULTS, f"loadtest_{args.label}.json")
    data = json.load(open(path)) if os.path.exists(path) else {}
    key = args.experiment + (f"_{args.tag}" if args.tag else "")
    data.setdefault(key, [])
    data[key].extend(rows)
    from rigor import environment

    data["environment"] = environment()
    json.dump(data, open(path, "w"), indent=1)
    print("saved", path, key)


if __name__ == "__main__":
    main()
