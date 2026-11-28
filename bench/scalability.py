"""
Server-side scalability of the anonymous login lookup (paper Section IV-C, MS1/MS2).

Table V of the paper charges the server 6Th for login and authentication, a constant
0.0222 ms. That accounting holds for one candidate record. The scheme sends no
identifier on the public channel -- MSG1 is {MS1, MS2, T1} and nothing else -- so the
server cannot index its database: it must unmask MS1 and recompute MS2 against every
registered (RID_i, D1) until one matches. The cost of a login is therefore a function
of the number of registered users N, not a constant.

This script measures that function, separating four cases:

  hit-first    the matching record is scanned first      (best case, 1 record)
  hit-median   the matching record is in the middle       (average genuine login)
  hit-last     the matching record is scanned last        (worst genuine login)
  miss         no record matches (forged or replayed MS2) (always the full N)

The miss case is the interesting one: it needs no credential of any kind, and it
always costs the full scan. An unauthenticated adversary therefore buys N records'
worth of server hashing with one cheap message -- a DoS amplifier that grows with
the size of the user base.

Alongside the scheme as published, the same experiment is run against a
pseudonym-indexed variant of MSG1 that removes the scan:

  registration  the server additionally issues P_i^(0) = h(RID_i || D1 || 0) and keeps
                an index P -> record;
  login         MSG1' = {P_i^(k), MS1, MS2, T1}. The server resolves P_i^(k) in one
                hash-table lookup and then performs exactly the paper's 6Th on that
                single record;
  ratchet       after a successful mutual authentication both sides advance
                P_i^(k+1) = h(P_i^(k) || SK). The server retains the current and the
                next pseudonym so a lost MS3/MS4 does not desynchronise them.

P_i^(k) is a fresh 160-bit pseudorandom value in every session, so it is no more
linkable on the wire than MS1 and MS2 are; the server learns the user's identity,
which it recovers in the published scheme anyway. The variant costs 160 bits more
on the user's side of MSG1 (Table VI: 608 -> 768 bits) and makes both the genuine
and the forged login constant-time in N.

Also reports the number of h(.) invocations per scan, so the measured time can be
read against the paper's own Th and the result restated independently of this
machine.

Usage: python bench/scalability.py [--label laptop] [--repeats 5]
"""

import argparse
import functools
import os
import random
import secrets
import sys
import tempfile
import time

# Point the server module at a scratch data directory before importing it: it creates
# DATA_DIR and a blockchain file at import time, and we must not touch the demo's state.
os.environ.setdefault("METAVERSE_AUTH_DATA_DIR", os.path.join(tempfile.gettempdir(), "mvauth_bench"))

# common puts src/core/ on sys.path, but the sorted import block below would otherwise
# reach the src modules first. Do it here explicitly, as bench/primitives.py does.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "core"))

import crypto_utils
import server as server_mod
from common import PAPER_COMPUTATION, PAPER_PRIMITIVES, machine_info, save_json
from config import NONCE_LEN, SID_J
from crypto_utils import h, mask

N_VALUES = [1, 10, 50, 100, 250, 500, 1000, 2000, 5000, 10000]


# ---------------------------------------------------------
# Synthetic registration database
# ---------------------------------------------------------
def make_db(n):
    """n records shaped exactly as server.register() stores them."""
    db = {}
    sk = secrets.token_bytes(32)
    for i in range(n):
        avt_i = f"Avatar_{i:07d}"
        HID_i = h(f"user{i}").hex()
        RID_i = h(avt_i, SID_J, sk)
        D1 = h(RID_i, secrets.token_bytes(NONCE_LEN))
        db[HID_i] = {
            "avt_i": avt_i,
            "RID_i": RID_i.hex(),
            "D1": D1.hex(),
            "FI_i": h(avt_i, b"img").hex(),
            "x3": secrets.token_bytes(NONCE_LEN).hex(),
        }
    return db


def genuine_msg1(rec, T1):
    """{MS1, MS2} exactly as mobile_client_sim builds them for this record."""
    avt_i = rec["avt_i"]
    RID_i = bytes.fromhex(rec["RID_i"])
    D1 = bytes.fromhex(rec["D1"])
    x4 = secrets.token_bytes(NONCE_LEN)
    payload = len(avt_i).to_bytes(2, "big") + avt_i.encode("utf-8") + x4
    MS1 = mask(payload, RID_i, D1, T1)
    MS2 = h(RID_i, D1, avt_i, x4, T1)
    return MS1, MS2


def forged_msg1(avt_len, T1):
    """A syntactically valid MSG1 with no credential behind it: MS2 can never match."""
    size = 2 + avt_len + NONCE_LEN
    return secrets.token_bytes(size), secrets.token_bytes(32)


def reordered(db, position):
    """The same records with the target moved to `position` ("first"/"median"/"last")."""
    keys = list(db)
    target = {"first": keys[0], "median": keys[len(keys) // 2], "last": keys[-1]}[position]
    rest = [k for k in keys if k != target]
    order = {
        "first": [target] + rest,
        "median": rest[: len(rest) // 2] + [target] + rest[len(rest) // 2 :],
        "last": rest + [target],
    }[position]
    return {k: db[k] for k in order}, db[target]


# ---------------------------------------------------------
# Pseudonym-indexed variant of MSG1
# ---------------------------------------------------------
def build_index(db):
    """P_i^(0) -> HID_i, as the server would keep it after registration."""
    index = {}
    for HID_i, rec in db.items():
        P0 = h(bytes.fromhex(rec["RID_i"]), bytes.fromhex(rec["D1"]), b"\x00")
        index[P0] = HID_i
    return index


def indexed_msg1(rec, T1):
    """{P, MS1, MS2} for the indexed variant: MS1 and MS2 are unchanged."""
    P = h(bytes.fromhex(rec["RID_i"]), bytes.fromhex(rec["D1"]), b"\x00")
    MS1, MS2 = genuine_msg1(rec, T1)
    return P, MS1, MS2


def find_login_record_indexed(db, index, P, MS1_bytes, MS2_bytes, T1):
    """One hash-table lookup, then the paper's own per-record check on that record."""
    HID_i = index.get(P)
    if HID_i is None:
        return None
    return server_mod.find_login_record({HID_i: db[HID_i]}, MS1_bytes, MS2_bytes, T1)


# ---------------------------------------------------------
# Hash accounting
# ---------------------------------------------------------
def count_hashes(fn):
    """Runs fn() with h(.) instrumented; returns (result, number of h invocations)."""
    calls = [0]
    real = crypto_utils.h

    def counting(*args):
        calls[0] += 1
        return real(*args)

    crypto_utils.h = counting
    server_mod.h = counting
    try:
        result = fn()
    finally:
        crypto_utils.h = real
        server_mod.h = real
    return result, calls[0]


def best_of(fn, repeats):
    """Minimum wall time in ms over `repeats` runs (least noise, as the paper's averaging
    cannot be reproduced for a scan whose cost depends on where the match sits)."""
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return min(times), sum(times) / len(times)


def linear_fit(xs, ys):
    """Least-squares slope, intercept and R^2 of ys against xs."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    slope = sxy / sxx
    intercept = my - slope * mx
    sst = sum((y - my) ** 2 for y in ys)
    sse = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys, strict=True))
    return slope, intercept, (1 - sse / sst if sst else 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="laptop")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--max-n", type=int, default=max(N_VALUES))
    args = ap.parse_args()

    random.seed(20261008)
    find = server_mod.find_login_record
    rows = []

    for n in [n for n in N_VALUES if n <= args.max_n]:
        base = make_db(n)
        index = build_index(base)
        row = {"N": n}

        # --- the scheme as published: linear scan over every registered record
        for position in ("first", "median", "last"):
            db, rec = reordered(base, position)
            T1 = str(time.time())
            MS1, MS2 = genuine_msg1(rec, T1)
            probe = functools.partial(find, db, MS1, MS2, T1)
            assert probe() is not None, "genuine login must be accepted"
            best, mean = best_of(probe, args.repeats)
            _, hashes = count_hashes(probe)
            row[f"hit_{position}_ms"] = round(best, 6)
            row[f"hit_{position}_mean_ms"] = round(mean, 6)
            row[f"hit_{position}_hashes"] = hashes

        T1 = str(time.time())
        MS1, MS2 = forged_msg1(len("Avatar_0000000"), T1)
        probe = functools.partial(find, base, MS1, MS2, T1)
        assert probe() is None, "forged login must be rejected"
        best, mean = best_of(probe, args.repeats)
        _, hashes = count_hashes(probe)
        row["miss_ms"] = round(best, 6)
        row["miss_mean_ms"] = round(mean, 6)
        row["miss_hashes"] = hashes
        row["hashes_per_record"] = round(hashes / n, 3)

        # --- the pseudonym-indexed variant: one lookup, then the paper's 6Th
        rec = base[list(base)[len(base) // 2]]
        T1 = str(time.time())
        P, MS1i, MS2i = indexed_msg1(rec, T1)
        probe = functools.partial(find_login_record_indexed, base, index, P, MS1i, MS2i, T1)
        assert probe() is not None, "genuine indexed login must be accepted"
        best, _ = best_of(probe, args.repeats)
        row["indexed_hit_ms"] = round(best, 6)
        T1 = str(time.time())
        MS1f, MS2f = forged_msg1(len("Avatar_0000000"), T1)
        Pf = secrets.token_bytes(32)
        probe = functools.partial(find_login_record_indexed, base, index, Pf, MS1f, MS2f, T1)
        assert probe() is None, "forged indexed login must be rejected"
        best, _ = best_of(probe, args.repeats)
        row["indexed_miss_ms"] = round(best, 6)

        rows.append(row)
        print(
            f"  N={n:>6}  scan: first {row['hit_first_ms']:>8.4f}  median "
            f"{row['hit_median_ms']:>8.4f}  last {row['hit_last_ms']:>8.4f}  "
            f"forged {row['miss_ms']:>8.4f}   |  indexed: hit {row['indexed_hit_ms']:>7.4f}  "
            f"forged {row['indexed_miss_ms']:>7.4f}  ms"
        )

    paper_server = PAPER_COMPUTATION["Proposed (paper)"][1]
    paper_th = PAPER_PRIMITIVES["Th"]["server"]
    largest = rows[-1]
    ns = [r["N"] for r in rows]
    slope, intercept, r2 = linear_fit(ns, [r["miss_ms"] for r in rows])
    idx_slope, _, _ = linear_fit(ns, [r["indexed_hit_ms"] for r in rows])

    print()
    print(f"Paper, Table V: the server pays 6Th = {paper_server} ms, independent of N.")
    print(
        f"Measured, forged login:  t(N) = {slope * 1000:.4f} us/record * N "
        f"+ {intercept:.4f} ms   (R^2 = {r2:.5f})"
    )
    print(
        f"Measured, indexed variant: slope {idx_slope * 1e6:.4f} ns/record "
        f"(constant at {largest['indexed_hit_ms']:.4f} ms)"
    )
    print()
    print(f"At N = {largest['N']}:")
    print(
        f"  genuine login, average position   {largest['hit_median_ms']:>9.3f} ms   "
        f"{largest['hit_median_ms'] / paper_server:>7.0f}x the accounted cost"
    )
    print(
        f"  forged login (no credential)      {largest['miss_ms']:>9.3f} ms   "
        f"{largest['miss_ms'] / paper_server:>7.0f}x"
    )
    print(
        f"  pseudonym-indexed, either case    {largest['indexed_hit_ms']:>9.3f} ms   "
        f"{largest['indexed_hit_ms'] / paper_server:>7.1f}x"
    )
    print()
    hpr = largest["hashes_per_record"]
    print(
        f"The scan costs {hpr:.1f} h(.) per registered record (the 16-bit length field in "
        f"MS1 rejects\nalmost every record before the third hash). Restated in the paper's own "
        f"Table IV\nserver timing Th = {paper_th} ms, a forged login at N = {largest['N']} costs "
        f"{hpr * paper_th * largest['N']:.1f} ms of\nserver hashing, i.e. "
        f"{hpr * paper_th * largest['N'] / paper_server:.0f}x the cost Table V accounts for -- "
        f"a figure that depends only on\nthe paper's own measurements, not on this machine."
    )

    out = save_json(
        f"scalability_{args.label}.json",
        {
            "label": args.label,
            "machine": machine_info(),
            "repeats": args.repeats,
            "paper_server_ms": paper_server,
            "paper_server_th_ms": paper_th,
            "fit": {"slope_ms_per_record": slope, "intercept_ms": intercept, "r2": r2},
            "indexed_slope_ms_per_record": idx_slope,
            "rows": rows,
        },
    )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
