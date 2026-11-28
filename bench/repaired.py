"""
What the three repairs cost, in the paper's own units and on this machine.

Section V-6 claims perfect forward security; Table V charges the login phase 8Th + Tf on
the user side and 6Th on the server side, with no elliptic-curve point multiplication
anywhere. A session key agreed without a public-key operation cannot survive compromise
of the long-term values it is derived from, and bench/attacks.py reconstructs a past
session key from the record Section IV-B has SS_j store. Restoring the property means
putting back the operation the cost figures left out, so the honest comparison is between
the repaired scheme and the schemes it is measured against -- every one of which performs
three to seven point multiplications per side.

The three repairs, each expressed as a delta on Table V and Table VI:

  R1  forward secrecy      an ephemeral Diffie-Hellman value replaces the per-session
                           nonce rather than being added to it: x4 becomes the user's
                           ephemeral point R_u and x5 the server's R_s, and the session
                           key takes the shared secret Z = r_u R_s = r_s R_u as a further
                           input. +2Tm per side (one to form the point, one for Z);
                           +160 bits on each of MS1 and MS3, since a point is 320 bits in
                           the paper's size model where a nonce is 160.

  R2  indexable login      MSG1 carries a one-time pseudonym the server resolves in a
                           single lookup, ratcheted as P^(k+1) = h(P^(k) || SK). +1Th per
                           side, +160 bits user to server. Removes the linear scan
                           measured in bench/scalability.py.

  R3  full mask coverage   counter-mode expansion of the two masks to the length of their
                           payloads. +1Th per side, nothing on the wire.

A fourth repair, deriving the biometric key from the enrolled bits rather than the
codeword (bench/key_entropy.py), changes registration and Rep only: no login operation and
no login traffic, 16 bytes of helper data at rest.

Usage: python bench/repaired.py [--label laptop]
"""

import argparse
import json
import os
import secrets
import sys
import tempfile
import time

os.environ.setdefault("METAVERSE_AUTH_DATA_DIR", tempfile.mkdtemp(prefix="mvauth_repaired_"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "core"))

import server as server_mod  # noqa: E402  (needs DATA_DIR set above)
from avatar_sim import AvatarConfig  # noqa: E402
from common import (
    PAPER_COMMUNICATION_SPLIT,
    PAPER_COMPUTATION,
    PAPER_ENERGY,
    PAPER_ENERGY_DEVICES,
    PAPER_LOGIN_OPS,
    PAPER_MEMORY,
    PAPER_PRIMITIVES,
    load_json,
    machine_info,
    save_json,
    time_ms,
)
from config import NONCE_LEN, SID_J  # noqa: E402
from crypto_utils import ECCurveSim, asym_DEC, h, mask  # noqa: E402

# Operation and bit deltas per repair: (user ops, server ops, user bits, server bits).
# Ops are counts of the paper's Table IV primitives.
REPAIRS = {
    "R1 forward secrecy": ({"Tm": 2}, {"Tm": 2}, 160, 160),
    "R2 indexable login": ({"Th": 1}, {"Th": 1}, 160, 0),
    "R3 mask coverage": ({"Th": 1}, {"Th": 1}, 0, 0),
}


def cost(ops, primitives):
    """Milliseconds for a bag of Table IV primitives."""
    return sum(n * primitives[name] for name, n in ops.items())


def side_ops(side, upto):
    """The published login operations for one side, plus the repairs applied so far."""
    ops = dict(PAPER_LOGIN_OPS[side])
    for name in upto:
        delta = REPAIRS[name][0 if side == "user" else 1]
        for prim, n in delta.items():
            ops[prim] = ops.get(prim, 0) + n
    return ops


def ops_str(ops):
    order = ["Th", "Ta", "Tm", "Tf", "Tbh", "Tbp"]
    return " + ".join(f"{n}{p}" if n > 1 else p for p in order for n in [ops.get(p, 0)] if n)


def build(primitives, label):
    """Cumulative cost of the published scheme and of each repair, in `primitives`."""
    names = list(REPAIRS)
    rows = []
    for i in range(len(names) + 1):
        upto = names[:i]
        u_ops, s_ops = side_ops("user", upto), side_ops("server", upto)
        base = PAPER_COMMUNICATION_SPLIT["Proposed (paper)"]
        u_bits = base["user"] + sum(REPAIRS[n][2] for n in upto)
        s_bits = base["server"] + sum(REPAIRS[n][3] for n in upto)
        rows.append(
            {
                "stage": "as published" if i == 0 else f"+ {names[i - 1]}",
                "user_ops": ops_str(u_ops),
                "server_ops": ops_str(s_ops),
                "user_ms": cost(u_ops, primitives),
                "server_ms": cost(s_ops, primitives),
                "user_bits": u_bits,
                "server_bits": s_bits,
                "total_bits": u_bits + s_bits,
            }
        )
    for r in rows:
        r["total_ms"] = r["user_ms"] + r["server_ms"]
    return {"label": label, "rows": rows}


# ---------------------------------------------------------
# Measured, rather than derived from the operation counts
# ---------------------------------------------------------
def _enrol(app_client, avt_i, seed):
    sk = ECCurveSim.generate_private_key()
    pk = ECCurveSim.serialize_public_key(ECCurveSim.derive_public_key(sk))
    resp = app_client.post(
        "/api/register",
        json={
            "HID_i": h(avt_i, secrets.token_bytes(8)).hex(),
            "PK_i": pk,
            "avt_i": avt_i,
            "avatar": AvatarConfig.from_seed(seed).to_dict(),
        },
    )
    assert resp.status_code == 200, resp.get_json()
    issued = json.loads(asym_DEC(sk, bytes.fromhex(resp.get_json()["K"])))
    RID_i, D1 = bytes.fromhex(issued["RID_i"]), bytes.fromhex(issued["D1"])
    return {"avt_i": avt_i, "RID_i": RID_i, "D1": D1, "P": server_mod.initial_pseudonym(RID_i, D1).hex()}


def measure(iterations):
    """
    Times both login paths on this machine, in the same process and against the same
    server, so the difference between the columns is the repair and nothing else.

    The user side is MSG1 construction plus the work MSG2 needs; the server side is the
    handler. The scan the published server performs is excluded -- it depends on the size
    of the user base and is measured on its own in bench/scalability.py -- so this
    compares the per-record cost the paper's Table V accounts for.
    """
    import io as _io
    from contextlib import redirect_stdout

    client = server_mod.app.test_client()
    with redirect_stdout(_io.StringIO()):
        user = _enrol(client, f"Bench_{secrets.token_hex(4)}", 7)
    avt = user["avt_i"].encode("utf-8")
    prefix = len(avt).to_bytes(2, "big") + avt
    out = {}

    def published_user():
        x4 = secrets.token_bytes(NONCE_LEN)
        T1 = str(time.time())
        mask(prefix + x4, user["RID_i"], user["D1"], T1)
        h(user["RID_i"], user["D1"], user["avt_i"], x4, T1)

    def repaired_user():
        r_u = ECCurveSim.generate_private_key()
        R_u = ECCurveSim.point_to_bytes(ECCurveSim.derive_public_key(r_u))
        T1 = str(time.time())
        mask(prefix + R_u, user["RID_i"], user["D1"], T1)
        h(user["RID_i"], user["D1"], user["avt_i"], R_u, T1)
        # the client's half of the key agreement, as it would run on MSG2
        ECCurveSim.derive_shared_secret(r_u, ECCurveSim.point_from_bytes(R_u))

    def published_server():
        x5 = secrets.token_bytes(NONCE_LEN)
        T2 = str(time.time())
        D2 = h(user["avt_i"], SID_J, x5)
        mask(D2 + x5, user["avt_i"], user["D1"], T2)
        SK = h(user["avt_i"], b"x4", D2, x5, SID_J, user["D1"])
        h(D2, x5, user["D1"], SK, T2)

    def repaired_server():
        r_s = ECCurveSim.generate_private_key()
        R_s = ECCurveSim.point_to_bytes(ECCurveSim.derive_public_key(r_s))
        Z = ECCurveSim.derive_shared_secret(r_s, ECCurveSim.point_from_bytes(R_s))
        T2 = str(time.time())
        D2 = h(user["avt_i"], SID_J, R_s)
        mask(D2 + R_s, user["avt_i"], user["D1"], T2)
        SK = h(user["avt_i"], R_s, D2, R_s, SID_J, user["D1"], Z)
        h(D2, R_s, user["D1"], SK, T2)

    for name, (u, srv) in {
        "published": (published_user, published_server),
        "repaired": (repaired_user, repaired_server),
    }.items():
        out[name] = {
            "user_ms": time_ms(u, iterations),
            "server_ms": time_ms(srv, iterations),
        }
        out[name]["total_ms"] = out[name]["user_ms"] + out[name]["server_ms"]
    out["iterations"] = iterations
    return out


def energy_and_memory(final_user_ms, final_server_ms, final_bits):
    """
    The repair in the paper's other two cost dimensions, Tables VIII and IX.

    Energy is U(V) x I(A) x t(s) on the three devices of Table VII, applied to the user's
    side as the paper does. Memory is what each party stores: the repair adds the current
    and next pseudonym on the server (two digests) and a 16-byte salt in the device's
    helper data, and nothing on the blockchain.
    """
    base_e = PAPER_ENERGY["Proposed (paper)"]
    energy = {}
    for dev, p in PAPER_ENERGY_DEVICES.items():
        joules_per_ms = p["volts"] * (p["milliamps"] / 1000.0) / 1000.0
        energy[dev] = {
            "published_mJ": base_e[dev],
            "repaired_mJ": final_user_ms * joules_per_ms * 1000,
            "others_mJ": {k: v[dev] for k, v in PAPER_ENERGY.items() if not k.startswith("Proposed")},
        }
    base_m = PAPER_MEMORY["Proposed (paper)"]
    memory = {
        "published": base_m,
        "repaired": {
            "user": base_m["user"] + 128,  # the 16-byte salt in sigma_i
            "server": base_m["server"] + 2 * 256,  # P_cur and P_next
            "blockchain": base_m["blockchain"],
        },
    }
    memory["repaired"]["total"] = sum(memory["repaired"][k] for k in ("user", "server", "blockchain"))
    return {"energy": energy, "memory": memory}


def denial_of_service(scalability, paper_th, bits_per_msg):
    """
    The scan restated as an availability figure, which is what a networks reader wants.

    A forged MSG1 costs the server a full scan and needs no credential, so one attacker
    saturates however many cores its message rate keeps busy. Both sides in the paper's
    own units: the hashes the scan forces, priced at Table IV's server Th.
    """
    rows = []
    for r in scalability["rows"]:
        if r["N"] not in (1000, 10000):
            continue
        cost_ms = r["hashes_per_record"] * paper_th * r["N"]
        per_core = 1000.0 / cost_ms  # forged logins one core can absorb per second
        rows.append(
            {
                "N": r["N"],
                "cost_ms": cost_ms,
                "requests_per_core_per_second": per_core,
                "kbps_to_saturate_one_core": per_core * bits_per_msg / 1000.0,
                "cores_at_1_mbps": (1e6 / bits_per_msg) / per_core,
            }
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="laptop")
    ap.add_argument("--iterations", type=int, default=300)
    args = ap.parse_args()

    paper = {k: v["user"] for k, v in PAPER_PRIMITIVES.items()}
    paper_server = {k: v["server"] for k, v in PAPER_PRIMITIVES.items()}
    measured = load_json(f"primitives_{args.label}.json")["ms"]

    # In the paper's units the two sides use different device timings, so build twice and
    # take the user column from one and the server column from the other.
    in_paper_user = build(paper, "paper")
    in_paper_server = build(paper_server, "paper")
    in_paper = {
        "label": "paper Table IV",
        "rows": [
            {
                **u,
                "server_ops": s["server_ops"],
                "server_ms": s["server_ms"],
                "total_ms": u["user_ms"] + s["server_ms"],
            }
            for u, s in zip(in_paper_user["rows"], in_paper_server["rows"], strict=True)
        ],
    }
    on_machine = build(measured, args.label)

    for title, data in (
        ("the paper's Table IV timings", in_paper),
        (f"this machine ({args.label})", on_machine),
    ):
        print(f"\nCumulative cost of the repairs, in {title}")
        print(
            f"  {'stage':<22} {'user ops':<16} {'server ops':<12} {'user':>9} {'server':>9} "
            f"{'total':>9} {'bits':>6}"
        )
        for r in data["rows"]:
            print(
                f"  {r['stage']:<22} {r['user_ops']:<16} {r['server_ops']:<12} "
                f"{r['user_ms']:>8.3f}  {r['server_ms']:>8.3f}  {r['total_ms']:>8.3f}  "
                f"{r['total_bits']:>5}"
            )

    final = in_paper["rows"][-1]
    print("\nThe repaired scheme against the schemes the paper measures it against")
    print("  (paper Table IV / Table VI units)")
    print(f"  {'scheme':<26} {'user':>9} {'server':>9} {'total':>9} {'bits':>6}")
    table = [
        (name, u, s, PAPER_COMMUNICATION_SPLIT[name]["total"])
        for name, (u, s) in PAPER_COMPUTATION.items()
        if not name.startswith("Proposed")
    ]
    table.append(
        (
            "Proposed, as published",
            *PAPER_COMPUTATION["Proposed (paper)"],
            PAPER_COMMUNICATION_SPLIT["Proposed (paper)"]["total"],
        )
    )
    table.append(("Proposed, repaired", final["user_ms"], final["server_ms"], final["total_bits"]))
    for name, u, s, bits in sorted(table, key=lambda r: r[1] + r[2]):
        mark = " <-" if name.startswith("Proposed, repaired") else ""
        print(f"  {name:<26} {u:>8.3f}  {s:>8.3f}  {u + s:>8.3f}  {bits:>5}{mark}")

    cheapest_other = min(u + s for n, u, s, _ in table if not n.startswith("Proposed"))
    margin = (cheapest_other - final["total_ms"]) / cheapest_other * 100
    others = [b for n, _, _, b in table if not n.startswith("Proposed")]
    comm_rank = sorted([*others, final["total_bits"]]).index(final["total_bits"]) + 1
    print(
        f"\n  Repaired, the scheme is still {margin:.0f}% cheaper in computation than the "
        f"next cheapest of\n  the compared set, and {comm_rank}th of {len(others) + 1} in "
        f"communication, where as published it was 1st."
    )

    meas = measure(args.iterations)
    print(f"\nMeasured on this machine, both paths in one process ({args.iterations} iterations)")
    print(f"  {'path':<12} {'user':>9} {'server':>9} {'total':>9}")
    for name in ("published", "repaired"):
        m = meas[name]
        print(f"  {name:<12} {m['user_ms']:>8.4f}  {m['server_ms']:>8.4f}  {m['total_ms']:>8.4f}")
    delta = meas["repaired"]["total_ms"] - meas["published"]["total_ms"]
    projected = in_paper["rows"][-1]["total_ms"] - in_paper["rows"][0]["total_ms"]
    print(
        f"  the repair costs {delta:.4f} ms per login here, against {projected:.2f} ms "
        f"projected\n  from the paper's Table IV -- a factor of {projected / delta:.0f}."
    )
    print(
        f"\n  The whole gap is one primitive. Table IV puts a point multiplication at "
        f"{paper['Tm']} ms on the user\n  device and {paper_server['Tm']} ms on the server; "
        f"measured here with a standard library it is "
        f"{measured['Tm']:.4f} ms,\n  and even a textbook double-and-add in Python manages "
        f"{measured.get('Tm_textbook', float('nan')):.2f} ms. The efficiency argument for\n"
        f"  leaving public-key operations out of the session rests on that figure, and with "
        f"a current\n  library the property can be restored for "
        f"{delta * 1000:.0f} microseconds a login."
    )

    em = energy_and_memory(final["user_ms"], final["server_ms"], final["total_bits"])
    print("\nThe repair in the paper's other two cost dimensions")
    print(f"  {'device':<6} {'published':>12} {'repaired':>12}   cheapest other")
    for dev, e in em["energy"].items():
        cheapest = min(e["others_mJ"].values())
        print(f"  {dev:<6} {e['published_mJ']:>9.2f} mJ {e['repaired_mJ']:>9.2f} mJ   {cheapest:>7.2f} mJ")
    m = em["memory"]
    print(
        f"  memory: user {m['published']['user']} -> {m['repaired']['user']} b, "
        f"server {m['published']['server']} -> {m['repaired']['server']} b, "
        f"total {m['published']['total']} -> {m['repaired']['total']} b"
    )

    scal = load_json(f"scalability_{args.label}.json")
    dos = denial_of_service(scal, paper_server["Th"], PAPER_COMMUNICATION_SPLIT["Proposed (paper)"]["user"])
    print("\nThe scan as an availability figure, in the paper's own Table IV timing")
    print(f"  {'N':>6} {'scan cost':>11} {'forged logins':>15} {'to saturate':>13} {'cores at':>10}")
    print(f"  {'':>6} {'':>11} {'one core absorbs':>15} {'one core':>13} {'1 Mbps':>10}")
    for d in dos:
        print(
            f"  {d['N']:>6} {d['cost_ms']:>8.1f} ms {d['requests_per_core_per_second']:>12.1f}/s "
            f"{d['kbps_to_saturate_one_core']:>10.1f} kbps {d['cores_at_1_mbps']:>9.0f}"
        )
    print("  An unauthenticated sender, at a bit rate any home connection reaches.")

    out = save_json(
        "repaired.json",
        {
            "machine": machine_info(),
            "repairs": {
                k: {"user_ops": v[0], "server_ops": v[1], "user_bits": v[2], "server_bits": v[3]}
                for k, v in REPAIRS.items()
            },
            "in_paper_units": in_paper,
            "on_this_machine": on_machine,
            "measured": meas,
            "comparison": [
                {"scheme": n, "user_ms": u, "server_ms": s, "total_ms": u + s, "bits": b}
                for n, u, s, b in table
            ],
            "margin_percent_vs_next_cheapest": margin,
            "energy_and_memory": em,
            "denial_of_service": dos,
            "measured_repair_cost_ms": delta,
            "projected_repair_cost_ms": projected,
            "Tm_paper_user": paper["Tm"],
            "Tm_paper_server": paper_server["Tm"],
            "Tm_measured": measured["Tm"],
            "communication_rank": comm_rank,
        },
    )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
