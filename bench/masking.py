"""
Mask coverage of MS1 and MS3, and the cost of closing the gap.

The paper masks each of the two login messages with a single hash digest:

    MS1 = (avt_i || x4) XOR h(RID_i || D1 || T1)
    MS3 = (D2   || x5) XOR h(avt_i || D1  || T2)

Under the paper's own size model (Section VI-C: a digest is 256 bits, an identity or a
random value 160 bits) the payloads are 320 and 416 bits while h(.) yields 256. Table VI
costs MS1 at 320 bits and MS3 at 416, so the payloads are sent in full; 64 bits of MS1
and 160 bits of MS3 therefore travel with no mask over them.

What that discloses, with no key material at all:

  MS3  D2 is 256 bits, so the exposed tail is the whole of x5. The server's nonce is
       public, and with avt_i and SID_j public in the scene so is D2 = h(avt_i || SID_j || x5)
       -- the server's entire contribution to SK = h(avt_i || x4 || D2 || x5 || SID_j || D1).
  MS1  avt_i is 160 bits, so the exposed tail is the low 64 bits of x4. The session-specific
       randomness an adversary must still guess drops from 160 bits to 96.

SK itself stands: D1 is a 256-bit value that never appears unmasked. The loss is margin,
and it is margin against exactly the adversary the paper admits in Section V -- one who has
extracted the stored data of a user's device, and thus D1. Against that adversary the
published construction leaves 96 bits of session randomness where the construction intends
160, and it hands over every value in SK but x4 and D1.

The fix needs no extra message and no extra round: expand the mask in counter mode,
h(0 || .) || h(1 || .) || ..., to the length of the payload. This script shows the leak
directly on real message bytes, then measures what the fix costs against the paper's own
Table IV and Table V figures.

Usage: python bench/masking.py [--iterations 20000]
"""

import argparse
import functools
import os
import secrets
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "core"))

from common import PAPER_COMPUTATION, PAPER_PRIMITIVES, SIZE_MODEL, machine_info, save_json, time_ms
from crypto_utils import h, h_mask, xor_bytes

M = SIZE_MODEL

# (message, payload fields with their paper-model bit sizes, the field the tail falls in)
MESSAGES = {
    "MS1": [("avt_i", M["id"]), ("x4", M["random"])],
    "MS3": [("D2", M["hash"]), ("x5", M["random"])],
}


def truncated_mask(payload, *args):
    """The published construction: one digest, zero-extended to the payload length.

    Zero-extension is the only reading of a single h(.) over a longer payload that keeps
    Table VI's sizes; truncating the payload instead would drop fields the receiver needs.
    """
    digest = h(*args)
    pad = b"\x00" * (len(payload) - len(digest))
    return xor_bytes(payload, digest + pad)


def coverage():
    """Which bits of each payload a 256-bit digest actually covers."""
    out = {}
    for name, fields in MESSAGES.items():
        total = sum(bits for _, bits in fields)
        covered = min(total, M["hash"])
        exposed = total - covered
        # walk the fields to name the ones the uncovered tail falls in
        offset, leaked = 0, []
        for field, bits in fields:
            start, end = offset, offset + bits
            if end > covered:
                leaked.append({"field": field, "bits": min(bits, end - max(start, covered))})
            offset = end
        out[name] = {
            "payload_bits": total,
            "mask_bits": M["hash"],
            "covered_bits": covered,
            "exposed_bits": exposed,
            "exposed_fields": leaked,
            "blocks_needed": -(-total // M["hash"]),
        }
    return out


def demonstrate():
    """Recover the exposed tails from the message bytes alone, holding no key material."""
    results = {}

    avt_i = secrets.token_bytes(M["id"] // 8)
    x4 = secrets.token_bytes(M["random"] // 8)
    key = (secrets.token_bytes(32), secrets.token_bytes(32), "1760000000.0")
    MS1 = truncated_mask(avt_i + x4, *key)
    tail = (M["id"] + M["random"] - M["hash"]) // 8
    recovered_x4_tail = MS1[-tail:]
    results["MS1"] = {
        "recovered": "low 64 bits of x4",
        "correct": recovered_x4_tail == x4[-tail:],
        "x4_bits_remaining": M["random"] - tail * 8,
    }

    D2 = secrets.token_bytes(M["hash"] // 8)
    x5 = secrets.token_bytes(M["random"] // 8)
    MS3 = truncated_mask(D2 + x5, *key)
    recovered_x5 = MS3[M["hash"] // 8 :]
    results["MS3"] = {
        "recovered": "x5 in full",
        "correct": recovered_x5 == x5,
        "x5_bits_remaining": 0,
    }
    # with x5 and the public avt_i, SID_j, the server's D2 follows
    results["MS3"]["D2_recomputable"] = h("Avatar_0000001", "ScenarioServer_01", recovered_x5) == h(
        "Avatar_0000001", "ScenarioServer_01", x5
    )
    return results


def cost(iterations):
    """Time of the published single-digest mask against counter-mode expansion."""
    key = (secrets.token_bytes(32), secrets.token_bytes(32), "1760000000.0")
    out = {}
    for name, fields in MESSAGES.items():
        nbytes = sum(bits for _, bits in fields) // 8
        payload = secrets.token_bytes(nbytes)
        published = time_ms(functools.partial(truncated_mask, payload, *key), iterations)
        expanded = functools.partial(h_mask, nbytes, *key)
        fixed = time_ms(lambda p=payload, m=expanded: xor_bytes(p, m()), iterations)
        out[name] = {
            "payload_bytes": nbytes,
            "published_ms": published,
            "counter_mode_ms": fixed,
            "extra_ms": fixed - published,
            "extra_hash_calls": -(-nbytes * 8 // M["hash"]) - 1,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=20000)
    args = ap.parse_args()

    cov = coverage()
    print("Mask coverage under the paper's Section VI-C size model")
    print(f"  {'msg':<5} {'payload':>8} {'mask':>6} {'unmasked':>9}   exposed")
    for name, c in cov.items():
        fields = ", ".join(f"{f['bits']} bits of {f['field']}" for f in c["exposed_fields"])
        print(
            f"  {name:<5} {c['payload_bits']:>6} b {c['mask_bits']:>4} b {c['exposed_bits']:>7} b   {fields}"
        )

    print("\nRecovered from the message bytes alone, with no key material:")
    demo = demonstrate()
    for name, d in demo.items():
        mark = "verified" if d["correct"] else "FAILED"
        print(f"  {name}: {d['recovered']:<22} [{mark}]")
    print(
        f"  MS3: D2 = h(avt_i || SID_j || x5) recomputes from the recovered x5 "
        f"[{'verified' if demo['MS3']['D2_recomputable'] else 'FAILED'}]"
    )
    print(
        f"  session randomness an adversary holding D1 must still guess: "
        f"{demo['MS1']['x4_bits_remaining']} bits of x4 (intended 160)"
    )

    print(f"\nCost of counter-mode mask expansion ({args.iterations} iterations)")
    cst = cost(args.iterations)
    user_ms, server_ms = PAPER_COMPUTATION["Proposed (paper)"]
    th = PAPER_PRIMITIVES["Th"]
    extra_user = cst["MS1"]["extra_hash_calls"] * th["user"]
    extra_server = cst["MS3"]["extra_hash_calls"] * th["server"]
    for name, c in cst.items():
        print(
            f"  {name}: {c['published_ms'] * 1000:>7.3f} us -> {c['counter_mode_ms'] * 1000:>7.3f} us "
            f"(+{c['extra_ms'] * 1000:.3f} us, +{c['extra_hash_calls']} h call)"
        )
    print(
        f"  In the paper's own Table IV terms: +{extra_user:.4f} ms on the user side "
        f"({extra_user / user_ms * 100:.3f}% of {user_ms} ms)"
    )
    print(
        f"                                     +{extra_server:.4f} ms on the server side "
        f"({extra_server / server_ms * 100:.2f}% of {server_ms} ms)"
    )
    print("  Communication cost: unchanged (Table VI is already paying for the full payload).")

    out = save_json(
        "masking.json",
        {
            "machine": machine_info(),
            "iterations": args.iterations,
            "size_model": M,
            "coverage": cov,
            "recovery": demo,
            "cost": cst,
            "paper_terms": {"extra_user_ms": extra_user, "extra_server_ms": extra_server},
        },
    )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
