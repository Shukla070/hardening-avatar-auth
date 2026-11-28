"""
Tables VII and VIII: energy cost.

The paper measured the voltage and current of three mobile devices with the
"Ampere" application (Table VII), then derived energy from the user-side
computation time with W = U * I * t (Table VIII). No power meter is involved
in Table VIII itself -- it is arithmetic over Table VII and Table V.

This script does three things:

  1. reproduces the paper's own Table VIII from Table VII and Table V, as a
     check that our reading of their method is right;
  2. recomputes the same table using the user-side time this implementation
     actually measures (from bench/protocol.py), on the same three devices;
  3. reports the unit. The paper prints uJ, but U(V) * I(A) * t(s) on these
     values yields millijoules, and every printed entry matches at mJ scale.

Run bench/protocol.py first so a measured user-side time is available.

Usage: python bench/energy.py [--label laptop]
"""

import argparse

from common import PAPER_COMPUTATION, PAPER_ENERGY, PAPER_ENERGY_DEVICES, load_json, save_json

DEVICES = PAPER_ENERGY_DEVICES


def energy_mj(volts, milliamps, ms):
    """W = U * I * t, with I in mA and t in ms, returned in millijoules."""
    return volts * (milliamps / 1000.0) * (ms / 1000.0) * 1000.0


def table(times_ms, title):
    print(f"\n{title}")
    print(f"  {'scheme':<24}" + "".join(f"{d:>12}" for d in DEVICES))
    rows = {}
    for scheme, t in times_ms.items():
        vals = {d: energy_mj(p["volts"], p["milliamps"], t) for d, p in DEVICES.items()}
        rows[scheme] = vals
        print(f"  {scheme:<24}" + "".join(f"{vals[d]:>12.3f}" for d in DEVICES))
    print(f"  {'':<24}" + "".join(f"{'(mJ)':>12}" for _ in DEVICES))
    return rows


def main():
    ap = argparse.ArgumentParser(description="Energy cost (paper Tables VII-VIII)")
    ap.add_argument("--label", default="laptop")
    args = ap.parse_args()

    print("Table VII -- voltage and current of devices (as measured in the paper)")
    print(f"  {'equipment':<12}{'U (V)':>8}{'I (mA)':>9}")
    for name, p in DEVICES.items():
        print(f"  {name:<12}{p['volts']:>8}{p['milliamps']:>9}")

    # 1. Reproduce the paper's Table VIII from its own user-side times.
    paper_times = {name: user for name, (user, _server) in PAPER_COMPUTATION.items()}
    reproduced = table(paper_times, "Table VIII -- recomputed from Table VII and the paper's Table V times")

    worst = 0.0
    for scheme, vals in reproduced.items():
        printed = PAPER_ENERGY.get(scheme)
        if not printed:
            continue
        for d, v in vals.items():
            worst = max(worst, abs(v - printed[d]))
    print(f"\n  largest disagreement with the paper's printed Table VIII: {worst:.4f} mJ")
    print(f"  -> the paper's energy table is U*I*t over Table VII: {worst < 0.05}")

    # 2. Same devices, our measured user-side time.
    try:
        measured = load_json(f"protocol_{args.label}.json")
    except FileNotFoundError:
        print(f"\n  (run bench/protocol.py --label {args.label} first for the measured row)")
        save_json("energy.json", {"devices": DEVICES, "paper_recomputed": reproduced})
        return

    # protocol.py reports mean/median/stdev; the median is the stable figure.
    ours_ms = measured["login"]["user_ms"]["median"]
    ours = table(
        {f"Ours (measured, {args.label})": ours_ms},
        f"Table VIII -- this implementation, user-side {ours_ms:.4f} ms",
    )
    paper_ours = PAPER_ENERGY["Proposed (paper)"]
    row = next(iter(ours.values()))
    print(
        f"\n  paper (Honor V20, {paper_times['Proposed (paper)']} ms): "
        + ", ".join(f"{d} {paper_ours[d]:.3f}" for d in DEVICES)
        + " mJ"
    )
    factor = paper_times["Proposed (paper)"] / ours_ms if ours_ms else float("nan")
    print(
        f"  ours  ({args.label}, {ours_ms:.4f} ms): "
        + ", ".join(f"{d} {row[d]:.3f}" for d in DEVICES)
        + " mJ"
    )
    print(f"  ratio: {factor:.1f}x lower, entirely because the user-side time is {factor:.1f}x lower.")
    print("  Energy here is a function of time, so it inherits the platform gap in Table IV;")
    print("  it is not an independent measurement.")

    save_json(
        "energy.json",
        {
            "devices": DEVICES,
            "paper_recomputed": reproduced,
            "paper_printed": PAPER_ENERGY,
            "ours": ours,
            "our_user_ms": ours_ms,
            "label": args.label,
        },
    )
    print("\nSaved results/energy.json")


if __name__ == "__main__":
    main()
