"""
Figs. 5 and 6: computation and communication cost comparison charts.

Reads results/protocol_<label>.json, primitives_<label>.json and comm_cost.json.
Writes results/fig5_computation.png and results/fig6_communication.png.

Usage: python bench/plots.py [--label laptop]
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import PAPER_COMMUNICATION, PAPER_COMPUTATION, PAPER_LOGIN_OPS, RESULTS_DIR, load_json

# Reference palette (dataviz skill): categorical slots 1-2, de-emphasis gray, text inks, surface
SURFACE = "#fcfcfb"
SERIES_1, SERIES_2 = "#2a78d6", "#eb6834"
MUTED = "#b4b3ad"
TEXT, TEXT_2 = "#0b0b0b", "#52514e"
GRID = "#e4e3df"


def style(ax, title, xlabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=12)
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def fig_computation(label):
    prim = load_json(f"primitives_{label}.json")["ms"]
    ours_user = PAPER_LOGIN_OPS["user"]["Tf"] * prim["Tf"] + PAPER_LOGIN_OPS["user"]["Th"] * prim["Th"]
    ours_server = PAPER_LOGIN_OPS["server"]["Th"] * prim["Th"]
    rows = sorted(PAPER_COMPUTATION.items(), key=lambda kv: sum(kv[1]))
    rows.insert(0, (f"This implementation ({label})*", (ours_user, ours_server)))
    names = [r[0] for r in rows]
    user = [r[1][0] for r in rows]
    srv = [r[1][1] for r in rows]

    fig, ax = plt.subplots(figsize=(8.5, 4.2), facecolor=SURFACE)
    y = range(len(rows))
    bar = dict(height=0.6, edgecolor=SURFACE, linewidth=2)
    ax.barh(y, user, color=SERIES_1, label="User device", **bar)
    ax.barh(y, srv, left=user, color=SERIES_2, label="Scenario server", **bar)
    for i, (u, s) in enumerate(zip(user, srv, strict=True)):
        ax.text(u + s + 2, i, f"{u + s:.2f} ms", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(list(y), names, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, max(u + s for u, s in zip(user, srv, strict=True)) * 1.18)
    style(ax, "Login & authentication computation cost", "milliseconds (lower is better)")
    ax.legend(loc="upper right", frameon=False, labelcolor=TEXT_2)  # top rows are short: free space
    fig.text(
        0.01,
        0.01,
        "* paper's operation model (user Tf + 8Th, server 6Th) with primitives timed on this machine; "
        "other rows are the paper's Table V (phone / laptop).",
        fontsize=7.5,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = os.path.join(RESULTS_DIR, "fig5_computation.png")
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    return path


def fig_communication():
    comm = load_json("comm_cost.json")
    rows = sorted(PAPER_COMMUNICATION.items(), key=lambda kv: kv[1])
    rows.insert(0, ("This implementation (binary)", comm["login"]["totals"]["binary"]))
    names = [r[0] for r in rows]
    bits = [r[1] for r in rows]
    colors = [SERIES_1 if n.startswith(("Proposed", "This")) else MUTED for n in names]

    fig, ax = plt.subplots(figsize=(8.5, 4.0), facecolor=SURFACE)
    ax.barh(range(len(rows)), bits, height=0.6, color=colors, edgecolor=SURFACE, linewidth=2)
    for i, b in enumerate(bits):
        ax.text(b + 25, i, f"{b} bits", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(rows)), names, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, max(bits) * 1.15)
    style(ax, "Login & authentication communication cost", "bits exchanged (lower is better)")
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "fig6_communication.png")
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="this-machine")
    args = parser.parse_args()
    for p in (fig_computation(args.label), fig_communication()):
        print(f"Saved {os.path.relpath(p)}")
