"""
Figures for the four findings: server scalability, key entropy, commitment tolerance,
and mask coverage.

Reads results/scalability_<label>.json, key_entropy.json, avatar_commitment.json and
masking.json, and writes fig7..fig10 beside them. Same palette as bench/plots.py so the
whole figure set matches.

Usage: python bench/plots_findings.py [--label laptop]
"""

import argparse
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS_DIR, load_json

SURFACE = "#fcfcfb"
SERIES_1, SERIES_2, SERIES_3, SERIES_4 = "#2a78d6", "#eb6834", "#1f9d6b", "#9459d4"
MUTED = "#b4b3ad"
TEXT, TEXT_2 = "#0b0b0b", "#52514e"
GRID = "#e4e3df"


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=12)
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def human_time(seconds):
    for unit, size in (("y", 31557600), ("d", 86400), ("h", 3600), ("min", 60)):
        if seconds >= size:
            return f"{seconds / size:.3g} {unit}"
    return f"{seconds:.3g} s"


def save(fig, name):
    path = os.path.join(RESULTS_DIR, name)
    fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------
# Fig. 7: server cost of one login against the number of registered users
# ---------------------------------------------------------
def fig_scalability(label):
    data = load_json(f"scalability_{label}.json")
    rows = data["rows"]
    n = [r["N"] for r in rows]

    fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor=SURFACE)
    series = [
        ("miss_ms", "Forged login (no credential)", SERIES_2, "-", "o"),
        ("hit_last_ms", "Genuine, record scanned last", SERIES_4, "-", "s"),
        ("hit_median_ms", "Genuine, average position", SERIES_1, "-", "^"),
        ("hit_first_ms", "Genuine, record scanned first", MUTED, "--", "v"),
        ("indexed_hit_ms", "Pseudonym-indexed variant", SERIES_3, "-", "D"),
    ]
    for key, lbl, colour, ls, marker in series:
        ax.plot(
            n, [r[key] for r in rows], ls, color=colour, marker=marker, markersize=4, linewidth=1.8, label=lbl
        )
    ax.axhline(data["paper_server_ms"], color=TEXT_2, linewidth=1, linestyle=":")
    ax.text(
        300,
        data["paper_server_ms"] * 1.3,
        f"Table V: 6Th = {data['paper_server_ms']} ms, independent of N",
        fontsize=8,
        color=TEXT_2,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    style(
        ax,
        "Server cost of one login against the size of the user base",
        "registered users N (log scale)",
        "server time per login, ms (log scale)",
    )
    ax.legend(loc="upper left", frameon=False, labelcolor=TEXT_2, fontsize=9)
    fit = data["fit"]
    fig.text(
        0.0,
        -0.04,
        f"Forged logins fit {fit['slope_ms_per_record'] * 1000:.2f} us per registered record "
        f"(R^2 = {fit['r2']:.5f}); the scan has no early exit when nothing matches.",
        fontsize=7.5,
        color=TEXT_2,
    )
    return save(fig, "fig7_scalability.png")


# ---------------------------------------------------------
# Fig. 8: what the biometric bit budget buys, and what lb costs the adversary
# ---------------------------------------------------------
def fig_key_entropy():
    data = load_json("key_entropy.json")
    grid = data["grid"]
    hbit = data["per_bit_min_entropy"]
    conf = data["configured"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.2), facecolor=SURFACE)

    palette = [SERIES_1, SERIES_2, SERIES_4, SERIES_3, MUTED, TEXT]
    markers = "os^Dv*"
    measured_p = round(data["measured_flip_rate"]["p"], 4) if data.get("measured_flip_rate") else None
    for i, p in enumerate(data["flip_rates"]):
        rows = sorted((r for r in grid if r["p"] == p), key=lambda r: r["n"])
        ns = [r["n"] for r in rows]
        is_measured = measured_p is not None and abs(p - measured_p) < 1e-9
        ax1.plot(
            ns,
            [r["lb"] for r in rows],
            color=palette[i % len(palette)],
            marker=markers[i % len(markers)],
            markersize=6 if is_measured else 5,
            linewidth=2.8 if is_measured else 1.8,
            label=f"p = {p:.3f} (measured)" if is_measured else f"bit error rate {p:.2f}",
            zorder=4 if is_measured else 2,
        )
        ax1.plot(
            ns,
            [r["asymptotic"] for r in rows],
            color=palette[i % len(palette)],
            linewidth=1.0,
            linestyle=":",
            alpha=0.8,
        )
    ax1.scatter([conf["n"]], [conf["lb"]], s=90, facecolors="none", edgecolors=TEXT, linewidths=1.6, zorder=5)
    ax1.annotate(
        f"as configured\nBCH(63, {conf['k']}), lb = {conf['lb']:.0f}",
        (conf["n"], conf["lb"]),
        xytext=(150, 120),
        fontsize=8,
        color=TEXT_2,
        arrowprops=dict(arrowstyle="->", color=TEXT_2, linewidth=0.8),
    )
    style(
        ax1,
        "Provable key entropy vs. the bit budget",
        "code length n = number of biometric bits",
        "provable lb (bits)",
    )
    ax1.legend(loc="upper left", frameon=False, labelcolor=TEXT_2, fontsize=9)

    guesses = [g for g in data["offline_guessing"] if g["dict_name"] == "10^6"]
    guesses.sort(key=lambda g: g["lb"])
    lbs = [g["lb"] for g in guesses]
    years = [g["seconds"] / 31557600 for g in guesses]
    colours = [SERIES_2 if v == round(conf["lb"]) else SERIES_1 for v in lbs]
    bars = ax2.bar([str(v) for v in lbs], years, color=colours, edgecolor=SURFACE, linewidth=2)
    ax2.set_yscale("log")
    ax2.set_ylim(top=10 ** (math.log10(max(years)) + 3.5))
    for bar, g in zip(bars, guesses, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 2.2,
            f"2^{g['log2_space']:.0f}\n{human_time(g['seconds'])}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=TEXT,
        )
    ax2.axhline(3600 / 31557600, color=TEXT_2, linewidth=1, linestyle=":")
    ax2.text(
        0.80, 3600 / 31557600 * 1.8, "one hour", fontsize=8, color=TEXT_2, transform=ax2.get_yaxis_transform()
    )
    style(
        ax2,
        "Cost of guessing the stored values",
        "lb (bits)",
        "time at 10^9 hashes/s, years (log scale)",
    )
    fig.text(
        0.0,
        -0.03,
        f"Left: the best BCH code at each length for a false reject rate under "
        f"{data['target_frr']:g}; solid is achieved, dotted the asymptotic ceiling "
        f"n(h - H2(p)).\nh = {hbit:.2f} is measured on the face pipeline and is the most "
        f"favourable value available. Right: Theorem 1's 2^lb |D| search, |D| = 10^6, "
        f"two hashes per candidate.",
        fontsize=7.5,
        color=TEXT_2,
    )
    return save(fig, "fig8_key_entropy.png")


# ---------------------------------------------------------
# Fig. 9: tolerance of the first-image commitment
# ---------------------------------------------------------
def fig_commitment():
    data = load_json("avatar_commitment.json")
    rates = {(r["bits"], r["rel_error"]): r["rate"] for r in data["match_rate"]}
    errors = data["errors"]
    configured = data["configured_bits"]

    fig, ax = plt.subplots(figsize=(7.4, 4.4), facecolor=SURFACE)
    palette = [MUTED, SERIES_3, SERIES_1, SERIES_4, SERIES_2, TEXT]
    for colour, bits in zip(palette, data["q_bits"], strict=True):
        ax.plot(
            errors,
            [rates[(bits, e)] for e in errors],
            color=colour,
            marker="o",
            markersize=3.5,
            linewidth=2.0 if bits == configured else 1.4,
            label=f"{bits} bits" + (" (configured)" if bits == configured else ""),
        )
    ax.set_xscale("log")
    ax.set_ylim(-0.03, 1.03)
    style(
        ax,
        "Avatars that still satisfy FI_i = h(Img_i || x3)",
        "relative error on the continuous appearance parameters (log scale)",
        "fraction accepted by the commitment check",
    )
    ax.legend(loc="center right", frameon=False, labelcolor=TEXT_2, fontsize=9)
    fig.text(
        0.0,
        -0.05,
        "Read right to left as an adversary reconstructing the avatar ever more precisely, and "
        "left to right as a legitimate\nre-render drifting ever further. One curve serves both: "
        "the check is a single hash, so the two cannot be set apart.",
        fontsize=7.5,
        color=TEXT_2,
    )
    return save(fig, "fig9_commitment.png")


# ---------------------------------------------------------
# Fig. 10: mask coverage of MS1 and MS3
# ---------------------------------------------------------
def fig_masking():
    data = load_json("masking.json")
    cov = data["coverage"]
    names = list(cov)

    fig, ax = plt.subplots(figsize=(7.0, 2.3), facecolor=SURFACE)
    y = range(len(names))
    covered = [cov[n]["covered_bits"] for n in names]
    exposed = [cov[n]["exposed_bits"] for n in names]
    bar = dict(height=0.45, edgecolor=SURFACE, linewidth=2)
    ax.barh(y, covered, color=SERIES_1, label="covered by h(.)", **bar)
    ax.barh(y, exposed, left=covered, color=SERIES_2, label="sent unmasked", **bar)
    for i, n in enumerate(names):
        fields = ", ".join(f"{f['bits']} b of {f['field']}" for f in cov[n]["exposed_fields"])
        ax.text(covered[i] + exposed[i] + 12, i, fields, va="center", fontsize=9, color=TEXT)
    ax.set_yticks(list(y), [f"{n}  ({cov[n]['payload_bits']} b)" for n in names], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, max(c + e for c, e in zip(covered, exposed, strict=True)) * 1.45)
    style(ax, "Mask coverage of the two masked login messages", "bits", "")
    ax.yaxis.grid(False)
    ax.legend(loc="center right", frameon=False, labelcolor=TEXT_2, fontsize=9)
    extra = data["paper_terms"]
    fig.text(
        0.0,
        -0.26,
        f"Payload sizes are the paper's Section VI-C model, as costed in Table VI. Counter-mode "
        f"expansion covers both for\n+{extra['extra_user_ms']:.4f} ms on the user side and "
        f"+{extra['extra_server_ms']:.4f} ms on the server side, and no extra bits on the wire.",
        fontsize=7.5,
        color=TEXT_2,
    )
    return save(fig, "fig10_masking.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="laptop")
    args = parser.parse_args()
    for path in (
        fig_scalability(args.label),
        fig_key_entropy(),
        fig_commitment(),
        fig_masking(),
    ):
        print(f"Saved {os.path.relpath(path)}")
