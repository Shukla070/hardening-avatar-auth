"""Figures 3 and 4 of the revised paper, from bench/results/loadtest_<label>.json and
face_lfw.json. Writes vector PDFs (TrueType fonts, no Type 3) beside the results.

Usage: python bench/plots_revision.py
"""
import json, math, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in font_manager.findSystemFonts():
    if "texgyretermes" in f.lower():
        font_manager.fontManager.addfont(f)
import os
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results") + os.sep
sys.path.insert(0, HERE)
plt.rcParams.update({
    "font.family": "TeX Gyre Termes", "mathtext.fontset": "stix", "font.size": 8,
    "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "axes.linewidth": 0.6, "xtick.color": "#444444", "ytick.color": "#444444",
    "grid.color": "#dddddd", "grid.linewidth": 0.5, "lines.linewidth": 1.4, "lines.markersize": 4.5,
    "legend.frameon": False,
})
BLUE, ORANGE, AQUA, VIOLET, GREY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#666666"
W = 4.8  # LNCS text block, inches

# ---------------- Fig. 3: end to end ----------------
lt = json.load(open(R + "loadtest_laptop.json"))
fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.15))
rows = lt["scale"]
for path, col, mk in (("published", ORANGE, "s"), ("hardened", BLUE, "o")):
    rr = sorted([r for r in rows if r["path"] == path], key=lambda r: r["N"])
    N = [r["N"] for r in rr]
    a.plot(N, [r["forged"]["mean_ms"] for r in rr], color=col, marker=mk, ls="--", mfc="white", label=f"{path}, forged")
    a.plot(N, [r["genuine"]["mean_ms"] for r in rr], color=col, marker=mk, ls="-", label=f"{path}, genuine")
a.set_xscale("log"); a.set_yscale("log")
a.set_xlabel("registered users $N$"); a.set_ylabel("latency per login (ms)")
a.set_title("(a) Login latency, end to end", loc="left")
a.set_ylim(0.8, 3e5); a.grid(True, which="major"); a.legend(loc="upper left", handlelength=2.2, fontsize=6.5)
ld = lt["load"]
for path, col, mk in (("published", ORANGE, "s"), ("hardened", BLUE, "o")):
    rr = sorted([r for r in ld if r["path"] == path], key=lambda r: r["clients"])
    b.plot([r["clients"] for r in rr], [r["throughput_per_s"] for r in rr], color=col, marker=mk, label=path)
b.set_xscale("log", base=2); b.set_yscale("log")
b.set_xticks([1, 2, 4, 8, 16]); b.set_xticklabels(["1", "2", "4", "8", "16"])
b.set_xlabel("concurrent clients"); b.set_ylabel("successful logins per second")
b.set_title("(b) Throughput at $N$ = 10,000", loc="left")
b.grid(True, which="major"); b.legend(loc="center right")
fig.tight_layout(w_pad=1.2)
fig.savefig(R + "fig3_scalability.pdf")

# ---------------- Fig. 4: biometrics ----------------
from common import bch_family
fl = json.load(open(R + "face_lfw.json"))
dep, ctr = fl["deployed_mean_olivetti"]["population"], fl["lfw_train_mean"]["population"]
fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.15))
gh, ih = dep["genuine_hist"], dep["impostor_hist"]
gs, isum = sum(gh), sum(ih)
xs = list(range(64))
a.bar([x - 0.2 for x in xs], [g / gs for g in gh], width=0.4, color=BLUE, label="genuine pairs")
a.bar([x + 0.2 for x in xs], [i / isum for i in ih], width=0.4, color=ORANGE, label="impostor pairs")
a.axvline(11.5, color="#191919", lw=0.9, ls="--", label="accepted if $\\leq$ 11 differ")
a.set_xlim(-1, 45)
a.set_xlabel("bits differing, of 63"); a.set_ylabel("share of pairs")
a.set_title("(a) LFW, configured BCH(63,16)", loc="left")
a.set_ylim(0, 0.15); a.set_yticks([0, 0.05, 0.10]); a.legend(loc="upper right", bbox_to_anchor=(1.04, 1.04))

def frr(n, t, p):
    return sum(math.comb(n, e) * p**e * (1 - p) ** (n - e) for e in range(t + 1, n + 1))

he = ctr["h_per_bit_weighted"] * ctr["daugman_dof_63"] / 63
p = ctr["p_mean"]
out = {}
for n, col, mk, ls in ((63, BLUE, "o", "-"), (255, AQUA, "^", "--"), (511, VIOLET, "D", ":")):
    pts = sorted((frr(n, t, p), max(0.0, min(n * he - (n - k), k))) for t, k in bch_family(n))
    # Pareto frontier: the most provable bits reachable at or below each false reject rate
    fx, fy, best = [], [], 0.0
    for x, y in pts:
        if y > best:
            fx.append(x); fy.append(y); best = y
    keep = [i for i, x in enumerate(fx) if x <= 0.95]
    fx, fy = [max(fx[i], 1e-3) for i in keep], [fy[i] for i in keep]
    fx, fy = fx + [0.95], fy + [fy[-1] if fy else 0.0]
    b.step([1e-3] + fx, [0.0] + fy, where="post", color=col, ls=ls, label=f"$n$ = {n}")
    out[n] = list(zip(fx, fy))
conf_frr, conf_lb = frr(63, 11, p), max(0.0, min(63 * he - 47, 16))
b.plot([conf_frr], [conf_lb], marker="o", ms=7, mfc="none", mec="#191919", mew=1.1, ls="none")
b.annotate("BCH(63,16)", (conf_frr, conf_lb), xytext=(0.012, 5), fontsize=7,
           arrowprops=dict(arrowstyle="-", color="#191919", lw=0.6))
b.set_xscale("log"); b.set_xlim(1e-3, 0.95); b.set_ylim(0, 24)
b.set_xlabel("false rejection rate"); b.set_ylabel("provable $lb$ (bits)")
b.set_title("(b) Provable $lb$ against FRR, LFW", loc="left")
b.grid(True); b.legend(loc="upper left")
fig.tight_layout(w_pad=1.2)
fig.savefig(R + "fig4_biometric.pdf")
print({n: [(round(x,3), round(y,1)) for x, y in v[:6]] for n, v in out.items()}, conf_frr, conf_lb)
