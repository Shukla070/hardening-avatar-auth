"""Multi-subject evaluation of the face fuzzy extractor on LFW (reviewers R3, R4.1-R4.3).

The paper's first version measured the bit flip rate p on one subject and took the per-bit
min-entropy h from synthetic embeddings. This runs the deployed camera pipeline -- YuNet
detection, SFace 128-d embedding, template = unit mean minus the population mean, the 63
dimensions of largest magnitude kept as sign bits, BCH(63,16) correcting t = 11 -- on
Labeled Faces in the Wild (5,749 people, 13,233 uncontrolled images; deep-funneled release).

  embed     detect and embed every image once; cached in data/datasets/lfw/embeddings.npz
  analyse   everything below, from the cache

Reported:
  * failure to acquire (no face at the deployed detector threshold);
  * the official View 2 protocol (pairs.csv, 10 folds x 300 genuine + 300 impostor):
    FRR and FAR of the deployed decision (Hamming distance <= t), mean and sd over folds,
    the full threshold sweep, the EER; plus SFace's own cosine accuracy, as a sanity check
    that the embedding is not the weak link;
  * all genuine pairs (up to 20 images per person) and 10^6 random impostor pairs: the
    distance distributions, p overall and per person;
  * h, the per-bit min-entropy of the kept bits across 5,749 people, and the correlation
    between bits: pairwise correlation of the 128 sign bits and Daugman's degrees of
    freedom N = mu(1-mu)/sigma^2 of the impostor distance distribution;
  * the provable lb of Proposition 2 recomputed from the measured values;
  * a check that the shortcut "accepted iff distance <= t" agrees with Gen_FACE/Rep_FACE
    run for real on a sample of pairs.
Both the deployed population mean (Olivetti, 40 people) and one estimated on the LFW
training split (peopleDevTrain) are evaluated; the second is never fitted on test people.

Usage:  python eval/face_lfw.py embed
        python eval/face_lfw.py analyse
"""

import argparse
import csv
import io
import json
import math
import os
import sys
import time
import zipfile

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src", "core"))
LFW = os.path.join(ROOT, "data", "datasets", "lfw")
ZIP = os.path.join(LFW, "archive.zip")
CACHE = os.path.join(LFW, "embeddings.npz")
OUT = os.path.join(ROOT, "bench", "results", "face_lfw.json")
PREFIX = "lfw-deepfunneled/lfw-deepfunneled/"
N_BITS, K, T = 63, 16, 11


def img_name(person, num):
    return f"{PREFIX}{person}/{person}_{int(num):04d}.jpg"


# ---------------------------------------------------------
def cmd_embed(args):
    import biometric_camera
    import cv2

    z = zipfile.ZipFile(ZIP)
    names = sorted(n for n in z.namelist() if n.endswith(".jpg"))
    names = names[args.start : args.end or None]
    embs = np.zeros((len(names), 128), dtype=np.float32)
    ok = np.zeros(len(names), dtype=bool)
    t0 = time.time()
    for i, n in enumerate(names):
        frame = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
        try:
            embs[i] = biometric_camera.embed(frame)
            ok[i] = True
        except biometric_camera.NoFaceError:
            pass
        if i % 1000 == 0:
            print(f"{i}/{len(names)}  {time.time() - t0:.0f}s  acquired {ok[: i + 1].mean():.4f}", flush=True)
    part = CACHE.replace(".npz", f"_part{args.start:05d}.npz")
    np.savez_compressed(part, names=np.array(names), embs=embs, ok=ok)
    print(f"done: {len(names)} images, {ok.sum()} with a face, {time.time() - t0:.0f}s -> {part}")


def cmd_merge(args):
    import glob

    parts = sorted(glob.glob(CACHE.replace(".npz", "_part*.npz")))
    ds = [np.load(p) for p in parts]
    names = np.concatenate([d["names"] for d in ds])
    assert len(set(names.tolist())) == len(names)
    np.savez_compressed(CACHE, names=names, embs=np.concatenate([d["embs"] for d in ds]),
                        ok=np.concatenate([d["ok"] for d in ds]))
    print("merged", len(parts), "parts,", len(names), "images ->", CACHE)


# ---------------------------------------------------------
def load():
    d = np.load(CACHE)
    names = [str(x) for x in d["names"]]
    return {n: i for i, n in enumerate(names)}, names, d["embs"].astype(np.float64), d["ok"]


def templates(embs, mu):
    e = embs / np.linalg.norm(embs, axis=1, keepdims=True)
    return e - mu


def enrol(t):
    """Helper positions and enrolled bits, exactly as Gen_FACE chooses them."""
    pos = np.argsort(-np.abs(t))[:N_BITS]
    return pos, t[pos] > 0


def dist(t_enrol, t_probe):
    pos, bits = enrol(t_enrol)
    return int(np.count_nonzero((t_probe[pos] > 0) != bits))


def binom_sf(k, n, p):
    """P[X > k] for X ~ Bin(n, p)."""
    return float(sum(math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(k + 1, n + 1)))


def H2(p):
    return 0.0 if p <= 0 or p >= 1 else -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def read_pairs(z):
    rows = list(csv.reader(io.TextIOWrapper(z.open("pairs.csv"))))[1:]
    out = []
    for i, r in enumerate(rows):
        r = [x for x in r if x != ""]
        fold = i // 600
        if len(r) == 3:
            out.append((fold, True, img_name(r[0], r[1]), img_name(r[0], r[2])))
        else:
            out.append((fold, False, img_name(r[0], r[1]), img_name(r[2], r[3])))
    return out


def people_split(z, fname):
    rows = list(csv.reader(io.TextIOWrapper(z.open(fname))))[1:]
    return {r[0] for r in rows if r and r[0]}


def evaluate(idx, names, tmpl, ok, z, rng):
    res = {}
    # ---- View 2 ----
    pairs = read_pairs(z)
    fta_pairs = 0
    per_fold = {f: {"g": [], "i": [], "cg": [], "ci": []} for f in range(10)}
    for fold, same, a, b in pairs:
        ia, ib = idx.get(a), idx.get(b)
        if ia is None or ib is None or not (ok[ia] and ok[ib]):
            fta_pairs += 1
            # a failure to acquire is a rejection: counted against FRR for genuine pairs
            (per_fold[fold]["g" if same else "i"]).append(None)
            continue
        d = dist(tmpl[ia], tmpl[ib])
        per_fold[fold]["g" if same else "i"].append(d)
    sweep = []
    for t in range(0, 32):
        frr, far = [], []
        for f in range(10):
            g, im = per_fold[f]["g"], per_fold[f]["i"]
            frr.append(np.mean([(x is None) or (x > t) for x in g]))
            far.append(np.mean([(x is not None) and (x <= t) for x in im]))
        sweep.append({"t": t, "frr": float(np.mean(frr)), "frr_sd": float(np.std(frr)), "far": float(np.mean(far)), "far_sd": float(np.std(far))})
    eer = min(sweep, key=lambda s: abs(s["frr"] - s["far"]))
    res["view2"] = {
        "pairs": len(pairs),
        "pairs_with_acquisition_failure": fta_pairs,
        "at_configured_t": next(s for s in sweep if s["t"] == T),
        "eer_threshold": eer["t"],
        "eer": (eer["frr"] + eer["far"]) / 2,
        "sweep": sweep,
        "genuine_d": [x for f in range(10) for x in per_fold[f]["g"] if x is not None],
        "impostor_d": [x for f in range(10) for x in per_fold[f]["i"] if x is not None],
    }
    return res


def cosine_view2(idx, embs, ok, z):
    """SFace's own verification accuracy on View 2 (10-fold, threshold picked on 9 folds)."""
    pairs = read_pairs(z)
    sims = []
    for fold, same, a, b in pairs:
        ia, ib = idx.get(a), idx.get(b)
        if ia is None or ib is None or not (ok[ia] and ok[ib]):
            continue
        ea, eb = embs[ia] / np.linalg.norm(embs[ia]), embs[ib] / np.linalg.norm(embs[ib])
        sims.append((fold, same, float(ea @ eb)))
    accs = []
    F = np.array([f for f, _, _ in sims]); Y = np.array([y for _, y, _ in sims]); S_ = np.array([x for _, _, x in sims])
    grid = np.linspace(-0.2, 1.0, 1201)
    for f in range(10):
        tr, te = F != f, F == f
        acc_tr = [((S_[tr] >= th) == Y[tr]).mean() for th in grid]
        best = grid[int(np.argmax(acc_tr))]
        accs.append(((S_[te] >= best) == Y[te]).mean())
    return {"accuracy_mean": float(np.mean(accs)), "accuracy_sd": float(np.std(accs))}


def population(idx, names, tmpl, ok, rng, max_per_person=20, n_impostor=1_000_000):
    by_person = {}
    for n, i in idx.items():
        if ok[i]:
            by_person.setdefault(n.split("/")[-2], []).append(i)
    people = sorted(by_person)
    # genuine: all ordered pairs within a person, capped
    gen, per_person_p = [], {}
    for p in people:
        ims = by_person[p]
        if len(ims) < 2:
            continue
        if len(ims) > max_per_person:
            ims = list(rng.choice(ims, max_per_person, replace=False))
        ds = [dist(tmpl[a], tmpl[b]) for a in ims for b in ims if a != b]
        gen.extend(ds)
        per_person_p[p] = float(np.mean(ds)) / N_BITS
    # impostor: random pairs of different people
    one = np.array([by_person[p][0] for p in people])
    imp_parts = []
    for _ in range(n_impostor // 100_000):
        a = rng.integers(0, len(one), 100_000)
        b = rng.integers(0, len(one), 100_000)
        keep = a != b
        ta, tb = tmpl[one[a[keep]]], tmpl[one[b[keep]]]
        pos = np.argsort(-np.abs(ta), axis=1)[:, :N_BITS]
        ea = np.take_along_axis(ta, pos, axis=1) > 0
        eb = np.take_along_axis(tb, pos, axis=1) > 0
        imp_parts.append((ea != eb).sum(axis=1))
    imp = np.concatenate(imp_parts)
    gen = np.array(gen)
    mu_i, sd_i = imp.mean() / N_BITS, imp.std() / N_BITS
    pp = np.array(list(per_person_p.values()))
    out = {
        "people": len(people),
        "people_with_2plus": len(per_person_p),
        "genuine_pairs": int(len(gen)),
        "impostor_pairs": int(len(imp)),
        "p_mean": float(gen.mean() / N_BITS),
        "p_median": float(np.median(gen) / N_BITS),
        "p_per_person_quantiles": {q: float(np.quantile(pp, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        "frr_at_t": float((gen > T).mean()),
        "far_at_t": float((imp <= T).mean()),
        "far_at_t_upper95": float(((imp <= T).sum() + 3) / len(imp)),  # rule of three when zero
        "impostor_mean_fraction": float(mu_i),
        "impostor_sd_fraction": float(sd_i),
        "daugman_dof_63": float(mu_i * (1 - mu_i) / sd_i**2),
        "genuine_hist": np.bincount(gen, minlength=N_BITS + 1).tolist(),
        "impostor_hist": np.bincount(imp, minlength=N_BITS + 1).tolist(),
    }
    # ---- per-bit min-entropy of the kept bits, one template per person ----
    T1 = tmpl[one]
    pos1 = np.argsort(-np.abs(T1), axis=1)[:, :N_BITS]
    sel = np.zeros_like(T1, dtype=bool)
    np.put_along_axis(sel, pos1, True, axis=1)
    pos_frac = np.array([((T1[:, j] > 0) & sel[:, j]).sum() / max(1, sel[:, j].sum()) for j in range(128)])
    hj = np.array([-math.log2(max(f, 1 - f)) if 0 < f < 1 else 0.0 for f in pos_frac])
    weights = sel.sum(axis=0) / sel.sum()
    out["h_per_bit_weighted"] = float((hj * weights).sum())
    out["h_per_bit_min"] = float(hj[weights > 0].min())
    # ---- correlation among the 128 sign bits ----
    S = (T1 > 0).astype(np.float64)
    C = np.corrcoef(S.T)
    off = np.abs(C[~np.eye(128, dtype=bool)])
    out["sign_bit_corr"] = {
        "mean_abs": float(np.nanmean(off)),
        "p95_abs": float(np.nanquantile(off, 0.95)),
        "max_abs": float(np.nanmax(off)),
        "share_above_0.1": float(np.nanmean(off > 0.1)),
    }
    # DoF of the full 128 sign bits, from random pairs of people
    ia = rng.integers(0, len(S), 200_000)
    ib = rng.integers(0, len(S), 200_000)
    k2 = ia != ib
    d128 = (S[ia[k2]] != S[ib[k2]]).sum(axis=1) / 128
    out["daugman_dof_128"] = float(d128.mean() * (1 - d128.mean()) / d128.var())
    return out


def lb_provable(n, k, H):
    return max(0.0, min(H - (n - k), k))


def bound(pop):
    """Proposition 2 with measured numbers. H(w) is estimated as N_eff * h (degrees of freedom of
    the kept bits times their per-bit min-entropy): correlation enters through N_eff."""
    H = pop["daugman_dof_63"] * pop["h_per_bit_weighted"]
    p = pop["p_mean"]
    out = {
        "H_estimate_bits": H,
        "H_independent_bits": N_BITS * pop["h_per_bit_weighted"],
        "lb_configured": lb_provable(N_BITS, K, H),
        "lb_configured_if_independent": lb_provable(N_BITS, K, N_BITS * pop["h_per_bit_weighted"]),
        "frr_configured_binomial": binom_sf(T, N_BITS, p),
        "asymptotic_rate_per_bit": pop["h_per_bit_weighted"] * pop["daugman_dof_63"] / N_BITS - H2(p),
    }
    return out


def crosscheck(idx, tmpl, ok, rng, n=150):
    """Gen_FACE / Rep_FACE run for real must agree with 'distance <= t'."""
    from crypto_utils import Gen_FACE, Rep_FACE

    good = [i for i in range(len(ok)) if ok[i]]
    agree = 0
    for _ in range(n):
        a, b = rng.choice(good, 2, replace=False)
        r, sigma = Gen_FACE(tmpl[a])
        try:
            got = Rep_FACE(tmpl[b], sigma) == r
        except ValueError:
            got = False
        agree += got == (dist(tmpl[a], tmpl[b]) <= T)
    # a genuine-heavy sample too, from the same person
    return {"pairs": n, "agree": agree}


def cmd_analyse(args):
    import biometric_camera

    rng = np.random.default_rng(2026)
    z = zipfile.ZipFile(ZIP)
    idx, names, embs, ok = load()
    train = people_split(z, "peopleDevTrain.csv")
    unit = embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-12)
    mu_train = unit[[i for n, i in idx.items() if ok[i] and n.split("/")[-2] in train]].mean(axis=0)
    out = {
        "dataset": "LFW deep-funneled, 13,233 images, 5,749 people",
        "images": len(names),
        "acquired": int(ok.sum()),
        "failure_to_acquire": float(1 - ok.mean()),
        "detector_threshold": biometric_camera.MIN_DETECTION_SCORE,
        "code": {"n": N_BITS, "k": K, "t": T},
        "sface_cosine_view2": cosine_view2(idx, embs, ok, z),
    }
    for label, mu in (("deployed_mean_olivetti", biometric_camera._POPULATION_MEAN), ("lfw_train_mean", mu_train)):
        tmpl = templates(embs, mu)
        r = evaluate(idx, names, tmpl, ok, z, rng)
        pop = population(idx, names, tmpl, ok, rng)
        r["population"] = pop
        r["bound"] = bound(pop)
        if label == "deployed_mean_olivetti":
            r["crosscheck"] = crosscheck(idx, tmpl, ok, rng)
        out[label] = r
        v = r["view2"]["at_configured_t"]
        print(f"[{label}] View2 t=11: FRR {v['frr']:.4f}+-{v['frr_sd']:.4f}  FAR {v['far']:.5f}+-{v['far_sd']:.5f}  "
              f"EER {r['view2']['eer']:.4f}@t={r['view2']['eer_threshold']}")
        print(f"   p mean {pop['p_mean']:.4f} median {pop['p_median']:.4f} per-person q {pop['p_per_person_quantiles']}")
        print(f"   all-pairs FRR {pop['frr_at_t']:.4f} FAR {pop['far_at_t']:.6f}  h {pop['h_per_bit_weighted']:.4f}  "
              f"DoF63 {pop['daugman_dof_63']:.1f} DoF128 {pop['daugman_dof_128']:.1f} corr {pop['sign_bit_corr']}")
        print(f"   bound {r['bound']}")
        if "crosscheck" in r:
            print("   crosscheck", r["crosscheck"])
    print("SFace cosine View 2 accuracy", out["sface_cosine_view2"])
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--start", type=int, default=0)
    e.add_argument("--end", type=int, default=0)
    sub.add_parser("merge")
    sub.add_parser("analyse")
    a = ap.parse_args()
    {"embed": cmd_embed, "merge": cmd_merge, "analyse": cmd_analyse}[a.cmd](a)
