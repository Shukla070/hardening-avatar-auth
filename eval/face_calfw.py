"""Cross-age evaluation of the face fuzzy extractor on CALFW (reviewer R4: "over extended
periods").

Cross-Age LFW (Zheng, Deng and Hu, 2017) re-pairs LFW identities so that the two images of
every genuine pair are of the same person at clearly different ages, and the impostor pairs
are of the same sex and race, which removes the easy cues. It keeps LFW's protocol: 10 folds
of 300 genuine and 300 impostor pairs. Running the deployed pipeline on it measures what
years of ageing do to the bit error rate p, and so to the false rejection rate and to the
provable lb of Proposition 2, next to LFW's same-age-or-not pairs.

  embed     detect and embed the original (unaligned) CALFW images, as the camera path would
  analyse   View-2-style FRR/FAR/EER, p over genuine pairs, both centrings

Usage:  python eval/face_calfw.py embed --start 0 --end 6100
        python eval/face_calfw.py embed --start 6100
        python eval/face_calfw.py analyse
"""

import argparse
import glob
import json
import os
import sys
import time
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src", "core"))
import face_lfw as L  # noqa: E402

DIR = os.path.join(HERE, "..", "data", "datasets", "calfw")
ZIP = os.path.join(DIR, "calfw.zip")
IMG = "calfw/images&landmarks/images&landmarks/images/"
CACHE = os.path.join(DIR, "embeddings.npz")
OUT = os.path.join(HERE, "..", "bench", "results", "face_calfw.json")


def cmd_embed(a):
    import biometric_camera
    import cv2

    z = zipfile.ZipFile(ZIP)
    names = sorted(n for n in z.namelist() if n.startswith(IMG) and n.endswith(".jpg"))
    names = names[a.start : a.end or None]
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
        if i % 2000 == 0:
            print(f"{i}/{len(names)} {time.time() - t0:.0f}s acquired {ok[: i + 1].mean():.4f}", flush=True)
    part = CACHE.replace(".npz", f"_part{a.start:05d}.npz")
    np.savez_compressed(part, names=np.array([n[len(IMG):] for n in names]), embs=embs, ok=ok)
    print("done", len(names), int(ok.sum()), f"{time.time() - t0:.0f}s ->", part)


def load():
    ds = [np.load(p) for p in sorted(glob.glob(CACHE.replace(".npz", "_part*.npz")))]
    names = np.concatenate([d["names"] for d in ds]).tolist()
    return {n: i for i, n in enumerate(names)}, np.concatenate([d["embs"] for d in ds]).astype(np.float64), \
        np.concatenate([d["ok"] for d in ds])


def pairs(z):
    lines = [x.split() for x in z.read("calfw/pairs_CALFW.txt").decode().splitlines() if x.strip()]
    out = []
    for i in range(0, len(lines), 2):
        (a, la), (b, lb_) = lines[i], lines[i + 1]
        same = la != "0"
        idx = i // 2
        fold = (int(la) - 1) if same else (idx - 3000) // 300
        out.append((fold, same, a, b))
    return out


def cmd_analyse(a):
    import biometric_camera

    z = zipfile.ZipFile(ZIP)
    idx, embs, ok = load()
    P = pairs(z)
    assert sum(s for _, s, _, _ in P) == 3000 and len(P) == 6000, len(P)
    # LFW training-split mean, from the LFW cache (never fitted on CALFW)
    lz = zipfile.ZipFile(L.ZIP)
    lidx, _, lembs, lok = L.load()
    train = L.people_split(lz, "peopleDevTrain.csv")
    lunit = lembs / np.linalg.norm(lembs, axis=1, keepdims=True)
    mu_train = lunit[[i for n, i in lidx.items() if lok[i] and n.split("/")[-2] in train]].mean(axis=0)
    unit = embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-12)
    out = {"dataset": "CALFW (cross-age LFW), original images", "images": len(idx), "acquired": int(ok.sum()),
           "failure_to_acquire": float(1 - ok.mean())}
    # SFace cosine, 10-fold
    sims = []
    for f, same, x, y in P:
        i, j = idx.get(x), idx.get(y)
        if i is None or j is None or not (ok[i] and ok[j]):
            continue
        sims.append((f, same, float(unit[i] @ unit[j])))
    F = np.array([s[0] for s in sims]); Y = np.array([s[1] for s in sims]); S = np.array([s[2] for s in sims])
    grid = np.linspace(-0.2, 1, 1201); accs = []
    for f in range(10):
        tr, te = F != f, F == f
        th = grid[int(np.argmax([((S[tr] >= g) == Y[tr]).mean() for g in grid]))]
        accs.append(((S[te] >= th) == Y[te]).mean())
    out["sface_cosine_accuracy"] = {"mean": float(np.mean(accs)), "sd": float(np.std(accs))}
    for label, mu in (("deployed_mean_olivetti", biometric_camera._POPULATION_MEAN), ("lfw_train_mean", mu_train)):
        tmpl = unit - mu
        per_fold = {f: {"g": [], "i": []} for f in range(10)}
        fta = 0
        for f, same, x, y in P:
            i, j = idx.get(x), idx.get(y)
            if i is None or j is None or not (ok[i] and ok[j]):
                fta += 1
                per_fold[f]["g" if same else "i"].append(None)
                continue
            per_fold[f]["g" if same else "i"].append(L.dist(tmpl[i], tmpl[j]))
        sweep = []
        for t in range(32):
            frr = [np.mean([(d is None) or d > t for d in per_fold[f]["g"]]) for f in range(10)]
            far = [np.mean([(d is not None) and d <= t for d in per_fold[f]["i"]]) for f in range(10)]
            sweep.append({"t": t, "frr": float(np.mean(frr)), "frr_sd": float(np.std(frr)),
                          "far": float(np.mean(far)), "far_sd": float(np.std(far))})
        eer = min(sweep, key=lambda s: abs(s["frr"] - s["far"]))
        g = np.array([d for f in range(10) for d in per_fold[f]["g"] if d is not None])
        im = np.array([d for f in range(10) for d in per_fold[f]["i"] if d is not None])
        out[label] = {
            "pairs_with_acquisition_failure": fta,
            "at_t11": next(s for s in sweep if s["t"] == 11),
            "eer": (eer["frr"] + eer["far"]) / 2, "eer_threshold": eer["t"],
            "p_mean": float(g.mean() / 63), "p_median": float(np.median(g) / 63),
            "p_q05": float(np.quantile(g, 0.05) / 63), "p_q95": float(np.quantile(g, 0.95) / 63),
            "impostor_mean_fraction": float(im.mean() / 63),
            "genuine_hist": np.bincount(g, minlength=64).tolist(),
            "impostor_hist": np.bincount(im, minlength=64).tolist(),
            "frr_binomial_t11": L.binom_sf(11, 63, g.mean() / 63),
            "sweep": sweep,
        }
        r = out[label]
        print(f"[{label}] t=11 FRR {r['at_t11']['frr']:.4f}+-{r['at_t11']['frr_sd']:.4f} FAR {r['at_t11']['far']:.5f} "
              f"EER {r['eer']:.4f}@{r['eer_threshold']} p {r['p_mean']:.4f} (q05 {r['p_q05']:.3f} q95 {r['p_q95']:.3f}) fta {fta}")
    print("SFace cosine", out["sface_cosine_accuracy"], "acquired", out["acquired"], "/", out["images"])
    json.dump(out, open(OUT, "w"), indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed"); e.add_argument("--start", type=int, default=0); e.add_argument("--end", type=int, default=0)
    sub.add_parser("analyse")
    a = ap.parse_args()
    {"embed": cmd_embed, "analyse": cmd_analyse}[a.cmd](a)
