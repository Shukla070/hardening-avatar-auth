"""
Fuzzy Extractor calibration: false reject / false accept rates.

Sweeps the simulated re-scan noise against Reed-Solomon strength and reports
  FRR -- genuine re-scan fails to reproduce r_i
  FAR -- a different face reproduces someone else's r_i
Error rates are computed from the byte distance between quantized templates
(RS corrects any pattern of <= nsym/2 byte errors), and the current FE
configuration is additionally checked end-to-end through Gen/Rep.

Usage: python eval/biometric_roc.py [--faces N]
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "core"))

from biometric_sim import (
    RESCAN_NOISE_STD,
    add_rescan_noise,
    compute_byte_distance,
    generate_face_embedding,
    quantize_embedding,
)
from crypto_utils import FE_ECC_SYMBOLS, FE_T, Gen_BIO, Rep_BIO

NOISE_LEVELS = [0.010, 0.015, 0.018, 0.020, 0.025, 0.030]
ECC_OPTIONS = [16, 20, 24]
IMPOSTOR_OFFSET = 10**6


def end_to_end(n_faces):
    """Runs the real Gen/Rep at the configured noise level."""
    false_rejects = false_accepts = 0
    for i in range(n_faces):
        emb = generate_face_embedding(i)
        r_i, sigma_i = Gen_BIO(quantize_embedding(emb))
        try:
            ok = Rep_BIO(quantize_embedding(add_rescan_noise(emb)), sigma_i) == r_i
        except ValueError:
            ok = False
        false_rejects += not ok
        try:
            false_accepts += (
                Rep_BIO(quantize_embedding(generate_face_embedding(i + IMPOSTOR_OFFSET)), sigma_i) == r_i
            )
        except ValueError:
            pass
    return false_rejects / n_faces, false_accepts / n_faces


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--faces", type=int, default=3000)
    args = parser.parse_args()
    n = args.faces

    genuine = {s: [] for s in NOISE_LEVELS}
    impostor = []
    for i in range(n):
        emb = generate_face_embedding(i)
        enrolled = quantize_embedding(emb)
        for s in NOISE_LEVELS:
            genuine[s].append(compute_byte_distance(enrolled, quantize_embedding(add_rescan_noise(emb, s))))
        impostor.append(
            compute_byte_distance(enrolled, quantize_embedding(generate_face_embedding(i + IMPOSTOR_OFFSET)))
        )
    impostor = np.array(impostor)

    print(f"Faces: {n}")
    print(f"Impostor byte distance: min {impostor.min()}, mean {impostor.mean():.1f}\n")
    header = " | ".join(f"FRR ecc={e:<2} (t={e // 2:<2}, key {8 * (32 - e)} bit)" for e in ECC_OPTIONS)
    print(f"{'noise std':<10}| mean err | {header}")
    for s in NOISE_LEVELS:
        d = np.array(genuine[s])
        cells = " | ".join(f"{np.mean(d > e // 2):>30.4f}" for e in ECC_OPTIONS)
        marker = "  <- current" if s == RESCAN_NOISE_STD else ""
        print(f"{s:<10.3f}| {d.mean():>8.2f} | {cells}{marker}")
    print(
        f"{'FAR':<10}| {'':>8} | " + " | ".join(f"{np.mean(impostor <= e // 2):>30.4f}" for e in ECC_OPTIONS)
    )

    frr, far = end_to_end(min(n, 1000))
    print(
        f"\nEnd-to-end Gen/Rep at current config (ecc={FE_ECC_SYMBOLS}, t={FE_T}, noise={RESCAN_NOISE_STD}):"
        f" FRR {frr:.4f}, FAR {far:.4f}"
    )
