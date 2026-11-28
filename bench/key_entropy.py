"""
What lb is, and why the biometric bit budget decides it.

Theorem 1 bounds the adversary's advantage with a term q_s / (2^(lb-1) |D|), and defines
lb as "the bit length of the biometric key r_i". Length is not entropy, and the gap
between the two is the whole of this finding.

lb is load-bearing. The device stores

    HRID_i = RID_i xor h(ID_i || PW_i || r_i)
    HD1    = D1    xor h(ID_i || PW_i || r_i)
    UG_i   = h(RID_i || D1 || PW_i || r_i || avt_i)

so an adversary reading the device off-line guesses (PW_i, r_i), derives RID_i and D1 from
the first two and checks the guess against the third, at two hashes a candidate. The work
is 2^lb |D| and nothing else.

A face modality has to be handled by a fuzzy commitment over bits -- two captures of one
face differ in every dimension, so a byte-level code does not apply. Writing w for the n
quantised bits, c = Enc(m) for a codeword of a random k-bit message and s = w xor c for
the public helper data, the standard bound for a code-offset sketch (Dodis et al.) is

    H~_inf(w | s)  >=  H_inf(w) - (n - k)

because s pins down the n - k syndrome bits of w. Note the direction: that is a
guarantee, not a ceiling. It is nonetheless the quantity a proof has to use, since a
security argument can only rest on entropy it can bound, and Theorem 1's lb is exactly
such a quantity. So the *provable* value of lb for this construction is

    lb_provable  =  H_inf(w) - (n - k),     and it cannot exceed k,

the second because s confines w to a coset of size 2^k. Write h = H_inf(w)/n for the
per-bit min-entropy of the biometric bits and p for the probability that a bit flips
between enrolment and a later capture. A positive provable lb needs a code rate
R = k/n above 1 - h, while correcting errors at rate p needs R below 1 - H2(p). So

    a code-offset construction has a provable positive lb only if H2(p) < h,

and when it does, the most it can prove is about n(h - H2(p)) bits. lb is therefore set
by the modality's bit budget n, not by any choice inside the protocol -- and n = 63, the
length this implementation inherited from its BCH code, is far too short.

None of this says a real face yields no usable key; it says a code-offset construction at
these parameters cannot prove that it does. Keller, Osadchy and Dunkelman come at the same
gap from the other side and empirically unlock 96% of accounts in a fuzzy-commitment
system over deep face embeddings, which suggests the provable figures below are, if
anything, generous.

This script enumerates the primitive binary BCH codes at each length from their cyclotomic
cosets (checked against the galois decoder at n = 63), picks the best code for a target
false-reject rate, and reports the resulting lb. It also measures h on the face pipeline,
verifies on the real decoder that Rep returns the enrolled bits exactly, and converts lb
into off-line guessing time.

Usage: python bench/key_entropy.py [--trials 400] [--faces 3000]
"""

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "core"))

import galois

from biometric_sim import generate_face_embedding
from common import RESULTS_DIR, bch_family, machine_info, save_json
from config import FACE_BCH_K, FACE_BITS
from crypto_utils import FE_K, h

CODE_LENGTHS = [63, 127, 255, 511]
FLIP_RATES = [0.05, 0.10, 0.15]
TARGET_FRR = 1e-3
PASSWORD_DICTS = {"10^6": 10**6, "10^8": 10**8}

# A candidate (PW_i, r_i) is checked with two hashes; 10^9 SHA-256/s is one commodity GPU.
HASHES_PER_CANDIDATE = 2
HASH_RATE = 10**9


def measured_flip_rate():
    """
    p from eval/face_bits.py, if real captures have been recorded.

    Until then the sweep runs on an assumed range, which the paper has to say. Once a
    face has actually been captured twice, the measured rate joins the sweep and is
    marked as the operating point.
    """
    path = os.path.join(RESULTS_DIR, "face_bits.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = [r for r in json.load(f)["probes"] if r["kind"] == "genuine" and not r["simulated"]]
    if not rows:
        return None
    p_hat = sum(r["flips"] for r in rows) / sum(r["bits"] for r in rows)
    return {
        "p": p_hat,
        "probes": len(rows),
        "subjects": len({r["subject"] for r in rows}),
        "occasions": len(
            {r.get("occasion") or f"{r['subject']}-{r.get('hours_after_enrolment')}" for r in rows}
        ),
        "max_hours_after_enrolment": max(r.get("hours_after_enrolment", 0) for r in rows),
    }


def human_time(seconds):
    for unit, size in (("y", 31557600), ("d", 86400), ("h", 3600), ("min", 60)):
        if seconds >= size:
            return f"{seconds / size:.3g} {unit}"
    return f"{seconds:.3g} s"


def h2(p):
    """Binary entropy, in bits."""
    if p <= 0 or p >= 1:
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def frr_exact(n, t, p):
    """P(more than t of n bits flip), for independent flips: the false reject rate."""
    return sum(math.comb(n, e) * p**e * (1 - p) ** (n - e) for e in range(t + 1, n + 1))


def best_code(n, p, target_frr):
    """The highest-rate BCH code of length n that keeps the false reject rate under target."""
    usable = [(t, k) for t, k in bch_family(n) if frr_exact(n, t, p) <= target_frr]
    if not usable:
        return None
    t, k = max(usable, key=lambda tk: tk[1])
    return {"n": n, "t": t, "k": k, "rate": k / n, "frr": frr_exact(n, t, p)}


def lb_of(code, per_bit_entropy):
    """
    The provable key entropy, in bits, and the ceiling it cannot pass.

      sketch  H_inf(w) - (n - k): what a code-offset sketch guarantees is left, and so
              the largest lb a proof may assume
      code    k: the true ceiling, since the helper data confines w to a coset of 2^k
    """
    n, k = code["n"], code["k"]
    sketch = n * per_bit_entropy - (n - k)
    return {
        "lb_sketch": max(0.0, sketch),
        "lb_code_dimension": k,
        "lb": max(0.0, min(sketch, k)),
    }


def bit_min_entropy(n_faces, n_bits):
    """
    Per-bit min-entropy of the sign bits the extractor keeps, over a population of
    embeddings, and its sum.

    The sum is exact only if the bits are independent. Embedding dimensions are not, so
    the real joint figure is lower; the population here is biometric_sim's synthetic
    embeddings, so this demonstrates the measurement rather than fixing a value for a
    deployment.
    """
    rows = []
    for i in range(n_faces):
        emb = generate_face_embedding(i)
        template = emb - np.mean(emb)
        positions = np.argsort(-np.abs(template))[:n_bits]
        rows.append((template[positions] > 0).astype(np.uint8))
    bits = np.array(rows)
    p1 = bits.mean(axis=0)
    per_bit = -np.log2(np.maximum(np.maximum(p1, 1 - p1), 1e-12))
    return {
        "faces": n_faces,
        "bits_kept": n_bits,
        "per_bit_min_entropy": float(per_bit.mean()),
        "sum_bits": float(per_bit.sum()),
        "distinct_patterns": len({row.tobytes() for row in bits}),
        "caveat": "synthetic population, independence assumed; both make this an over-estimate",
    }


def verify_derivations(k, trials):
    """
    On the real decoder: h(c) takes at most 2^k values, and Rep returns the enrolled bits
    exactly, so a key derived from those is capped by the biometric rather than by k.
    """
    code = galois.BCH(FACE_BITS, k)
    GF = code.field
    rng = np.random.default_rng(20261009)
    codeword_keys, bit_keys, reproduced = set(), set(), 0
    for _ in range(trials):
        bits = GF(rng.integers(0, 2, FACE_BITS, dtype=np.uint8))
        m = GF(rng.integers(0, 2, k, dtype=np.uint8))
        c = code.encode(m)
        sketch = bits + c
        noisy = np.array(bits).copy()
        noisy[rng.choice(FACE_BITS, int(code.t), replace=False)] ^= 1
        m_rec, n_err = code.decode(GF(noisy) + sketch, errors=True)
        if n_err < 0:
            continue
        c_rec = code.encode(m_rec)
        bits_rec = sketch + c_rec
        codeword_keys.add(h(np.packbits(np.asarray(c_rec)).tobytes()))
        bit_keys.add(h(np.packbits(np.asarray(bits_rec)).tobytes()))
        reproduced += int(np.array_equal(np.asarray(bits_rec), np.asarray(bits)))
    return {
        "trials": trials,
        "distinct_codeword_keys": len(codeword_keys),
        "distinct_bit_keys": len(bit_keys),
        "enrolled_bits_reproduced": reproduced,
    }


def sensitivity(code, h_values):
    """
    lb of one code as the biometric's per-bit min-entropy varies.

    h is the quantity hardest to pin down without a face corpus, and the one a reviewer
    will question, so the dependence is reported rather than a single number. The sketch
    bound vanishes at h = 1 - k/n, which is a property of the code alone.
    """
    n, k = code["n"], code["k"]
    return {
        "h_zero": 1 - k / n,
        "rows": [{"h": hv, "lb": max(0.0, min(n * hv - (n - k), k))} for hv in h_values],
    }


def guessing(lb, size):
    total = 2**lb * size
    return {
        "lb": lb,
        "dict": size,
        "log2_space": math.log2(total),
        "seconds": total * HASHES_PER_CANDIDATE / HASH_RATE,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--faces", type=int, default=3000)
    args = ap.parse_args()

    assert sorted(bch_family(63)) == sorted(
        (int(galois.BCH(63, k).t), k) for k in (1, 7, 10, 16, 18, 24, 30, 36, 39, 45, 51, 57)
    ), "BCH enumeration must agree with the decoder"

    ent = bit_min_entropy(args.faces, FACE_BITS)
    hbit = ent["per_bit_min_entropy"]
    measured = measured_flip_rate()
    p_measured = round(measured["p"], 4) if measured else None
    if p_measured is None:
        rates = list(FLIP_RATES)
    else:
        # an assumed rate that close to the measured one draws the same curve and the
        # same table row, so the measurement replaces it rather than sitting beside it
        rates = sorted({r for r in FLIP_RATES if abs(r - p_measured) > 0.02} | {p_measured})
    if measured:
        print(
            f"Measured bit flip rate from eval/face_bits.py: p = {measured['p']:.4f}, "
            f"over {measured['probes']} probes on {measured['occasions']} occasion(s), "
            f"{measured['subjects']} subject(s), up to "
            f"{measured['max_hours_after_enrolment']:.1f} h after enrolment"
        )
        if measured["occasions"] < 3 or measured["subjects"] < 2:
            print(
                "  Preliminary: too few occasions or subjects to be a corpus figure. It "
                "is still a measurement\n  where the sweep otherwise assumes a range, "
                "and a lower bound at that."
            )
    else:
        print(
            "No real captures recorded yet (eval/face_bits.py); p is swept over an "
            "assumed range,\nwhich the paper has to say."
        )
    print(f"Per-bit min-entropy of the {FACE_BITS} kept bits, over {args.faces} embeddings: h = {hbit:.3f}")
    print(f"  ({ent['distinct_patterns']} distinct patterns; {ent['caveat']})")

    print(f"\nFeasibility: a provable positive lb needs H2(p) < h = {hbit:.3f}")
    for p in rates:
        ok = "provable" if h2(p) < hbit else "NOTHING PROVABLE at any code length"
        tag = " (measured)" if p == p_measured else ""
        print(
            f"  p = {p:.3f}{tag}:  H2(p) = {h2(p):.3f}   {ok}"
            + (f", asymptotic yield {hbit - h2(p):.3f} bits per biometric bit" if h2(p) < hbit else "")
        )

    configured_t = int(galois.BCH(FACE_BITS, FACE_BCH_K).t)
    print(f"\nBest BCH code at each length, for a false reject rate under {TARGET_FRR:g}")
    print(
        f"  {'p':>6} {'n':>5} {'t':>4} {'k':>5} {'rate':>6} {'FRR':>9} "
        f"{'lb sketch':>10} {'lb (k)':>7} {'lb':>6} {'asympt.':>8}"
    )
    grid = []
    for p in rates:
        for n in CODE_LENGTHS:
            code = best_code(n, p, TARGET_FRR)
            if code is None:
                print(f"  {p:>5.2f} {n:>5}    --     --      --        --  no code meets the target")
                continue
            bounds = lb_of(code, hbit)
            row = {**code, **bounds, "p": p, "measured": p == p_measured,
                   "asymptotic": max(0.0, n * (hbit - h2(p)))}
            grid.append(row)
            if n == FACE_BITS and code["k"] != FACE_BCH_K:
                # the configured code at the same p, for a like-for-like reading
                cfg = {"n": FACE_BITS, "k": FACE_BCH_K, "t": configured_t}
                grid.append(
                    {
                        **cfg,
                        "rate": FACE_BCH_K / FACE_BITS,
                        "frr": frr_exact(FACE_BITS, configured_t, p),
                        **lb_of(cfg, hbit),
                        "p": p,
                        "measured": p == p_measured,
                        "asymptotic": max(0.0, FACE_BITS * (hbit - h2(p))),
                        "configured": True,
                    }
                )
            mark = "  <- configured" if (n == FACE_BITS and code["k"] == FACE_BCH_K) else ""
            print(
                f"  {p:>6.3f} {n:>5} {code['t']:>4} {code['k']:>5} {code['rate']:>6.3f} "
                f"{code['frr']:>9.1e} {bounds['lb_sketch']:>10.1f} "
                f"{bounds['lb_code_dimension']:>7} {bounds['lb']:>6.1f} "
                f"{row['asymptotic']:>8.1f}{mark}"
            )

    configured = {"n": FACE_BITS, "k": FACE_BCH_K, "t": int(galois.BCH(FACE_BITS, FACE_BCH_K).t)}
    configured["rate"] = configured["k"] / configured["n"]
    configured.update(lb_of(configured, hbit))
    for p in rates:
        configured[f"frr_p{p}"] = frr_exact(FACE_BITS, configured["t"], p)
    print(f"\nAs configured: BCH({FACE_BITS}, {FACE_BCH_K}), corrects t = {configured['t']}")
    print(
        f"  the sketch leaves {configured['lb_sketch']:.1f} bits, the code dimension caps at "
        f"{configured['lb_code_dimension']}, so lb = {configured['lb']:.1f}"
    )
    print(f"  Reed-Solomon path (simulated biometric): FE_K = {FE_K} bytes, lb capped at {FE_K * 8} bits")

    sens = sensitivity(configured, [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6])
    print("\nHow lb of the configured code depends on h, the quantity a face corpus would fix")
    print("  " + "  ".join(f"h={r['h']:.2f}" for r in sens["rows"]))
    print("  " + "  ".join(f"{r['lb']:>6.1f}" for r in sens["rows"]))
    print(
        f"  The sketch discloses n - k = {configured['n'] - configured['k']} of the "
        f"{configured['n']} bits, so this code extracts nothing at all once"
    )
    print(
        f"  the face bits carry less than h = {sens['h_zero']:.3f} bits of min-entropy each. "
        f"The synthetic\n  population above gives h = {hbit:.2f}, the most favourable value "
        f"there is; a real corpus can only\n  lower it, which lowers lb with it."
    )

    print("\nOff-line guessing of the device's stored (HRID_i, HD1, UG_i)")
    print(f"  {'lb':>5} {'|D|':>6} {'search space':>14} {'at 10^9 h/s':>14}")
    guesses = []
    lb_points = sorted({round(configured["lb"]), 16, 32, 64, 128})
    for name, size in PASSWORD_DICTS.items():
        for lb in lb_points:
            g = guessing(lb, size)
            g["dict_name"] = name
            guesses.append(g)
            space = f"2^{g['log2_space']:.1f}"
            print(f"  {lb:>5} {name:>6} {space:>14} {human_time(g['seconds']):>14}")

    ver = verify_derivations(FACE_BCH_K, args.trials)
    print(
        f"\nOn the real BCH({FACE_BITS}, {FACE_BCH_K}) decoder, {ver['trials']} enrolments at the "
        f"full t-bit flip budget"
    )
    print(f"  r_i = h(c):            {ver['distinct_codeword_keys']} distinct keys, space 2^{FACE_BCH_K}")
    print(
        f"  r_i = h(w || salt):    {ver['distinct_bit_keys']} distinct keys, and the enrolled bits "
        f"came back exactly in {ver['enrolled_bits_reproduced']}/{ver['trials']} cases"
    )

    out = save_json(
        "key_entropy.json",
        {
            "machine": machine_info(),
            "face_bits": FACE_BITS,
            "configured": configured,
            "rs_lb_bits": FE_K * 8,
            "target_frr": TARGET_FRR,
            "flip_rates": rates,
            "measured_flip_rate": measured,
            "code_lengths": CODE_LENGTHS,
            "per_bit_min_entropy": hbit,
            "bit_entropy": ent,
            "grid": grid,
            "sensitivity": sens,
            "verification": ver,
            "offline_guessing": guesses,
        },
    )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
