"""
What the first-image commitment actually tolerates (paper Section IV-B, IV-D).

Registration stores FI_i = h(Img_i || x3), where Img_i is the appearance of the avatar as
rendered in the registration session, and avatar-to-avatar authentication (D3/D4, MS5/MS6)
accepts a counterpart only if the image captured in the scene hashes to the same FI_i. The
paper rests its deepfake resistance on that check.

Because FI_i is a hash, the check has no tolerance at all: Img_i must be reproduced byte
for byte. Whether that is a strong defence or a brittle one is decided entirely by how
finely the appearance is quantised before hashing, and the quantiser is a free parameter the
paper does not discuss. It sets two rates at once, in opposite directions:

  forgery acceptance   an adversary who reconstructs the avatar's continuous parameters to
                       within one quantisation step produces the same Img_i and passes;
  render rejection     a legitimate re-render that lands one step away on any parameter
                       produces a different Img_i and fails, permanently, since FI_i was
                       fixed at registration.

The adversary modelled here is the strongest realistic one: it reproduces every discrete
feature exactly -- colours, accessory choice -- because those are plainly visible in the
scene, and is left only with relative error on the continuous parameters. The legitimate
client is modelled with the same kind of error at the magnitudes a different renderer
version, a different level of detail, or plain floating-point non-determinism produce.

Sweeping the quantiser gives the trade-off curve, and locates the implementation's current
setting (Q_LEVELS = 65535, 16 bits per continuous feature) on it.

Usage: python bench/avatar_commitment.py [--trials 2000]
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "core"))

import avatar_sim
from avatar_sim import AvatarConfig, capture_appearance
from common import machine_info, save_json
from crypto_utils import h

# Quantiser resolutions to sweep: bits per continuous feature.
Q_BITS = [6, 8, 10, 12, 14, 16]

# Relative error on the continuous parameters, for both the adversary and a re-render.
ERRORS = [1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]


def perturb_continuous(config, rel_error, rng):
    """
    The avatar as an adversary reconstructs it, or as a second renderer produces it:
    every continuous parameter carries relative Gaussian error, every discrete feature
    (colour bytes, accessory catalogue entry) is exact.
    """
    d = json.loads(json.dumps(config.to_dict()))
    for group in ("geometry", "shading"):
        for k in d[group]:
            d[group][k] *= 1 + rng.normal(0, rel_error)
    for a in d["accessories"]:
        a["offset"] = [v * (1 + rng.normal(0, rel_error)) for v in a["offset"]]
    return AvatarConfig.from_dict(d)


def match_rate(q_bits, rel_error, trials, seed):
    """Fraction of perturbed avatars whose Img_i -- and so whose FI_i -- is identical."""
    rng = np.random.default_rng(seed)
    original_levels = avatar_sim.Q_LEVELS
    avatar_sim.Q_LEVELS = 2**q_bits - 1
    try:
        matches = 0
        x3 = b"\x00" * 20
        for i in range(trials):
            config = AvatarConfig.from_seed(10_000 + i)
            genuine = capture_appearance(config)
            probe = capture_appearance(perturb_continuous(config, rel_error, rng))
            # the check the protocol performs, not just a byte comparison
            if h(probe, x3) == h(genuine, x3):
                matches += 1
        return matches / trials
    finally:
        avatar_sim.Q_LEVELS = original_levels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=2000)
    args = ap.parse_args()

    configured_bits = int(round(np.log2(avatar_sim.Q_LEVELS + 1)))
    print(f"Configured quantiser: Q_LEVELS = {avatar_sim.Q_LEVELS} ({configured_bits} bits per feature)")
    print("\nFraction of perturbed avatars that still satisfy FI_i = h(Img_i || x3)")
    print("  (read down a column for an adversary's reconstruction precision;")
    print("   read it as a legitimate re-render's drift for the same numbers)")
    header = "  ".join(f"{e:>8.0e}" for e in ERRORS)
    print(f"\n  {'bits':>4}  {header}")

    grid = {}
    for bits in Q_BITS:
        cells = []
        for err in ERRORS:
            rate = match_rate(bits, err, args.trials, seed=bits * 1000 + int(-np.log10(err) * 10))
            grid[(bits, err)] = rate
            cells.append(f"{rate:>8.3f}")
        mark = "  <- configured" if bits == configured_bits else ""
        print(f"  {bits:>4}  {'  '.join(cells)}{mark}")

    print("\nReading the configured setting:")
    row = {e: grid[(configured_bits, e)] for e in ERRORS}
    passes = [e for e, r in row.items() if r >= 0.5]
    fails = [e for e, r in row.items() if r <= 0.01]
    if passes:
        print(
            f"  an adversary reconstructing to {max(passes):.0e} relative error or better is "
            f"accepted at least half the time"
        )
    if fails:
        print(f"  drift of {min(fails):.0e} or more makes the check fail essentially always")
    print(
        "  the same number is the tolerance a legitimate re-render gets, so the figure above is\n"
        "  not a security margin but a choice between forgery acceptance and permanent lockout."
    )

    print("\nWhat the quantiser costs in either direction")
    for bits in Q_BITS:
        forge = grid[(bits, 1e-4)]
        render = 1 - grid[(bits, 1e-3)]
        print(
            f"  {bits:>2} bits:  adversary at 1e-4 accepted {forge:>6.1%}   "
            f"legitimate re-render at 1e-3 rejected {render:>6.1%}"
        )

    # Is there any resolution that is both? The two requirements are read off one column
    # each, and a single hash offers only one knob to satisfy both.
    adv_target, render_target = 1e-4, 1e-3
    workable = [
        bits
        for bits in Q_BITS
        if grid[(bits, adv_target)] < 0.01 and (1 - grid[(bits, render_target)]) < 0.05
    ]
    print(
        f"\n  Resolutions that both reject an adversary at {adv_target:.0e} (<1% accepted) and\n"
        f"  accept a re-render at {render_target:.0e} (<5% rejected): "
        f"{workable if workable else 'none'}"
    )
    print(
        "  Forgery resistance and render robustness are the same parameter here, because the\n"
        "  check is one hash. Giving the appearance the error-tolerant encoding the scheme\n"
        "  already gives the biometric would separate them."
    )

    out = save_json(
        "avatar_commitment.json",
        {
            "machine": machine_info(),
            "trials": args.trials,
            "configured_q_levels": avatar_sim.Q_LEVELS,
            "configured_bits": configured_bits,
            "q_bits": Q_BITS,
            "errors": ERRORS,
            "workable_resolutions": workable,
            "match_rate": [
                {"bits": bits, "rel_error": err, "rate": grid[(bits, err)]}
                for bits in Q_BITS
                for err in ERRORS
            ],
        },
    )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
