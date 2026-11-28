"""
Measure p, the rate at which a face bit flips between two captures of the same person.

Section 6's feasibility condition is H2(p) < h. The entropy rate h needs a corpus and is
out of reach here, but p does not: it is a within-person quantity, and two captures of
one face measure it. Everything else in that analysis sweeps p over an assumed range;
this replaces the assumption for whichever faces are available.

TWO STEPS, AND THEY HAVE TO BE SEPARATE RUNS. Enrol once; probe later, repeatedly, over
hours and days. An enrolment and its probes taken in one sitting measure the camera's
noise floor: the 63 bits are chosen as the dimensions furthest from the sign boundary, so
nothing flips, and the run reports p = 0, which is not a re-capture rate and is not a
number to publish.

WHAT IT RECORDS. Enrolment writes the 63 kept positions and the 63 enrolled bits to
bench/results/, so a probe days later has something to compare against. That is
biometric-derived, and it is the same class of data the scheme itself puts in sigma_i
and treats as public helper data; it stays on this machine, under a gitignored path.
Probes record a flip count and nothing more. No image and no embedding is ever written.

HOW TO RUN IT, AND WHY THE PROTOCOL MATTERS. A real re-capture happens later, in other
light, with the head held differently. Ten frames grabbed back to back measure the
camera's noise floor, not that -- p will come out near zero and the number will be worse
than useless, because it will look like good news. So:

    * leave real time between the probes, minutes rather than seconds;
    * get up and sit back down between them;
    * change something each time -- move the lamp, face the window, take the glasses off;
    * if you can, run it again tomorrow and let the numbers pool.

The run prints how far apart the probes were, so a run that was too quick is visible
afterwards rather than silently averaged in.

    python eval/face_bits.py --subject S1 --enrol      # once, today
    python eval/face_bits.py --subject S1 --probes 2   # later today, elsewhere, other light
    python eval/face_bits.py --subject S1 --probes 2   # tomorrow
    python eval/face_bits.py --subject S1 --probes 1 --impostor   # someone else sits down
    python eval/face_bits.py --report                  # pool everything so far

DEPENDENCIES. numpy and opencv, nothing else. In particular not galois, numba or scipy:
a machine with a webcam is exactly the kind that has a half-built scientific stack, and
nothing here needs a BCH decoder. If opencv itself fails to import, that is the only
thing worth fixing to run this.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "core"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))

from common import RESULTS_DIR, bch_family  # noqa: E402
from config import FACE_BCH_K, FACE_BITS, FACE_ENROL_FRAMES, FACE_LOGIN_FRAMES  # noqa: E402

# How many flipped bits the configured code tolerates, worked out from its cyclotomic
# cosets rather than by building a decoder. Importing crypto_utils.face_code_capacity
# would pull in galois, and through it numba and scipy, which this script does not need
# and which are the likeliest thing to be broken on a machine that has a webcam.
CAPACITY = next(t for t, k in bch_family(FACE_BITS) if k == FACE_BCH_K)

STORE = os.path.join(RESULTS_DIR, "face_bits.json")


def enrol_path(subject):
    return os.path.join(RESULTS_DIR, f"face_enrol_{subject}.json")


def flips(enrolled, probe):
    """How many of the enrolled bits changed. The positions are fixed at enrolment."""
    positions = np.argsort(-np.abs(enrolled))[:FACE_BITS]
    return int(np.sum((enrolled[positions] > 0) != (probe[positions] > 0)))


def load():
    if os.path.exists(STORE):
        with open(STORE) as f:
            return json.load(f)
    return {"probes": []}


def save(data):
    with open(STORE, "w", newline="\n") as f:
        json.dump(data, f, indent=2)


def capture(n_frames, camera, simulate, seed, jitter=None):
    """
    A template from the camera, or a simulated one when there is no camera to hand.

    `seed` picks the identity and `jitter` the re-scan, so a simulated probe is the same
    face captured again rather than a different person. The simulated path exists to
    exercise the arithmetic; it says nothing about a real face, and report() says so.
    """
    if simulate:
        from biometric_sim import add_rescan_noise, generate_face_embedding

        emb = generate_face_embedding(seed)
        if jitter is None:
            return emb - np.mean(emb)
        return add_rescan_noise(emb, noise_std=0.02, seed=jitter) - np.mean(emb)
    import biometric_camera

    return biometric_camera.template(biometric_camera.capture_from_webcam(n_frames, camera))


def do_enrol(args):
    """Capture once and keep the positions and bits a later probe needs."""
    template = capture(FACE_ENROL_FRAMES, args.camera, args.simulate, args.seed)
    positions = np.argsort(-np.abs(template))[:FACE_BITS]
    bits = (template[positions] > 0).astype(int)
    with open(enrol_path(args.subject), "w", newline="\n") as f:
        json.dump(
            {
                "subject": args.subject,
                "at": time.time(),
                "positions": [int(i) for i in positions],
                "bits": [int(b) for b in bits],
                "simulated": bool(args.simulate),
            },
            f,
        )
    print(f"  enrolled {args.subject} on {FACE_BITS} bits -> {enrol_path(args.subject)}")
    print("\n  Now leave it. Come back in a few hours, and again tomorrow, and run")
    print("  the same command with --probes instead of --enrol. Probes taken minutes")
    print("  after this measure nothing.")


def do_probe(args):
    path = enrol_path(args.subject)
    if not os.path.exists(path):
        print(f"No enrolment for {args.subject}. Run with --enrol first, then come back later.")
        return
    with open(path) as f:
        enrolment = json.load(f)
    positions = np.array(enrolment["positions"])
    enrolled_bits = np.array(enrolment["bits"])
    age_h = (time.time() - enrolment["at"]) / 3600
    print(f"  enrolment for {args.subject} is {age_h:.1f} h old")
    if age_h < 0.5 and not args.simulate:
        print("  That is too recent to mean anything. Probe again in a few hours.")

    data = load()
    kind = "impostor" if args.impostor else "genuine"
    # Probes inside one run share a room, a lamp and a pose, so they drift the same way
    # and are one observation repeated, not several. The run id keeps them countable as
    # one occasion; what the measurement needs is more occasions, not more frames.
    occasion = f"{args.subject}-{int(time.time())}"
    for i in range(args.probes):
        who = "someone else" if args.impostor else "you"
        input(
            f"\nProbe {i + 1}/{args.probes} ({kind}). Change the light or the room, then "
            f"{who} sit down and press Enter: "
        )
        template = capture(
            FACE_LOGIN_FRAMES,
            args.camera,
            args.simulate,
            args.seed + (500 if args.impostor else 0),
            jitter=1000 + i,
        )
        n = int(np.sum((template[positions] > 0) != (enrolled_bits > 0)))
        data["probes"].append(
            {
                "subject": args.subject,
                "kind": kind,
                "flips": n,
                "bits": FACE_BITS,
                "hours_after_enrolment": round(age_h, 2),
                "occasion": occasion,
                "simulated": bool(args.simulate or enrolment["simulated"]),
            }
        )
        verdict = "within" if n <= CAPACITY else "beyond"
        print(
            f"  {n}/{FACE_BITS} bits changed  ({n / FACE_BITS:.3f})  -- {verdict} the "
            f"code's {CAPACITY}-bit budget, {age_h:.1f} h after enrolment"
        )
    save(data)
    print(f"\nWrote {STORE}")


def collect(args):
    if not args.simulate:
        import biometric_camera

        print("Loading the face models...")
        biometric_camera._load()  # the detector and recogniser only, not the decoder
    if args.enrol:
        input(
            f"\nEnrolment for {args.subject}. Look at the camera and press Enter "
            f"({FACE_ENROL_FRAMES} frames): "
        )
        do_enrol(args)
    else:
        do_probe(args)


def report():
    data = load()
    rows = data["probes"]
    if not rows:
        print("Nothing recorded yet. Run a capture first.")
        return
    real = [r for r in rows if not r["simulated"]]
    if real:
        rows = real
    else:
        print("WARNING: only simulated probes recorded. These measure nothing about a face.\n")

    gen = [r for r in rows if r["kind"] == "genuine"]
    imp = [r for r in rows if r["kind"] == "impostor"]
    subjects = sorted({r["subject"] for r in rows})
    t = CAPACITY

    # Records written before the run id existed group by subject and elapsed time, which
    # is the same for every probe of one run.
    occasions = {r.get("occasion") or f"{r['subject']}-{r.get('hours_after_enrolment')}" for r in gen}
    print(
        f"{len(gen)} genuine probes over {len(occasions)} occasion(s) and "
        f"{len(subjects)} subject(s), {len(imp)} impostor"
    )
    if gen:
        fl = [r["flips"] for r in gen]
        p = sum(fl) / (len(fl) * FACE_BITS)
        gaps = [r.get("hours_after_enrolment", r.get("seconds_after_enrolment", 0) / 3600) for r in gen]
        print(f"\n  flips per probe: {sorted(fl)}")
        print(f"  measured p = {p:.4f}   ({sum(fl)} flips over {len(fl)} x {FACE_BITS} bits)")
        if len(occasions) < 3:
            print(
                f"  Only {len(occasions)} occasion(s). Probes in one run share their "
                f"conditions and drift\n  together, so this is close to a single "
                f"observation. Report it as preliminary."
            )
        print(f"  probes taken {min(gaps):.1f} to {max(gaps):.1f} hours after enrolment")
        if max(gaps) < 0.5:
            print(
                "  WARNING: every probe was within half an hour of enrolment. This is the "
                "camera's\n           noise floor, not a re-capture rate. Do not publish it."
            )
        elif max(gaps) < 20:
            print(
                "  Note: no probe is a day old yet. Lighting changes across days are the "
                "bulk of\n        real drift, so treat this as a lower bound on p."
            )
        rejected = sum(1 for f in fl if f > t)
        print(f"  false rejects at the configured t = {t}: {rejected}/{len(fl)}")
        h2 = -p * math.log2(p) - (1 - p) * math.log2(1 - p) if 0 < p < 1 else 0.0
        print(f"\n  H2(p) = {h2:.3f}, so Section 6's condition needs h > {h2:.3f}")
        print("  (bench/key_entropy.py measures h on a synthetic population; a real h needs a corpus)")
    if imp:
        fl = [r["flips"] for r in imp]
        print(
            f"\n  impostor flips: {sorted(fl)}  (expect near {FACE_BITS // 2}; "
            f"{sum(1 for f in fl if f <= t)}/{len(fl)} would have been accepted)"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="S1", help="an anonymous label, not a name")
    ap.add_argument("--enrol", action="store_true", help="capture the enrolment, once")
    ap.add_argument("--probes", type=int, default=2)
    ap.add_argument("--impostor", action="store_true", help="the probes are a different person")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--report", action="store_true", help="pool everything recorded so far")
    ap.add_argument("--simulate", action="store_true", help="no camera; for testing the script")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if args.report:
        report()
    else:
        collect(args)
        if not args.enrol:
            print()
            report()


if __name__ == "__main__":
    main()
