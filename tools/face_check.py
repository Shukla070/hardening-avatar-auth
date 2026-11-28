"""
Webcam self-check for the real face biometrics.

Enrols your face (5 frames, like registration), then runs a few login attempts
(3 frames each, like login) and shows how many of the 63 enrolled bits changed.
The fuzzy extractor accepts up to 11. Ask someone else to sit in front of the
camera for an attempt to see an impostor: typically 20-40 bits change.

Nothing is saved or sent anywhere.

Usage: python tools/face_check.py [--attempts 5] [--camera 0]
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "core"))

import biometric_camera

from config import FACE_BITS, FACE_ENROL_FRAMES, FACE_LOGIN_FRAMES
from crypto_utils import face_code_capacity


def bits_changed(enrolled, probe):
    positions = np.argsort(-np.abs(enrolled))[:FACE_BITS]
    return int(np.sum((enrolled[positions] > 0) != (probe[positions] > 0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--attempts", type=int, default=5)
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    args = ap.parse_args()

    print("Loading the face models...")
    biometric_camera.warm_up()
    t = face_code_capacity()

    input(f"\nEnrolment: look at the camera and press Enter ({FACE_ENROL_FRAMES} frames)...")
    enrolled = biometric_camera.template(biometric_camera.capture_from_webcam(FACE_ENROL_FRAMES, args.camera))
    print("Enrolled.")

    for i in range(1, args.attempts + 1):
        input(f"\nAttempt {i}/{args.attempts}: press Enter to scan ({FACE_LOGIN_FRAMES} frames)...")
        start = time.time()
        try:
            probe = biometric_camera.template(
                biometric_camera.capture_from_webcam(FACE_LOGIN_FRAMES, args.camera)
            )
        except biometric_camera.NoFaceError as e:
            print(f"  {e}")
            continue
        changed = bits_changed(enrolled, probe)
        verdict = "ACCEPTED" if changed <= t else "REJECTED"
        took = time.time() - start
        print(f"  {changed:2d} of {FACE_BITS} bits changed (limit {t}) -> {verdict}   [{took:.1f}s]")
