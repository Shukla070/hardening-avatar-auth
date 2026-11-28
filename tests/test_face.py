"""Real-biometrics path: the face fuzzy extractor, and the camera pipeline when its models are present."""

import numpy as np
import pytest

pytest.importorskip("galois")

from config import FACE_BITS
from crypto_utils import (
    FACE_MAGIC,
    FACE_SALT_LEN,
    Gen_FACE,
    Rep_FACE,
    face_code_capacity,
    is_face_helper,
)


def _flip(template, sigma, n):
    """Flips the sign of the first n enrolled dimensions (n bit errors)."""
    start = len(FACE_MAGIC) + FACE_SALT_LEN
    positions = np.frombuffer(sigma[start : start + FACE_BITS], dtype=np.uint8)
    probe = template.copy()
    probe[positions[:n]] *= -1
    return probe


def test_same_face_reproduces_key():
    t = np.random.default_rng(1).normal(size=128)
    r, sigma = Gen_FACE(t)
    assert is_face_helper(sigma)
    assert Rep_FACE(t, sigma) == r


def test_up_to_t_bit_errors_are_corrected():
    t = np.random.default_rng(2).normal(size=128)
    r, sigma = Gen_FACE(t)
    capacity = face_code_capacity()
    assert Rep_FACE(_flip(t, sigma, capacity), sigma) == r
    with pytest.raises(ValueError):
        Rep_FACE(_flip(t, sigma, capacity + 1), sigma)


def test_different_face_is_rejected():
    rng = np.random.default_rng(3)
    _, sigma = Gen_FACE(rng.normal(size=128))
    with pytest.raises(ValueError):
        Rep_FACE(rng.normal(size=128), sigma)


def test_enrolment_is_randomised():
    t = np.random.default_rng(4).normal(size=128)
    (r1, s1), (r2, s2) = Gen_FACE(t), Gen_FACE(t)
    assert r1 != r2 and s1 != s2


def test_camera_pipeline_rejects_a_frame_without_a_face():
    pytest.importorskip("cv2")
    import biometric_camera

    if not biometric_camera.models_present():
        pytest.skip("face models not downloaded (they download on first camera run)")
    with pytest.raises(biometric_camera.NoFaceError):
        biometric_camera.template([np.zeros((240, 320, 3), dtype=np.uint8)])
