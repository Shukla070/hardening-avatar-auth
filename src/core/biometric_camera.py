"""
Real face biometrics from a camera (replaces biometric_sim.py when enabled).

Pipeline, all on the user's own device (the server never sees an image):

    camera frame -> YuNet face detector -> align the face (eyes, nose, mouth)
                 -> SFace recognition model -> 128-number embedding
                 -> average several frames, subtract the population average
                 -> template for the face fuzzy extractor (crypto_utils.Gen_FACE / Rep_FACE)

Both models come from OpenCV's model zoo and are downloaded once into models/
(ensure_models). Frames are BGR images as OpenCV uses them; the web demo sends
JPEGs from the browser, decoded with decode_jpeg.
"""

import json
import os
import threading
import urllib.request

import numpy as np

from config import MODELS_DIR

MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
        "face_detection_yunet_2023mar.onnx"
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
        "face_recognition_sface_2021dec.onnx"
    ),
}
DETECTOR_FILE, RECOGNIZER_FILE = MODELS
MIN_DETECTION_SCORE = 0.8

with open(os.path.join(os.path.dirname(__file__), "face_population_mean.json"), encoding="utf-8") as _f:
    _POPULATION_MEAN = np.array(json.load(_f)["mean"])
_lock = threading.Lock()  # OpenCV DNN objects are not safe to share across threads
_detector = None
_recognizer = None


class NoFaceError(ValueError):
    """No usable face was found in the frame."""


def ensure_models(verbose=True):
    """Downloads the two OpenCV models into MODELS_DIR if they are missing."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    for name, url in MODELS.items():
        path = os.path.join(MODELS_DIR, name)
        if os.path.exists(path) and os.path.getsize(path) > 100_000:
            continue
        if verbose:
            print(f"[models] downloading {name} from the OpenCV model zoo ...")
        tmp = path + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    return MODELS_DIR


def models_present():
    return all(os.path.exists(os.path.join(MODELS_DIR, name)) for name in MODELS)


def _load():
    global _detector, _recognizer
    if _detector is None:
        import cv2

        ensure_models()
        _detector = cv2.FaceDetectorYN.create(
            os.path.join(MODELS_DIR, DETECTOR_FILE), "", (320, 320), MIN_DETECTION_SCORE
        )
        _recognizer = cv2.FaceRecognizerSF.create(os.path.join(MODELS_DIR, RECOGNIZER_FILE), "")
    return _detector, _recognizer


def detect(frame):
    """
    Finds the largest face in a BGR frame.

    Returns:
        The YuNet detection row (box, 5 landmarks, score).
    Raises:
        NoFaceError if there is no face.
    """
    with _lock:
        detector, _ = _load()
        detector.setInputSize((frame.shape[1], frame.shape[0]))
        _, faces = detector.detect(frame)
    if faces is None or len(faces) == 0:
        raise NoFaceError("No face found — look at the camera, with your face well lit")
    return max(faces, key=lambda f: f[2] * f[3])


def embed(frame):
    """Returns the unit-length 128-number SFace embedding of the largest face in `frame`."""
    face = detect(frame)
    with _lock:
        _, recognizer = _load()
        aligned = recognizer.alignCrop(frame, face)
        feature = recognizer.feature(aligned).flatten().astype(np.float64)
    return feature / np.linalg.norm(feature)


def template(frames):
    """
    Turns one or more frames of the same person into the template the fuzzy
    extractor works on: the average embedding minus the population average.
    Frames without a face are skipped; raises NoFaceError if none has one.
    """
    embeddings = []
    for frame in frames:
        try:
            embeddings.append(embed(frame))
        except NoFaceError:
            continue
    if not embeddings:
        raise NoFaceError("No face found in any of the captured frames")
    mean = np.mean(embeddings, axis=0)
    return mean / np.linalg.norm(mean) - _POPULATION_MEAN


def decode_jpeg(data):
    """Decodes JPEG (or PNG) bytes into a BGR frame."""
    import cv2

    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode the image")
    return frame


def capture_from_webcam(n_frames, camera=0, warmup=10):
    """Grabs `n_frames` frames from a local webcam (for the command-line client)."""
    import cv2

    cam = cv2.VideoCapture(camera)
    if not cam.isOpened():
        raise RuntimeError("Could not open the webcam")
    try:
        for _ in range(warmup):  # let exposure settle
            cam.read()
        frames = []
        while len(frames) < n_frames:
            ok, frame = cam.read()
            if ok:
                frames.append(frame)
        return frames
    finally:
        cam.release()


def warm_up():
    """Loads the models and compiles the BCH decoder, so the first real login is fast."""
    from crypto_utils import Gen_FACE, Rep_FACE

    _load()
    probe = np.random.default_rng(0).normal(size=128)
    _, sigma = Gen_FACE(probe)
    Rep_FACE(probe, sigma)
