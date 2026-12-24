"""Person segmentation: returns (person, face) probability maps in 0..1."""
import contextlib
import os
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODEL_NAME = "selfie_multiclass_256x256.tflite"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
             "selfie_multiclass_256x256/float32/latest/" + MODEL_NAME)


def download_model(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=60) as r:
            data = r.read()
        if data[4:8] != b"TFL3":
            raise OSError("downloaded file is not a TFLite model")
        part.write_bytes(data)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


@contextlib.contextmanager
def _quiet_stderr():
    """MediaPipe's native code logs straight to fd 2 and would scribble over the UI."""
    sys.stderr.flush()
    saved = os.dup(2)
    with open(os.devnull, "w") as null:
        os.dup2(null.fileno(), 2)
        try:
            yield
        finally:
            os.dup2(saved, 2)
            os.close(saved)


def segment_ai(rgb: np.ndarray, model: Path) -> tuple[np.ndarray, np.ndarray]:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    # buffer, not path: MediaPipe's native loader chokes on non-ASCII Windows paths
    options = vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_buffer=model.read_bytes()),
        output_confidence_masks=True,
    )
    with _quiet_stderr(), vision.ImageSegmenter.create_from_options(options) as segmenter:
        result = segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        # classes: 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 accessories
        maps = [np.squeeze(m.numpy_view()).copy() for m in result.confidence_masks]
    return 1.0 - maps[0], maps[3]


def segment_grabcut(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Non-AI fallback: assumes the subject is centred. No face map."""
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    rect = (int(w * .08), int(h * .04), int(w * .84), int(h * .95))
    cv2.grabCut(rgb[..., ::-1].copy(), mask, rect, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
    person = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.float32)
    return person, np.zeros((h, w), np.float32)
