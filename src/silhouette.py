"""Turns raw probability maps into the geometry and colour data the particles need."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Silhouette:
    mask: np.ndarray      # bool HxW
    dist: np.ndarray      # distance to nearest outside pixel
    detail: np.ndarray    # 0..1, high = smaller and denser hearts
    color: np.ndarray     # float HxWx3, contrast-enhanced photo
    contours: list        # list of Nx2 point arrays, largest first


def analyze(rgb: np.ndarray, person: np.ndarray, face: np.ndarray) -> Silhouette:
    guide = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    soft = cv2.ximgproc.guidedFilter(guide, person.astype(np.float32), 6, 1e-3 * 255 * 255)
    binary = (soft > 0.5).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # drop specks, keep every sizeable person blob
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if n < 2 or areas.max() < 0.02 * binary.size:
        raise ValueError("No person detected. Use a clear portrait with the subject fairly large in frame.")
    mask = np.isin(labels, 1 + np.flatnonzero(areas >= 0.15 * areas.max()))

    # padded so the image border counts as outside
    dist = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    color = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32)

    gray = lab[..., 0].astype(np.float32)
    edges = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    edges = cv2.GaussianBlur(edges, (0, 0), 3)
    edges = np.clip(edges / (np.percentile(edges[mask], 95) + 1e-6), 0, 1)
    face_zone = cv2.GaussianBlur(np.clip(face, 0, 1).astype(np.float32), (0, 0), 6)
    rim = np.clip(1 - dist / 10, 0, 1)
    detail = np.clip(np.maximum.reduce([0.55 * edges + 0.6 * face_zone, 0.6 * rim, 0.6 * edges]), 0, 1)

    found, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c[:, 0, :] for c in sorted(found, key=len, reverse=True)]
    return Silhouette(mask, dist, detail.astype(np.float32), color, contours)
