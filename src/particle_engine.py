"""One heart per particle. Positions are in canvas pixels."""
from dataclasses import dataclass

import cv2
import numpy as np

from .silhouette import Silhouette


@dataclass
class Particles:
    target: np.ndarray   # Nx2
    size: np.ndarray     # N, sprite diameter in px
    color: np.ndarray    # Nx3 uint8
    angle: np.ndarray    # N, resting rotation in degrees
    opacity: np.ndarray  # N, 0..1
    delay: np.ndarray    # N, 0..1 departure order
    speed: np.ndarray    # N, >1 arrives sooner
    scatter: np.ndarray  # Nx2, floating start position
    edge: np.ndarray     # Nx2, off-screen-edge point
    phase: np.ndarray    # N, random 0..2pi
    contour: np.ndarray  # Mx2, glowing trace points in drawing order
    canvas: tuple        # (w, h)


def _sample(sil: Silhouette, count: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Variable-spacing dart throwing: returns (xy, spacing)."""
    h, w = sil.mask.shape
    factor = 1 - 0.58 * sil.detail
    allowed = sil.dist >= 1.9
    base = np.sqrt(0.70 * np.sum(1 / factor[allowed] ** 2) / count)
    spacing = np.maximum(base * factor, 2.0)

    ys, xs = np.nonzero(allowed)
    order = rng.permutation(len(xs))
    pad = int(spacing.max()) + 1
    width = w + 2 * pad
    blocked = bytearray((h + 2 * pad) * width)
    grid = np.frombuffer(blocked, np.uint8).reshape(h + 2 * pad, width)
    disks, picked = {}, []
    radii = np.round(spacing[ys, xs] * 2).astype(int)  # half-pixel steps
    flat = (ys + pad) * width + xs + pad
    for i, f, k in zip(order.tolist(), flat[order].tolist(), radii[order].tolist()):
        if blocked[f]:
            continue
        picked.append(i)
        disk = disks.get(k)
        if disk is None:
            r = k / 2
            n = int(r)
            yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
            disk = disks[k] = (xx * xx + yy * yy < r * r).astype(np.uint8)
        n = disk.shape[0] // 2
        y, x = ys[i] + pad, xs[i] + pad
        grid[y - n:y + n + 1, x - n:x + n + 1] |= disk
    xy = np.stack([xs[picked], ys[picked]], axis=1)
    return xy, spacing[ys[picked], xs[picked]]


def _colors(sil: Silhouette, xy: np.ndarray, tint: float) -> np.ndarray:
    smooth = cv2.GaussianBlur(sil.color, (0, 0), 1.2)
    rgb = smooth[xy[:, 1], xy[:, 0]]
    luma = np.array([0.299, 0.587, 0.114], np.float32)
    inside = sil.color[sil.mask] @ luma
    lo, hi = np.percentile(inside, (1, 99))
    light = np.clip((rgb @ luma - lo) / max(hi - lo, 1), 0, 1)

    stops = [0.0, 0.35, 0.7, 1.0]  # rose ramp
    ramp = np.array([(88, 20, 55), (178, 52, 108), (244, 118, 170), (255, 236, 245)], np.float32)
    toned = np.stack([np.interp(light, stops, ramp[:, c]) for c in range(3)], axis=1)
    mixed = rgb * (1 - tint) + toned * tint
    # keep the photo's tonal structure, with a floor so dark hair and clothes stay visible on black
    wanted = 42 + 213 * light ** 0.9
    mixed *= (wanted / np.maximum(mixed @ luma, 1))[:, None]
    return np.clip(mixed, 0, 255).astype(np.uint8)


def generate(sil: Silhouette, canvas: tuple, count: int, tint: float, seed: int) -> Particles:
    rng = np.random.default_rng(seed)
    w, h = canvas
    ih, iw = sil.mask.shape
    offset = np.array([(w - iw) // 2, (h - ih) // 2])

    xy, spacing = _sample(sil, count, rng)
    n = len(xy)
    limit = 2 * sil.dist[xy[:, 1], xy[:, 0]] - 1
    size = np.clip(np.minimum(spacing * 1.85, limit), 3, None)

    theta = rng.uniform(0, 2 * np.pi, n)
    ring = np.stack([np.cos(theta), np.sin(theta)], axis=1) * np.hypot(w, h) * 0.6
    edge = ring + (w / 2, h / 2)
    scatter = rng.uniform((0, 0), (w, h), (n, 2))

    # feet-to-head departure order with jitter, so the portrait visibly fills up
    height = xy[:, 1] / ih
    delay = np.clip(0.6 * (1 - height) + 0.4 * rng.random(n), 0, 1)

    pieces = []
    for c in sil.contours:
        if len(c) >= 0.2 * len(sil.contours[0]):
            # skip stretches where the photo frame, not the person, ends the shape
            framed = (c[:, 0] <= 1) | (c[:, 0] >= iw - 2) | (c[:, 1] >= ih - 2)
            pieces.append(c[~framed][::6])
    contour = np.concatenate(pieces) + offset

    return Particles(
        target=(xy + offset).astype(np.float64),
        size=size,
        color=_colors(sil, xy, tint),
        angle=rng.uniform(-20, 20, n),
        opacity=rng.uniform(0.9, 1.0, n),
        delay=delay,
        speed=rng.uniform(0.85, 1.25, n),
        scatter=scatter,
        edge=edge,
        phase=rng.uniform(0, 2 * np.pi, n),
        contour=contour,
        canvas=canvas,
    )
