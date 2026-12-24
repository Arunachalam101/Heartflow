"""Particle state as a pure function of time, so preview and export are identical."""
import numpy as np

from .particle_engine import Particles

MODES = ("vortex", "rain", "spiral", "explosion", "flow")
TRACE = (1.5, 4.5)      # contour drawn
DEPART = 3.0            # first hearts leave
SPREAD = 4.0            # departure window
TRAVEL = 4.5            # flight time at speed 1
DONE = DEPART + SPREAD + TRAVEL / 0.85
DURATION = DONE + 3.0   # exported length, ends on the pulsing portrait


def _ease(u):
    u = np.clip(u, 0, 1)
    return u * u * u * (u * (u * 6 - 15) + 10)


def _lerp(a, b, u):
    return a + (b - a) * u[:, None]


def _float(p: Particles, t):
    drift = np.stack([np.sin(t * 0.9 + p.phase), np.cos(t * 0.7 + p.phase * 1.7)], axis=1)
    return p.scatter + drift * 14


# vortex: a beating heart of dust folds into its centre, then unwinds into the portrait
FOLD = (3.0, 1.6, 1.4, 0.9)  # start, sweep round the circle, one heart's trip, random lag (the cloud)
UNWIND = (7.0, 2.2, 2.4, 0.5)
DUST_TONES = 4


def _around(xy):
    """0..1 clockwise from 12 o'clock, for points relative to the centre."""
    return np.mod(np.arctan2(xy[:, 0], -xy[:, 1]), 2 * np.pi) / (2 * np.pi)


def _outline(p: Particles):
    """Fuzzy heart outline around the origin, the same on every call."""
    cached = p.__dict__.get("outline")
    if cached:
        return cached
    w, h = p.canvas
    a = np.linspace(0, 2 * np.pi, 400)
    curve = np.stack([16 * np.sin(a) ** 3,
                      -(13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a))], axis=1)
    length = np.r_[0, np.cumsum(np.hypot(*np.diff(curve, axis=0).T))]
    rng = np.random.default_rng(0)
    n = len(p.size)
    along = rng.random(n) * length[-1]  # even spacing by arc length
    pts = np.stack([np.interp(along, length, curve[:, i]) for i in (0, 1)], axis=1)
    pts = pts * (min(w, h) * 0.86 / 32) + rng.normal(0, w * 0.014, (n, 2))
    pts[:, 1] -= h * 0.04
    p.__dict__["outline"] = (pts, rng.uniform(2.4, 5.2, n), rng.uniform(0.6, 1, n), rng.integers(0, DUST_TONES - 1, n))
    return p.__dict__["outline"]


def _progress(p: Particles, t: float, points, timing):
    """0..1 trip of each heart in a clockwise sweep; points are relative to the centre."""
    start, sweep, trip, lag = timing
    return (t - start - _around(points) * sweep - p.phase / (2 * np.pi) * lag) / trip


def dust_tones(p: Particles, t: float, xy: np.ndarray):
    """Vortex only: per particle, a dust colour index, or -1 once it wears its portrait colour."""
    centre = np.array(p.canvas) / 2
    tone = _outline(p)[3]
    v = _progress(p, t, p.target - centre, UNWIND)
    tone = np.where(v > 0.45, -1, tone)
    radius = np.hypot(*(xy - centre).T)
    return np.where((radius < 32) & (t > FOLD[0]) & (v < 0.45), DUST_TONES - 1, tone)  # white-hot core


def _vortex(p: Particles, t: float):
    centre = np.array(p.canvas) / 2
    outline, px, glow, _ = _outline(p)
    portrait = p.target - centre
    fold = _ease(_progress(p, t, outline, FOLD))
    v = _ease(_progress(p, t, portrait, UNWIND))
    beat = 1 + 0.035 * max(np.sin(t * 2 * np.pi / 1.1), 0) ** 3
    opened = v > 0
    xy = centre + np.where(opened[:, None], portrait * v[:, None], outline * ((1 - fold) * beat)[:, None])
    landed = v >= 1
    xy = np.where(landed[:, None], p.target, xy)
    scale = (px + (p.size - px) * v) / p.size
    angle = np.where(landed, p.angle, p.angle * v)
    alpha = np.where(opened, glow + (p.opacity - glow) * v, glow)
    return xy, scale, angle, alpha * np.clip(t / 0.8, 0, 1)


def state(p: Particles, t: float, mode: str):
    """Returns (xy, scale, angle, alpha) for every particle at time t."""
    if mode == "vortex":
        return _vortex(p, t)
    u = np.clip((t - DEPART - p.delay * SPREAD) / (TRAVEL / p.speed), 0, 1)
    start = _float(p, np.minimum(t, DEPART + p.delay * SPREAD))
    T = p.target
    w, h = p.canvas

    if mode == "rain":
        above = np.stack([T[:, 0], -20 - p.phase * h / 9], axis=1)
        rise = _lerp(start, above, _ease(u / 0.4))
        v = np.clip((u - 0.4) / 0.6, 0, 1)
        fall = _lerp(above, T, v * v * (3 - 2 * v))
        xy = np.where((u < 0.4)[:, None], rise, fall)
    elif mode == "spiral":
        c = np.array([w / 2, h / 2])
        a, b = start - c, T - c
        r0, r1 = np.hypot(*a.T), np.hypot(*b.T)
        a0, a1 = np.arctan2(a[:, 1], a[:, 0]), np.arctan2(b[:, 1], b[:, 0])
        e = _ease(u)
        turn = np.mod(a1 - a0, 2 * np.pi) + 2 * np.pi
        ang = a0 + turn * e
        rad = r0 + (r1 - r0) * e + np.sin(np.pi * e) * 70
        xy = c + np.stack([np.cos(ang), np.sin(ang)], axis=1) * rad[:, None]
    elif mode == "explosion":
        c = np.broadcast_to((w / 2, h / 2), T.shape)
        core = c + (p.scatter - c) * 0.06
        burst = c + (p.edge - c) * (0.25 + 0.4 * (p.phase / (2 * np.pi)))[:, None]
        xy = _lerp(start, core, _ease(u / 0.3))
        xy = np.where((u >= 0.3)[:, None], _lerp(core, burst, 1 - (1 - np.clip((u - 0.3) / 0.25, 0, 1)) ** 3), xy)
        xy = np.where((u >= 0.55)[:, None], _lerp(burst, T, _ease((u - 0.55) / 0.45)), xy)
    else:  # flow
        e = _ease(u)
        a = _lerp(start, p.edge, e)
        b = _lerp(p.edge, T, e)
        xy = _lerp(a, b, e)
        xy = xy + (np.sin(np.pi * e) * np.sin(e * 9 + p.phase) * 26)[:, None] * np.array([1.0, 0.4])

    moving = np.sin(np.pi * u)
    landed = u >= 1
    xy = np.where(landed[:, None], T, xy)
    idle = 1 - _ease(u * 4)  # still floating: smaller and dimmer
    scale = np.where(landed, 1.0, 1 + 0.5 * moving - 0.1 * idle)
    scale = np.where(u <= 0, np.maximum(scale, 7 / p.size), scale)
    angle = np.where(landed, p.angle, p.angle + moving * np.sin(p.phase + u * 8) * 60)
    # only a quarter of the hearts are visible while floating; the rest fade in as they leave
    dim = np.where(p.phase < np.pi / 2, 0.5, 1.0)
    alpha = np.where(landed, p.opacity, p.opacity * (1 - dim * idle))
    return xy, scale, angle, alpha * np.clip(t / 0.8, 0, 1)
