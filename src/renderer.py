import cv2
import numpy as np
import pygame

from . import animation_engine as anim
from .particle_engine import Particles

SS = 8                                  # sprite supersampling
COLORS = 96                             # palette size; keeps the sprite cache small
ANGLES = np.arange(-45, 46, 15)         # resting and in-flight tilt, degrees
MAX_SIZE = 40
ALPHAS = 4


def _heart_points(size: float, degrees: float):
    t = np.linspace(0, 2 * np.pi, 48)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    y -= (y.max() + y.min()) / 2
    k = size / 2 / np.hypot(x, y).max()  # fits a circle, so rotation never grows the footprint
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.stack([(x * c - y * s) * k + size / 2, (x * s + y * c) * k + size / 2], axis=1)


class Renderer:
    """Draws a frame at time t onto a canvas-sized surface. Needs pygame.init() only, no window."""

    def __init__(self, particles: Particles, mask: np.ndarray):
        self.p = particles
        self.size = particles.canvas
        self.cache = {}
        self.shapes = {}
        cv2.setRNGSeed(0)
        k = min(COLORS, len(particles.color))
        _, labels, centers = cv2.kmeans(particles.color.astype(np.float32), k, None,
                                        (cv2.TERM_CRITERIA_MAX_ITER, 10, 1), 1, cv2.KMEANS_PP_CENTERS)
        self.ids = labels.ravel()
        # the last two palette entries are the glowing trace colours
        self.palette = [tuple(c) for c in centers.round().astype(int).tolist()] + [(255, 70, 140), (255, 235, 242)]
        self.dust = len(self.palette)  # anim.DUST_TONES entries: rose dust, last one white-hot
        self.palette += [(150, 50, 98), (222, 92, 148), (255, 146, 190), (255, 228, 241)]
        w, h = self.size
        full = np.zeros((w, h, 3), np.uint8)
        ih, iw = mask.shape
        x0, y0 = (w - iw) // 2, (h - ih) // 2
        full[x0:x0 + iw, y0:y0 + ih] = np.where(mask.T[..., None], 255, 0)
        self.mask = pygame.surfarray.make_surface(full)
        self.final = self._compose_final()

    def _shape(self, size: int, angle: int):
        """A puffy heart lit from the top left: (diffuse, shine, coverage), independent of colour."""
        shape = self.shapes.get((size, angle))
        if shape is None:
            side = size * SS
            mask = np.zeros((side, side), np.uint8)
            cv2.fillPoly(mask, [_heart_points(side, int(ANGLES[angle])).round().astype(np.int32)], 1)
            dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            rise = np.clip(dist / max(dist.max(), 1), 0, 1)
            height = np.sqrt(rise * (2 - rise)) * side * 0.22  # rounded like a cushion
            height = cv2.GaussianBlur(height, (0, 0), side / 40 + 0.5)
            dy, dx = np.gradient(height)
            normal = np.dstack([-dx, -dy, np.ones_like(height)])
            normal /= np.linalg.norm(normal, axis=2, keepdims=True)
            light = np.array([-0.5, -0.65, 0.57]) / np.linalg.norm([-0.5, -0.65, 0.57])
            lit = np.clip(normal @ light, 0, 1)
            half = light + (0, 0, 1)
            gloss = np.clip(normal @ (half / np.linalg.norm(half)), 0, 1) ** 28
            cover = mask.astype(np.float32)
            # average brightness stays near 1, so the portrait keeps its tones
            layers = (cover * (0.45 + 0.95 * lit), cover * gloss * 0.75, cover)
            shape = self.shapes[size, angle] = tuple(
                cv2.resize(x.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA) for x in layers)
        return shape

    def _sprite(self, key: int):
        rest, alpha = divmod(key, ALPHAS)
        rest, angle = divmod(rest, len(ANGLES))
        color, size = divmod(rest, MAX_SIZE + 1)
        diffuse, shine, cover = self._shape(size, angle)
        rgb = diffuse[..., None] * np.array(self.palette[color], np.float32) + shine[..., None] * 255
        rgb = np.clip(rgb / np.maximum(cover, 1e-3)[..., None], 0, 255).astype(np.uint8)
        sprite = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.surfarray.pixels3d(sprite)[...] = rgb.swapaxes(0, 1)
        pygame.surfarray.pixels_alpha(sprite)[...] = (cover * ((alpha + 1) * 255 / ALPHAS)).round().astype(np.uint8).T
        self.cache[key] = sprite
        return sprite

    def _draw_hearts(self, surf, xy, size, angle, ids, alpha):
        w, h = self.size
        size = np.clip(np.rint(size), 2, MAX_SIZE).astype(np.int64)
        angle = np.clip(np.rint((angle - ANGLES[0]) / 15), 0, len(ANGLES) - 1).astype(np.int64)
        alpha = np.minimum(np.rint(alpha * ALPHAS), ALPHAS).astype(np.int64)
        seen = (alpha > 0) & (xy[:, 0] > -40) & (xy[:, 0] < w + 40) & (xy[:, 1] > -40) & (xy[:, 1] < h + 40)
        keys = ((ids * (MAX_SIZE + 1) + size) * len(ANGLES) + angle) * ALPHAS + alpha - 1
        pos = np.rint(xy - size[:, None] / 2).astype(np.int64)
        get, make = self.cache.get, self._sprite
        sprites = [get(k) or make(k) for k in keys[seen].tolist()]
        surf.blits(list(zip(sprites, pos[seen].tolist())), doreturn=False)

    def _bloom(self, surf, strength):
        w, h = self.size
        small = pygame.transform.smoothscale(surf, (w // 8, h // 8))
        k = int(255 * min(strength, 1))
        small.fill((k, k, k), special_flags=pygame.BLEND_MULT)
        return pygame.transform.smoothscale(small, (w, h))

    def _compose_final(self):
        p = self.p
        layer = pygame.Surface(self.size, 0, 32)
        self._draw_hearts(layer, p.target, p.size, p.angle, self.ids, p.opacity)
        # hard guarantee that nothing sits outside the silhouette
        layer.blit(self.mask, (0, 0), special_flags=pygame.BLEND_MULT)
        return layer

    def _add_glow(self, surf, source, strength: float, clip: bool):
        if strength <= 0.01:
            return
        glow = self._bloom(source, strength)
        if clip:
            glow.blit(self.mask, (0, 0), special_flags=pygame.BLEND_MULT)
        surf.blit(glow, (0, 0), special_flags=pygame.BLEND_ADD)

    def _trace(self, surf, t):
        pts = self.p.contour
        fade = 1 - np.clip((t - 8) / 2.5, 0, 1)
        shown = int(len(pts) * np.clip((t - anim.TRACE[0]) / (anim.TRACE[1] - anim.TRACE[0]), 0, 1))
        if shown == 0 or fade <= 0:
            return
        i = np.arange(shown)
        head = np.clip(1 - (shown - i) / 40, 0, 1) * (t < anim.TRACE[1])
        ids = self.dust - 2 + (head > 0.3)
        twinkle = 0.75 + 0.25 * np.sin(t * 7 + i * 0.6)
        self._draw_hearts(surf, pts[:shown].astype(float), 8 + 8 * head, np.zeros(shown), ids, twinkle * fade)

    def draw(self, surf, t: float, mode: str):
        surf.fill((0, 0, 0))
        if t >= anim.DONE:
            beat = 0.5 - 0.5 * np.cos((t - anim.DONE) * 2 * np.pi / 1.5)
            surf.blit(self.final, (0, 0))
            ramp = min((t - anim.DONE) / 1.0, 1)
            self._add_glow(surf, self.final, ramp * (0.04 + 0.18 * beat), clip=True)
            return
        p = self.p
        xy, scale, angle, alpha = anim.state(p, t, mode)
        ids, trace_at = self.ids, t
        if mode == "vortex":
            tone = anim.dust_tones(p, t, xy)
            ids = np.where(tone < 0, ids, self.dust + tone)
            trace_at = t - 5.5  # outline the person only after the big heart has folded away
        self._draw_hearts(surf, xy, p.size * scale, angle, ids, alpha)
        self._trace(surf, trace_at)
        self._add_glow(surf, surf, 0.55 * min((anim.DONE - t) / 2.0, 1), clip=False)
