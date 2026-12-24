"""Self-check, no model or window needed: python test_heartflow.py"""
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pygame

from src import animation_engine as anim
from src.dashboard import Dashboard, preview
from src.image_loader import list_images, load_image
from src.menu import ROWS, Menu
from src.particle_engine import generate
from src.renderer import Renderer
from src.silhouette import analyze


def main():
    pygame.init()
    h, w = 300, 240
    yy, xx = np.mgrid[:h, :w]
    person = (((xx - 120) / 70) ** 2 + ((yy - 170) / 130) ** 2 < 1).astype(np.float32)
    rgb = np.dstack([xx % 256, yy % 256, (xx + yy) % 256]).astype(np.uint8)
    sil = analyze(rgb, person, np.zeros_like(person))
    canvas = (320, 360)
    p = generate(sil, canvas, 1500, 0.4, 1)
    ox, oy = (canvas[0] - w) // 2, (canvas[1] - h) // 2
    xy = p.target.astype(int) - (ox, oy)
    assert len(p.target) > 700 and sil.mask[xy[:, 1], xy[:, 0]].all(), "targets must lie inside the silhouette"

    full = np.zeros((canvas[1], canvas[0]), bool)
    full[oy:oy + h, ox:ox + w] = sil.mask
    renderer = Renderer(p, sil.mask)
    surf = pygame.Surface(canvas, 0, 32)
    for mode in anim.MODES:
        pos = anim.state(p, anim.DONE, mode)[0]
        assert np.allclose(pos, p.target), f"{mode} does not land on the portrait"
        before = anim.state(p, anim.DONE - 0.001, mode)[0]
        assert np.abs(before - p.target).max() < 2, f"{mode} jumps at the end"
        renderer.draw(surf, anim.DONE + 2.25, mode)  # brightest point of the pulse
        lit = pygame.surfarray.array3d(surf).swapaxes(0, 1).any(axis=2)
        assert lit.any() and not lit[~full].any(), f"{mode}: pixels outside the silhouette"

    try:
        analyze(rgb, np.zeros_like(person), person)
        raise AssertionError("an empty mask must be rejected")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "broken.jpg"
        bad.write_bytes(b"not an image")
        assert list_images(Path(tmp)) == [bad]
        try:
            load_image(bad, 100, 100)
            raise AssertionError("a corrupt file must be rejected")
        except ValueError:
            pass
        m = Menu(Path(tmp), "vortex", 9000, 0.85, False)
        assert m.press("enter") is None and m.message, "cannot start without a photo"
        m.rescan()
        assert m.press("enter") == "start" and m.press("q") == "quit"
        for key in ("down", "left"):
            m.press(key)
        assert m.mode == anim.MODES[-1], "left from the first mode wraps"
        m.row = ROWS.index("tint")
        for _ in range(10):
            m.press("right")
        assert m.tint == 1.0
        m.row = ROWS.index("export")
        assert m.press("enter") == "export"
    from rich.console import Console
    with tempfile.TemporaryDirectory() as tmp:
        video = str(Path(tmp) / "out.mp4")
        writer = imageio_ffmpeg.write_frames(video, (64, 96), fps=8, macro_block_size=2)
        writer.send(None)
        for _ in range(8):
            writer.send(np.full((96, 64, 3), 120, np.uint8).tobytes())
        writer.close()
        dash = Dashboard(Console(quiet=True))
        dash.show_result(video)
        assert dash.result and len(dash.loop) == 8, "the saved video is loaded for looping"
    half = np.zeros((4, 4, 3), np.uint8)
    half[:, :2] = 255
    assert preview(half, 1, 1).plain == "▌", "quarter blocks keep left/right detail inside one cell"
    print("OK")


if __name__ == "__main__":
    main()
