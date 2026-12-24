"""Renders the timeline offscreen at a fixed frame rate: PNG, MP4 (H.264) and GIF."""
import subprocess
import tempfile
import time
from pathlib import Path

import imageio_ffmpeg
import pygame

from . import animation_engine as anim
from .renderer import Renderer


def export(renderer: Renderer, mode: str, stem: Path, fps: int, gif_fps: int, gif_width: int, on_frame=None,
           speed: float = 1.0):
    """on_frame(surface, done, total) may return False to cancel. Returns written paths, or None if cancelled."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    png, mp4, gif = (stem.with_name(stem.name + ext) for ext in (".png", ".mp4", ".gif"))
    surf = pygame.Surface(renderer.size, 0, 32)
    total = round(anim.DURATION / speed * fps)
    finished = False
    writer = imageio_ffmpeg.write_frames(str(mp4), renderer.size, fps=fps, codec="libx264",
                                         pix_fmt_out="yuv420p", quality=None,
                                         output_params=["-crf", "22", "-preset", "medium"], macro_block_size=2)
    try:
        pygame.image.save(renderer.final, str(png))
        writer.send(None)
        for i in range(total):
            renderer.draw(surf, i / fps * speed, mode)
            writer.send(pygame.image.tobytes(surf, "RGB"))
            if on_frame and on_frame(surf, i + 1, total) is False:
                return None
        writer.close()
        filters = (f"fps={gif_fps},scale={gif_width}:-2:flags=lanczos,split[a][b];"
                   "[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3")
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(mp4),
                   "-filter_complex", filters, str(gif)]
        with tempfile.TemporaryFile() as log:  # a file, so ffmpeg can never block on a full pipe
            encoder = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=log)
            try:
                while encoder.poll() is None:
                    # total == done here, so the caller always pumps its window events
                    if on_frame and on_frame(surf, total, total) is False:
                        return None
                    time.sleep(0.05)
            finally:
                if encoder.poll() is None:
                    encoder.kill()
                    encoder.wait()  # Windows cannot delete a file that is still open
            if encoder.returncode:
                log.seek(0)
                raise RuntimeError("GIF encoding failed: " + log.read().decode(errors="replace")[-300:])
        finished = True
        return png, mp4, gif
    finally:
        writer.close()
        if not finished:
            for f in (png, mp4, gif):
                f.unlink(missing_ok=True)
