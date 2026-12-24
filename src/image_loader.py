from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)


def load_image(path: Path, max_w: int, max_h: int) -> np.ndarray:
    """RGB uint8 array, EXIF-rotated, fitted into max_w x max_h. Raises ValueError if unreadable."""
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGBA")
    except (OSError, SyntaxError, Image.DecompressionBombError) as e:
        raise ValueError(f"Cannot read {path.name}: {e}") from e
    flat = Image.new("RGBA", im.size, (0, 0, 0, 255))
    flat.alpha_composite(im)
    scale = min(max_w / flat.width, max_h / flat.height)
    size = (max(1, round(flat.width * scale)), max(1, round(flat.height * scale)))
    return np.array(flat.convert("RGB").resize(size, Image.LANCZOS))


def image_size(path: Path) -> tuple[int, int]:
    """Width and height as displayed (EXIF rotation applied). Call after load_image has succeeded."""
    with Image.open(path) as im:
        w, h = im.size
        return (h, w) if im.getexif().get(274, 1) >= 5 else (w, h)
