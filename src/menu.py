"""Full-screen terminal control panel: arrow keys to choose, Enter to run."""
import msvcrt
from dataclasses import dataclass, field
from pathlib import Path

from rich.align import Align
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .animation_engine import MODES
from .image_loader import list_images

SETTINGS = ("photo", "mode", "hearts", "tint", "fullscreen")
ACTIONS = {"start": "▶  Start animation", "export": "⬇  Export video only",
           "folder": "📂 Open output folder", "quit": "✖  Quit"}
ROWS = SETTINGS + tuple(ACTIONS)


@dataclass
class Menu:
    folder: Path
    mode: str
    hearts: int
    tint: float
    fullscreen: bool
    images: list = field(default_factory=list)
    index: int = 0
    row: int = 0
    message: str = ""

    def rescan(self):
        current = self.photo
        self.images = list_images(self.folder)
        self.index = self.images.index(current) if current in self.images else 0

    @property
    def photo(self) -> Path | None:
        return self.images[self.index] if self.index < len(self.images) else None

    def press(self, key: str) -> str | None:
        """Applies one key; returns an action name when something should run."""
        name = ROWS[self.row]
        step = {"left": -1, "right": 1}.get(key, 0)
        if key in ("q", "esc"):
            return "quit"
        if key == "r":
            self.rescan()
        elif key in ("up", "down"):
            self.row = (self.row + (1 if key == "down" else -1)) % len(ROWS)
        elif step and name == "photo" and self.images:
            self.index = (self.index + step) % len(self.images)
        elif step and name == "mode":
            self.mode = MODES[(MODES.index(self.mode) + step) % len(MODES)]
        elif step and name == "hearts":
            self.hearts = min(max(self.hearts + 1000 * step, 1000), 30000)
        elif step and name == "tint":
            self.tint = min(max(round(self.tint + 0.05 * step, 2), 0.0), 1.0)
        elif name == "fullscreen" and (step or key == "enter"):
            self.fullscreen = not self.fullscreen
        elif key == "enter":
            action = name if name in ACTIONS else "start"
            if action in ("start", "export") and not self.photo:
                self.message = "Add a photo to input/ first, then press R."
                return None
            return action
        return None

    def render(self, header):
        grid = Table.grid(padding=(0, 2))
        grid.add_column(width=2)
        grid.add_column(width=24)
        grid.add_column()
        photo = f"{self.photo.name}  ({self.index + 1}/{len(self.images)})" if self.photo else "no images in input/"
        values = {"photo": photo, "mode": f"Heart {self.mode.title()}", "hearts": f"{self.hearts:,}",
                  "tint": f"{self.tint:.0%}", "fullscreen": "on" if self.fullscreen else "off"}
        labels = {"photo": "Photograph", "mode": "Animation", "hearts": "Hearts", "tint": "Pink tint",
                  "fullscreen": "Fullscreen", **ACTIONS}
        for i, name in enumerate(ROWS):
            chosen = i == self.row
            if name == "start":
                grid.add_row("", "", "")
            value = values.get(name, "")
            if chosen and value:
                value = f"‹ {value} ›"
            grid.add_row(Text("♥" if chosen else " ", style="bold #ff2d75"),
                         Text(labels[name], style="bold white" if chosen else "#ff66b2"),
                         Text(value, style="bold white" if chosen else "magenta"))
        keys = Text("↑↓ move   ←→ change   Enter run   R rescan photos   Q quit", style="dim")
        parts = [header, Panel(grid, border_style="#ff2d75", title="[bold]Control panel[/]")]
        if self.message:
            parts.append(Text(self.message, style="bold #ff66b2"))
        parts.append(Align.center(keys))
        return Group(*parts)


def read_key() -> str:
    ch = msvcrt.getwch()
    if ch in ("\x00", "\xe0"):  # arrow keys arrive as two characters
        return {"H": "up", "P": "down", "K": "left", "M": "right"}.get(msvcrt.getwch(), "")
    if ch == "\x03":
        raise KeyboardInterrupt
    return {"\r": "enter", "\x1b": "esc"}.get(ch, ch.lower())


def run(menu: Menu, header, console: Console) -> str:
    """Shows the panel until the user picks an action."""
    menu.rescan()
    with Live(menu.render(header), console=console, screen=True, auto_refresh=False) as live:
        live.refresh()
        while True:
            action = menu.press(read_key())
            if action:
                menu.message = ""
                return action
            live.update(menu.render(header), refresh=True)
