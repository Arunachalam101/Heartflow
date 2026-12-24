"""The neon terminal dashboard shown while HeartFlow runs."""
import logging
import time
from functools import lru_cache

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageFilter
from rich import box
from rich.align import Align
from rich.console import Console, Group
from rich.layout import Layout
from rich.markup import escape
from rich.panel import Panel
from rich.style import Style
from rich.table import Table
from rich.text import Text

logging.getLogger("imageio_ffmpeg").setLevel(logging.ERROR)  # its size notice would scribble on the screen

PINK, MAGENTA, CYAN, GREEN, YELLOW = "#ff4fa3", "#d84bff", "#39d5ff", "#7dff6a", "#ffd23f"
ICONS = {"step": ("▶", "white"), "ok": ("✔", GREEN), "warn": ("!", YELLOW), "heart": ("♡", PINK)}
PULSE = "───╱╲╱╲───"


def _gradient(text: str, shift: int = 0) -> Text:
    stops = np.array([(255, 79, 163), (216, 75, 255), (57, 213, 255)])
    out = Text()
    for i, ch in enumerate(text):
        u = ((i / max(len(text) - 1, 1)) + shift / 18) % 1.0001
        rgb = [int(np.interp(u, (0, .5, 1), stops[:, c])) for c in range(3)]
        out.append(ch, style=f"bold #{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}")
    return out


def title_line(shift: int = 0) -> Text:
    return Text.assemble((PULSE + "  ", PINK), ("♥  ", f"bold {PINK}"), _gradient("H E A R T F L O W", shift),
                         ("  v1.0", f"bold {MAGENTA}"), ("  " + PULSE, PINK))


def header(shift: int = 0) -> Group:
    title = title_line(shift)
    subtitle = Text("Live Heart Mosaic Portrait Animation Generator", style="bold white")
    tag = Panel(Text("♡   Your image, reborn in a flow of hearts.   ♡", style="bold white", justify="center"),
                box=box.ROUNDED, border_style=PINK, width=64)
    return Group(Align.center(title), Align.center(subtitle), Align.center(tag))


QUADS = np.array(list(" ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█"))  # bit 1 top-left, 2 top-right, 4 bottom-left, 8 bottom-right
PREVIEW_FPS = 8


def preview(rgb: np.ndarray, width: int, height: int) -> Text:
    """Draws an RGB image with quarter blocks: four pixels and two colours per character cell."""
    aspect = rgb.shape[1] / rgb.shape[0]
    cols = max(1, min(width, int(height * 2 * aspect)))
    rows = max(1, round(cols / (2 * aspect)))  # a cell is twice as tall as it is wide
    image = Image.fromarray(rgb).resize((cols * 2, rows * 2), Image.LANCZOS).filter(ImageFilter.UnsharpMask(1, 80))
    cells = np.array(image, np.float32).reshape(rows, 2, cols, 2, 3).swapaxes(1, 2).reshape(rows, cols, 4, 3)
    luma = cells @ np.array([0.299, 0.587, 0.114], np.float32)
    bright = luma > luma.mean(axis=2, keepdims=True)

    def average(mask):
        total = (cells * mask[..., None]).sum(axis=2)
        return (total / np.maximum(mask.sum(axis=2), 1)[..., None]).astype(int) // 4 * 4

    fore, back = average(bright), average(~bright)
    fore = np.where(bright.any(axis=2)[..., None], fore, back)
    chars = QUADS[(bright * np.array([1, 2, 4, 8])).sum(axis=2)]
    colors = np.concatenate([fore, back], axis=2).tolist()
    out = Text(justify="center", no_wrap=True)
    for y in range(rows):
        run, last = "", None
        for ch, color in zip(chars[y].tolist(), colors[y]):
            if color != last and run:
                out.append(run, _style(last))
                run = ""
            run, last = run + ch, color
        out.append(run, _style(last))
        if y + 1 < rows:
            out.append("\n")
    return out


@lru_cache(maxsize=8192)
def _hex_style(fr, fg, fb, br, bg, bb) -> Style:
    return Style(color=f"#{fr:02x}{fg:02x}{fb:02x}", bgcolor=f"#{br:02x}{bg:02x}{bb:02x}")


def _style(color) -> Style:
    return _hex_style(*color)


def video_frames(path, fps: int = PREVIEW_FPS, height: int = 480) -> list:
    """The saved video as small RGB frames, for looping in the preview."""
    reader = imageio_ffmpeg.read_frames(str(path), output_params=["-vf", f"fps={fps},scale=-2:{height}"])
    try:
        w, h = next(reader)["size"]
        return [np.frombuffer(raw, np.uint8).reshape(h, w, 3) for raw in reader]
    finally:
        reader.close()


def _panel(body, title: str, color: str, **kwargs) -> Panel:
    return Panel(body, title=f"[bold italic white]{title}[/]", title_align="left", border_style=color,
                 box=box.ROUNDED, **kwargs)


def _keys(*pairs) -> Text:
    out = Text(justify="center")
    for key, label, color in pairs:
        out.append(f" {key} ", style=f"bold {color} reverse")
        out.append(f" {label}  ", style="white")
    return out


class Dashboard:
    def __init__(self, console: Console):
        self.console = console
        self.live = None  # set while a rich Live screen is showing us
        self.entries = []
        self.printed = 0
        self.details = {"Image": "-", "Resolution": "-", "Silhouette": "-", "Heart Particles": "-",
                        "Animation Mode": "-"}
        self.percent = 0.0
        self.status = "Preparing..."
        self.stats = {}
        self.frame = None  # latest RGB frame for the preview
        self.output = "output/"
        self.result = False  # True once the preview holds the saved output
        self.hint = ""
        self.loop = []  # frames of the saved video
        self._started = 0.0
        self._drawn = 0.0

    def show_result(self, video):
        """Loops the saved video in the preview from now on."""
        try:
            self.loop = video_frames(video)
        except (OSError, RuntimeError) as e:
            self.add("warn", f"Cannot play the video here: {e}")
            return
        self.result = bool(self.loop)
        self._started = time.monotonic()
        self.percent = 1.0
        self.status = "Render Complete"
        self.refresh(force=True)

    def add(self, kind: str, message: str):
        self.entries.append((time.strftime("%H:%M:%S"), kind, message))
        self.refresh(force=True)

    def refresh(self, force: bool = False, every: float = 0.3):
        if self.live is None:  # not a terminal: print the log as plain lines
            for stamp, kind, message in self.entries[self.printed:]:
                self.console.print(f"[dim]{stamp}[/] {ICONS[kind][0]} {escape(message)}")
            self.printed = len(self.entries)
        elif force or time.perf_counter() - self._drawn >= every:
            self._drawn = time.perf_counter()
            self.live.update(self, refresh=True)

    def _log(self, rows: int):
        table = Table.grid(padding=(0, 1), expand=True)
        table.add_column(style=MAGENTA, width=8, no_wrap=True)
        table.add_column(width=1)
        table.add_column(ratio=1, no_wrap=True, overflow="ellipsis")  # only the message may be cut
        for stamp, kind, message in self.entries[-max(rows, 1):]:
            icon, color = ICONS[kind]
            table.add_row(stamp, Text(icon, style=color),
                          Text(message, style=color if kind != "step" else "white"))
        return _panel(table, "⚙  Process Log", PINK)

    def _details(self):
        icons = {"Image": "👤", "Resolution": "📐", "Silhouette": "🔍", "Heart Particles": "💗",
                 "Animation Mode": "🌀"}
        table = Table.grid(padding=(0, 1))
        table.add_column(width=2)
        table.add_column(style="white", no_wrap=True)
        table.add_column(style="white")
        table.add_column(no_wrap=True, overflow="ellipsis")
        colors = {"Silhouette": GREEN, "Heart Particles": PINK, "Animation Mode": PINK}
        for name, value in self.details.items():
            table.add_row(icons[name], name, ":", Text(str(value), style=colors.get(name, "white")))
        table.add_row("📁", "Output", ":", Text.assemble(("MP4", GREEN), " | GIF | PNG"))
        return _panel(table, "📷 Image & Animation Details", CYAN)

    def _progress(self, width: int):
        head = Text.assemble((f"{self.percent:4.0%}", f"bold {PINK}"), "   ",
                             ("♥ ", PINK), (self.status, "bold #fff3b0"), (" ♥", PINK))
        cells = max(width - 4, 10) // 2
        filled = round(cells * min(max(self.percent, 0), 1))
        bar = Text("♥ " * filled, style="bold white on #ff2d92")
        bar.append("♥ " * (cells - filled), style="#6b2350 on #1a0612")
        stats = Table.grid(padding=(0, 1))
        stats.add_column(style=CYAN, no_wrap=True)
        stats.add_column(style=CYAN, no_wrap=True)
        for name, value in self.stats.items():
            stats.add_row(name, f": {value}")
        return _panel(Group("", head, "", bar, "", stats), "🚀 Animation Progress", MAGENTA)

    def _picture(self):
        if self.result:  # picked by the clock, so every refresh shows the right moment
            return self.loop[int((time.monotonic() - self._started) * PREVIEW_FPS) % len(self.loop)]
        return self.frame

    def __rich__(self):
        width, height = self.console.size
        root = Layout()
        # once rendered, the header shrinks so the video gets every row it can
        head = Align.center(title_line()) if self.result else header()
        root.split_column(Layout(head, name="header", size=1 if self.result else 5), Layout(name="body"),
                          Layout(name="controls", size=3), Layout(name="footer", size=1))
        if self.result:
            side = min(46, width // 2)
            root["body"].split_row(Layout(name="middle", size=side), Layout(name="preview"))
            body_rows, preview_width = height - 5, width - side
        else:
            wide = width >= 120
            shares = {"log": 31, "middle": 36, "preview": 33} if wide else {"log": 31, "middle": 36}
            total = sum(shares.values())
            root["body"].split_row(*(Layout(name=name, ratio=share) for name, share in shares.items()))
            # on tall terminals keep the panels together instead of stretching them
            body_rows = min(height - 9, 32)
            root["body"].size = body_rows
            root.add_split(Layout(Text(" "), name="spare"))
            side = int(width * shares["middle"] / total)
            preview_width = int(width * shares.get("preview", 0) / total)
            root["log"].update(self._log(body_rows - 2))
        root["middle"].split_column(Layout(self._details(), size=8), Layout(self._progress(side)))
        if preview_width:
            rgb = self._picture()
            picture = (preview(rgb, preview_width - 4, body_rows - 2) if rgb is not None
                       else Text("waiting...", style="dim"))
            title = "✔ Rendered Output (looping)" if self.result else "🎬 Live Preview"
            root["preview"].update(_panel(Align.center(picture, vertical="middle"), title,
                                          GREEN if self.result else PINK))
        root["controls"].update(_panel(_keys(("Space", "Pause", PINK), ("R", "Restart", MAGENTA),
                                             ("1-5", "Mode", CYAN), ("F", "Fullscreen", CYAN),
                                             ("S", "Save", YELLOW), ("O", "Open Video", GREEN),
                                             ("Esc", "Exit", "#ff4f6d")),
                                       "🎮 Controls", PINK))
        footer = Table.grid(expand=True)
        footer.add_column(no_wrap=True)
        footer.add_column(justify="center", no_wrap=True)
        footer.add_column(justify="right", no_wrap=True, overflow="ellipsis")
        footer.add_row(Text(f" ♥ Mode: {self.details['Animation Mode']} ", style=f"bold {PINK}"),
                       Text(f"{self.status} {self.percent:.0%}{self.hint}", style=GREEN),
                       Text(f"📁 Output: {self.output} ", style=CYAN))
        root["footer"].update(footer)
        return root
