"""HeartFlow: your image, reborn in a flow of hearts."""
import argparse
import contextlib
import http.client
import json
import msvcrt
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# plain `python main.py` works: hand over to the project venv, which holds the dependencies
_VENV = Path(__file__).resolve().parent / ".venv"
if __name__ == "__main__" and (_VENV / "Scripts" / "python.exe").exists() and Path(sys.prefix).resolve() != _VENV:
    try:
        sys.exit(subprocess.call([str(_VENV / "Scripts" / "python.exe"), __file__, *sys.argv[1:]]))
    except KeyboardInterrupt:
        sys.exit(130)

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("GLOG_minloglevel", "2")

import colorama
import numpy as np
import pygame
from rich.console import Console
from rich.live import Live
from rich.markup import escape
from rich.prompt import Confirm

from src import animation_engine as anim
from src import dashboard, menu, segmentation
from src.image_loader import image_size, load_image
from src.particle_engine import generate
from src.renderer import Renderer
from src.silhouette import analyze
from src.video_exporter import export

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "assets" / segmentation.MODEL_NAME
DEFAULTS = {"canvas_height": 960, "particle_count": 9000, "tint": 0.85, "mode": "vortex", "fps": 60,
            "export_fps": 30, "gif_width": 360, "gif_fps": 12, "fullscreen": False, "seed": 7, "speed": 0.6}
colorama.just_fix_windows_console()
for stream in (sys.stdout, sys.stderr):
    stream.reconfigure(encoding="utf-8", errors="replace")
console = Console(style="on black")


def load_config() -> dict:
    cfg = dict(DEFAULTS)
    try:
        user = json.loads((ROOT / "config.json").read_text(encoding="utf-8-sig"))
        for key, value in user.items():
            want = type(DEFAULTS.get(key))
            if want is type(value) or (want is float and type(value) is int):
                cfg[key] = value
            else:
                console.print(f"[yellow]config.json: ignoring {escape(repr(key))} (unknown key or wrong type)[/]")
    except FileNotFoundError:
        pass
    except (ValueError, AttributeError) as e:
        console.print(f"[yellow]config.json is invalid ({escape(str(e))}); using defaults[/]")
    if cfg["mode"] not in anim.MODES:
        cfg["mode"] = DEFAULTS["mode"]
    cfg["canvas_height"] = min(max(cfg["canvas_height"], 360), 2160) // 2 * 2
    cfg["particle_count"] = min(max(cfg["particle_count"], 500), 30000)
    cfg["tint"] = min(max(cfg["tint"], 0), 1)
    cfg["speed"] = min(max(cfg["speed"], 0.25), 2)
    for key in ("fps", "export_fps", "gif_fps"):
        cfg[key] = min(max(cfg[key], 5), 120)
    cfg["gif_width"] = min(max(cfg["gif_width"], 100), 1080)
    return cfg


def banner(animate: bool):
    if animate:
        with Live(dashboard.header(), console=console, refresh_per_second=15, transient=True) as live:
            for i in range(18):
                time.sleep(0.07)
                live.update(dashboard.header(i))
    else:
        console.print(dashboard.header())


def ensure_model() -> bool:
    if MODEL.exists():
        return True
    console.print(f"[white]The AI segmentation model is missing:[/] {segmentation.MODEL_NAME} (about 16 MB)\n"
                  f"[dim]{segmentation.MODEL_URL}[/]")
    if not Confirm.ask("[bold #ff66b2]Download it once from Google?[/]", console=console, default=True):
        return False
    try:
        with console.status("[#ff2d75]Downloading model...", spinner="hearts"):
            segmentation.download_model(MODEL)
        return True
    except (OSError, http.client.HTTPException) as e:
        console.print(f"[red]Download failed:[/] {escape(str(e))}")
        return False


def prepare(path: Path, cfg: dict, use_ai: bool, dash: dashboard.Dashboard) -> Renderer:
    height = cfg["canvas_height"]
    dash.add("step", "Initializing HeartFlow...")
    dash.add("ok", f"Loading image: {path.name}")
    rgb = load_image(path, round(height * 1.25), round(height * 0.92))
    wide, tall = image_size(path)
    dash.details.update({"Image": path.name, "Resolution": f"{wide} × {tall}"})
    dash.add("ok", f"Image loaded ({wide} × {tall})")
    person = None
    if use_ai:
        dash.add("step", "Preparing segmentation model...")
        try:
            person, face = segmentation.segment_ai(rgb, MODEL)
        except Exception as e:  # any native model failure falls back
            dash.add("warn", f"AI model failed: {e}")
    used_ai = person is not None
    if not used_ai:
        dash.add("warn", "Basic (non-AI) outline: expect it to be rougher")
        person, face = segmentation.segment_grabcut(rgb)
    sil = analyze(rgb, person, face)
    if used_ai:
        confidence = float(person[sil.mask].mean())
        dash.details["Silhouette"] = f"Detected ({confidence:.2f})"
        dash.add("ok", f"Person detected (confidence: {confidence:.2f})")
    else:
        dash.details["Silhouette"] = "Basic outline"
    dash.add("ok", "Mask created successfully")
    dash.add("step", "Creating heart particles...")
    width = max(rgb.shape[1] + height // 8, height * 3 // 4)
    particles = generate(sil, (width + width % 2, height), cfg["particle_count"], cfg["tint"], cfg["seed"])
    count = len(particles.target)
    dash.details["Heart Particles"] = f"{count:,}"
    dash.add("ok", f"{count:,} particles generated")
    renderer = Renderer(particles, sil.mask)
    dash.add("step", "Starting animation engine...")
    return renderer


@contextlib.contextmanager
def on_screen(dash: dashboard.Dashboard):
    """Full-screen dashboard in a terminal, plain log lines otherwise."""
    if not console.is_terminal:
        yield
        return
    with Live(dash, console=console, screen=True, auto_refresh=False) as live:
        dash.live = live
        try:
            yield
        finally:
            dash.live = None


def surface_rgb(surface) -> np.ndarray:
    return pygame.surfarray.array3d(surface).swapaxes(0, 1)


def pressed_keys(events, terminal: bool) -> list:
    """Key names from the animation window and from the terminal, spelled the same way."""
    names = {"space": " ", "escape": "esc"}
    keys = [names.get(n, n) for n in (pygame.key.name(e.key) for e in events if e.type == pygame.KEYDOWN)]
    while terminal and msvcrt.kbhit():
        keys.append(menu.read_key())
    return keys


def open_window(size, fullscreen):
    if fullscreen:
        return pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    scale = min(1, desk_w * 0.9 / size[0], desk_h * 0.85 / size[1])
    return pygame.display.set_mode((round(size[0] * scale), round(size[1] * scale)), pygame.RESIZABLE)


def present(screen, canvas):
    sw, sh = screen.get_size()
    scale = min(sw / canvas.get_width(), sh / canvas.get_height())
    size = (round(canvas.get_width() * scale), round(canvas.get_height() * scale))
    image = canvas if size == canvas.get_size() else pygame.transform.smoothscale(canvas, size)
    screen.fill((0, 0, 0))
    screen.blit(image, ((sw - size[0]) // 2, (sh - size[1]) // 2))
    pygame.display.flip()


def output_stem(image: Path, mode: str) -> Path:
    return ROOT / "output" / f"{image.stem}_{mode}_{datetime.now():%Y%m%d_%H%M%S}"


def save(renderer, mode, image, cfg, dash, screen) -> tuple:
    """Export with progress on the dashboard; Esc/Q or closing the window cancels."""
    stem = output_stem(image, mode)
    dash.output = f"output/{stem.name}.mp4"
    dash.status = "Exporting video..."
    dash.result = False
    dash.stats = {}
    dash.add("step", "Exporting MP4 / GIF / PNG" + (" (Esc cancels)" if screen else " (Ctrl+C cancels)"))

    def on_frame(surface, done, total):
        dash.percent = done / total
        if done == total:
            dash.status = "Encoding GIF..."
        if dash.live and (done % 15 == 0):
            dash.frame = surface_rgb(surface)
        dash.refresh()
        if screen is None or (done % 3 and done < total):
            return True
        events = pygame.event.get()
        if any(e.type == pygame.QUIT for e in events) or {"esc", "q"} & set(pressed_keys(events, bool(dash.live))):
            return False
        present(pygame.display.get_surface(), surface)
        return True

    try:
        paths = export(renderer, mode, stem, cfg["export_fps"], cfg["gif_fps"], cfg["gif_width"], on_frame, cfg["speed"])
    except Exception as e:  # disk full, ffmpeg failure: report and keep the preview alive
        dash.add("warn", f"Export failed: {e}")
        return ()
    dash.add("ok" if paths else "warn", f"Saved {stem.name} (.mp4 .gif .png)" if paths else "Export cancelled")
    if paths:
        dash.show_result(paths[1])
    return paths or ()


def status_text(t: float, mode: str) -> str:
    if t >= anim.DONE:
        return "Portrait Complete"
    if mode == "vortex" and t < anim.UNWIND[0]:
        return "Heart Beating..." if t < anim.FOLD[0] else "Folding Inward..."
    if mode != "vortex" and t < anim.DEPART:
        return "Tracing Silhouette..." if t >= anim.TRACE[0] else "Hearts Floating..."
    return "Hearts Assembling..."


def play(renderer: Renderer, image: Path, mode: str, cfg: dict, dash: dashboard.Dashboard):
    pygame.display.init()
    fullscreen = cfg["fullscreen"]
    screen = open_window(renderer.size, fullscreen)
    canvas = pygame.Surface(renderer.size, 0, 32)
    clock = pygame.time.Clock()
    t, paused, running, saved, auto_saved = 0.0, False, True, (), False
    particles = renderer.p
    total = len(particles.target)
    last_stats, phase = 0.0, ""

    while running:
        dt = min(clock.tick(cfg["fps"]) / 1000, 0.1)
        want_save = False
        events = pygame.event.get()
        running = not any(e.type == pygame.QUIT for e in events)
        for key in pressed_keys(events, bool(dash.live)):
            if key in ("esc", "q"):
                running = False
            elif key == " ":
                paused = not paused
            elif key == "r":
                t, paused, dash.result = 0.0, False, False
            elif key == "m" or key in ("1", "2", "3", "4", "5"):
                index = anim.MODES.index(mode) + 1 if key == "m" else int(key) - 1
                mode = anim.MODES[index % len(anim.MODES)]
                t, paused, saved, auto_saved, dash.result = 0.0, False, (), False, False
            elif key == "f":
                fullscreen = not fullscreen
                screen = open_window(renderer.size, fullscreen)
            elif key == "s":
                want_save = True
            elif key == "o" and saved:
                os.startfile(saved[1])  # the full-quality video in the default player
        if not running:
            break
        if not paused:
            t += dt * cfg["speed"]  # t is animation time, not wall time
        if auto_saved and t > anim.DURATION + 1:
            t = 0.0  # rendered: keep replaying the full-quality animation in the window
        started = time.perf_counter()
        renderer.draw(canvas, t, mode)
        screen = pygame.display.get_surface()
        present(screen, canvas)
        ms = (time.perf_counter() - started) * 1000
        pygame.display.set_caption(f"HeartFlow | Heart {mode.title()} | {clock.get_fps():.0f} FPS"
                                   + (" | paused" if paused else ""))

        status = status_text(t, mode)
        dash.details["Animation Mode"] = f"Heart {mode.title()}"
        if status != phase and not dash.result:  # replays are not logged
            phase = status
            dash.add("heart", status)

        if not auto_saved and t >= anim.DURATION:
            auto_saved = want_save = True
        if want_save:
            saved = save(renderer, mode, image, cfg, dash, screen) or saved
            clock.tick()

        if dash.result:
            dash.refresh(every=1 / dashboard.PREVIEW_FPS)
        if dash.live and (want_save or time.perf_counter() - last_stats > 0.33):
            last_stats = time.perf_counter()
            xy = anim.state(particles, t, mode)[0]
            landed = int((np.abs(xy - particles.target).max(axis=1) < 0.5).sum())
            dash.percent = 1.0 if dash.result else landed / total
            dash.status = "Paused" if paused else "Render Complete" if dash.result else status
            dash.stats = {"Progress": f"{landed:,} / {total:,} hearts",
                          "Elapsed": f"00:00:{int(min(t, anim.DONE) / cfg['speed']):02}  |  ETA 00:00:{int(np.ceil(max(anim.DONE - t, 0) / cfg['speed'])):02}",
                          "Rendering": f"{clock.get_fps():.0f} FPS | {ms:.0f} ms/frame"}
            if not dash.result:  # once saved, the preview keeps showing the output
                dash.frame = surface_rgb(canvas)
            if not dash.result:  # a looping result redraws itself above
                dash.refresh(force=True)
    pygame.display.quit()
    return saved


def hold_result(dash: dashboard.Dashboard, video: Path):
    """Loops the finished video until the user leaves."""
    dash.hint = "  |  O opens it, Enter returns"
    while True:
        dash.refresh(every=1 / dashboard.PREVIEW_FPS)
        while msvcrt.kbhit():
            key = menu.read_key()
            if key in ("enter", "esc", "q"):
                return
            if key == "o":
                os.startfile(video)
        time.sleep(0.03)


def run_panel(cfg: dict, use_ai: bool):
    """The interactive page: choose, run, come back."""
    panel = menu.Menu(ROOT / "input", cfg["mode"], cfg["particle_count"], cfg["tint"], cfg["fullscreen"])
    panel.folder.mkdir(exist_ok=True)
    while True:
        action = menu.run(panel, dashboard.header(), console)
        if action == "quit":
            return
        if action == "folder":
            (ROOT / "output").mkdir(exist_ok=True)
            os.startfile(ROOT / "output")
            continue
        cfg.update(mode=panel.mode, particle_count=panel.hearts, tint=panel.tint, fullscreen=panel.fullscreen)
        image = panel.photo
        dash = dashboard.Dashboard(console)
        dash.details["Animation Mode"] = f"Heart {panel.mode.title()}"
        try:
            with on_screen(dash):
                renderer = prepare(image, cfg, use_ai, dash)
                if action == "start":
                    paths = play(renderer, image, panel.mode, cfg, dash)
                else:
                    paths = save(renderer, panel.mode, image, cfg, dash, None)
                    if paths and dash.live:  # hold the result on screen until the user has seen it
                        hold_result(dash, paths[1])
            if paths:
                panel.message = f"Saved {paths[1].name} (+ PNG, GIF) in output/"
            elif action == "export":
                panel.message = "Export failed or was cancelled."
        except ValueError as e:
            panel.message = str(e)
        except KeyboardInterrupt:
            panel.message = "Cancelled."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="skip the menu and use this photo")
    parser.add_argument("--mode", choices=anim.MODES)
    parser.add_argument("--export-only", action="store_true", help="no window: render files into output/ and exit")
    args = parser.parse_args()
    if args.export_only and not args.image:
        parser.error("--export-only needs --image")

    banner(animate=console.is_terminal and not args.export_only)
    cfg = load_config()
    pygame.init()
    use_ai = ensure_model()
    image = args.image
    try:
        if image is None:
            if not (sys.stdin.isatty() and console.is_terminal):
                console.print("[red]The control panel needs a real terminal. Use --image <photo> instead.[/]")
                return 1
            run_panel(cfg, use_ai)
        else:
            mode = args.mode or cfg["mode"]
            dash = dashboard.Dashboard(console)
            dash.details["Animation Mode"] = f"Heart {mode.title()}"
            try:
                with on_screen(dash):
                    renderer = prepare(image, cfg, use_ai, dash)
                    if args.export_only:
                        paths = save(renderer, mode, image, cfg, dash, None)
                    else:
                        paths = play(renderer, image, mode, cfg, dash)
            except ValueError as e:
                console.print(f"[red]{escape(str(e))}[/]")
                return 1
            for p in paths:
                console.print(f"[bold white]Saved[/] {escape(str(p))}")
            if args.export_only and not paths:
                console.print("[red]Export failed or was cancelled.[/]")
                return 1
    except (KeyboardInterrupt, EOFError):
        console.print()
    finally:
        pygame.quit()
    console.print("[#ff66b2]♥ Goodbye from HeartFlow ♥[/]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
