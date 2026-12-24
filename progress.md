# Progress

## In Progress / Uncommitted


### 2026-12-24
- Built v1. `test_heartflow.py` passes; export and live window verified on `input/sample_portrait.jpg` (8.5k hearts: 30-47 FPS in flight, ~60 on the finished portrait); `python main.py` run end to end in a real terminal. Vault mirror skipped: no git repo or manifest the sync script recognises.
- Not hand-tested: real keyboard feel, fullscreen appearance, non-portrait and multi-person photos.
- Added `vortex` mode (now default) and rose-pink palette, copied from the user's screen recording; rendered frames and export checked, live window not re-run.
- Hearts are now shaded 3D sprites; glow/vortex maths sped up (benchmark ~40+ FPS in flight, offscreen).
- `python main.py` now opens an arrow-key control screen (src/menu.py); logic tested and screen checked in a real terminal, keys scripted rather than hand-pressed.
- Run screen is now a neon dashboard (src/dashboard.py) based on the user's mock-up; keys work from terminal and window. Checked in a real terminal; keys tested by script only.
- Live Preview now shows the saved output after export (bigger panel); panel "Export video only" waits for Enter.
- Result preview loops the saved MP4 with quarter-block rendering; O opens the video in the default player.
- `speed` setting (default 0.6, ~25 s video); after export the animation window replays at full quality.
- Added MIT LICENSE (holder: Arunachalam101).
