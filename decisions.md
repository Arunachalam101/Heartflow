# Decisions

## 2026-12-24 — Segmentation model
**Chose:** MediaPipe Tasks `selfie_multiclass_256x256` (downloaded to assets/ after asking), GrabCut fallback.
**Because:** one model gives both the person mask and the face region; mediapipe 1.5 has no `mp.solutions`.

## 2026-12-24 — Animation is a pure function of time
**Chose:** `animation_engine.state(particles, t, mode)`; preview and export share `Renderer.draw`.
**Because:** export matches the preview even when live FPS drops.

## 2026-12-24 — Quantised sprite cache
**Chose:** 96-colour palette, 15° tilt steps, 4 alpha levels.
**Because:** continuous values meant constant cache misses (~5 FPS); now 30-47 FPS in flight, ~60 finished.

## 2026-12-24 — FFmpeg via imageio-ffmpeg
**Because:** no system FFmpeg needed.

## 2026-12-24 — Recording design as a fifth mode
**Chose:** new `vortex` mode plus rose ramp (`tint` 0.85); the four spec modes stay.
**Because:** adds the look without dropping required features.
