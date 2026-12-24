<div align="center">

# 💗 HeartFlow 💗

### *Your image, reborn in a flow of hearts.*

**Live Heart Mosaic Portrait Animation Generator**

![Python](https://img.shields.io/badge/Python-3.13-ff4fa3?style=for-the-badge&logo=python&logoColor=white)
![Windows](https://img.shields.io/badge/Windows-10%20%7C%2011-d84bff?style=for-the-badge)
![Pygame](https://img.shields.io/badge/Pygame-live%20render-39d5ff?style=for-the-badge)
![MediaPipe](https://img.shields.io/badge/MediaPipe-AI%20silhouette-ff2d75?style=for-the-badge)
![Local](https://img.shields.io/badge/runs-locally-7dff6a?style=for-the-badge)
[![License: MIT](https://img.shields.io/badge/License-MIT-ffd23f?style=for-the-badge)](LICENSE)

<img src="docs/demo.gif" alt="A beating heart of pink dust folds inward, then unwinds into a portrait made of hearts" width="340">

</div>

---

## ✨ What it does

Drop a portrait into `input/`. HeartFlow finds the person, places thousands of tiny **3D hearts** inside the
silhouette, animates them into place and saves the result as **MP4**, **GIF** and **PNG**.

<div align="center">
<img src="docs/mosaic.png" alt="Finished heart mosaic portrait" width="420">
</div>

## 🌀 Five animation modes

<img src="docs/modes.png" alt="Frames from the Vortex, Rain, Spiral, Explosion and Flow modes">

| Mode | Key | What you see |
| :--- | :---: | :--- |
| 💗 **Vortex** *(default)* | `1` | A beating heart of pink dust folds into its centre, then unwinds into the portrait |
| 🌧️ **Rain** | `2` | Hearts rise, then fall from the top into place |
| 🌀 **Spiral** | `3` | Hearts swirl in toward their targets |
| 💥 **Explosion** | `4` | Hearts gather, burst apart and reform |
| 🌊 **Flow** | `5` | Hearts stream in from the screen edges |

## 🚀 Quick start

**1. Get the code**

```powershell
git clone https://github.com/Arunachalam101/Heartflow.git
```

```powershell
cd Heartflow
```

**2. Install (once)**

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
```

**3. Add a photo and run**

```powershell
mkdir input -Force
```

Copy a JPG, JPEG, PNG or WebP photo into `input/`, then:

```powershell
python main.py
```

`main.py` switches to the `.venv` by itself. FFmpeg comes with `imageio-ffmpeg`, so there is nothing else to install.

On first run HeartFlow asks to download the segmentation model (about 16 MB, from Google's MediaPipe storage)
into `assets/`. After that it works offline. If you decline, or the model fails, it falls back to a rougher
non-AI outline.

## 🎛️ The terminal

A **control panel** opens first: arrow keys choose the photo, mode, number of hearts, pink tint and
fullscreen. **Enter** starts, **R** rescans `input/`, **Q** quits.

While an animation runs, a neon **dashboard** shows the process log, image details, progress and a live preview.
After rendering, the preview loops the video and the animation window replays it at full quality.
Maximise the terminal to get the biggest preview.

## 🎮 Controls

| Key | Action |
| :---: | :--- |
| `Space` | Pause / resume |
| `R` | Restart |
| `1` – `5`, `M` | Change mode |
| `F` | Fullscreen |
| `S` | Save now |
| `O` | Open the saved video |
| `Esc`, `Q` | Back to the control panel (during export: cancel) |

**Without a window:**

```powershell
.\.venv\Scripts\python main.py --image input\yourphoto.jpg --mode spiral --export-only
```

## ⚙️ Settings (`config.json`)

| Key | Meaning |
| :--- | :--- |
| `canvas_height` | Output height in pixels |
| `particle_count` | Approximate number of hearts. Lower it if the animation stutters |
| `tint` | 0 = photo colours, 1 = pure rose pink |
| `mode` | Default mode |
| `speed` | Animation speed: 1 = original, 0.6 = default (slower), 0.25 to 2 |
| `fps`, `export_fps` | Preview and video frame rates |
| `gif_width`, `gif_fps` | GIF size |
| `fullscreen` | Start fullscreen |
| `seed` | Changes the heart layout |

## 🧠 How it works

```mermaid
flowchart LR
    A[📷 Photo] --> B[🔍 AI silhouette<br>MediaPipe]
    B --> C[📐 Detail and colour maps<br>OpenCV]
    C --> D[💗 Heart particles<br>NumPy]
    D --> E[🎬 Live animation<br>Pygame]
    E --> F[📁 MP4 · GIF · PNG<br>FFmpeg]
```

Hearts are smaller and denser around the face and edges, so the person stays recognisable. The finished
portrait is clipped to the silhouette, so no heart lands outside it.

## 🗂️ Project layout

```text
main.py                 entry point, playback and export control
src/
  image_loader.py       read and resize photos
  segmentation.py       person mask
  silhouette.py         mask cleanup, detail map, outline
  particle_engine.py    heart placement and colour
  animation_engine.py   the five modes
  renderer.py           3D heart sprites and glow
  video_exporter.py     PNG, MP4, GIF
  menu.py               control panel
  dashboard.py          live terminal dashboard
config.json             settings
test_heartflow.py       self-check
LICENSE                 MIT
```

## 💡 Tips for the best portrait

One clear subject, head and shoulders, good light, face large in the frame.

## ✅ Self-check

```powershell
.\.venv\Scripts\python test_heartflow.py
```

## 🔒 Privacy

Photos are processed on your PC. `input/` and `output/` are git-ignored, so your pictures are not committed.

## 📄 License

Released under the [MIT License](LICENSE).

---

<div align="center">

Demo portrait: Grace Hopper, U.S. Navy photograph (public domain).

**Made with 💗 by [Arunachalam101](https://github.com/Arunachalam101)**

</div>
