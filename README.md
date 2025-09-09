# AthleteRise – Real-Time Cover Drive Analysis

This repository processes a **full cricket video** in real time, runs **pose estimation** frame-by-frame, overlays **live biomechanics metrics** and **coaching cues**, and exports an **annotated video** plus a **final evaluation.json** with 5 category scores + feedback.

> Assignment video (example): `https://youtube.com/shorts/vSX3IRxGnNY`

---

## 🧱 Project Structure

```
athlete_rise_cover_drive/
├── cover_drive_analysis_realtime.py   # Main script
├── evaluate.py                        # Final scoring + feedback
├── utils/
│   ├── geometry.py                    # Geometry helpers
│   ├── metrics.py                     # Per-frame biomechanical metrics
│   └── pose.py                        # MediaPipe keypoint extraction
├── utils/drawing.py                   # Pose & overlay helpers
├── config.yaml                        # Thresholds & settings
├── requirements.txt                   # Python deps
├── scripts/
│   └── download_video.py              # Optional YouTube downloader
├── data/                              # Downloads go here (if using --youtube)
├── output/                            # Annotated video + evaluation.json
└── README.md
```

---

## 🔧 1) Setup

1. **Python 3.12**
2. Create & activate a virtualenv (optional but recommended).
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## ▶️ 2) Run (Full Video → Annotated Output)

- **Option A: YouTube URL (auto-download)**

  ```bash
  python cover_drive_analysis_realtime.py --youtube https://youtube.com/shorts/vSX3IRxGnNY --output_dir output
  ```
- **Option B: Local video file**

  ```bash
  python cover_drive_analysis_realtime.py --video /path/to/video.mp4 --output_dir output
  ```

Optional flags:

- `--handed {right,left}` – override batter handedness (default in `config.yaml` is right-handed).
- `--show` – preview window while processing (Esc to quit).
- `--config config.yaml` – custom thresholds & settings.

Outputs (written to `./output`):

- `annotated_video.mp4` – full-length video with pose skeleton and live metric readouts
- `evaluation.json` – category scores + 1–2 lines of feedback per category
- `metrics_plot.png` – elbow & spine timeline (bonus)

---

## 📐 Metrics (per frame)

- **Front elbow angle**: shoulder–elbow–wrist at the **front arm** (left for right-handed, right for left-handed).
- **Spine lean**: angle of (hip→shoulder) vector vs *vertical* (y-up).
- **Head-over-knee**: normalized horizontal gap between **head** and **front knee**.
- **Front foot direction**: angle of (ankle→toe) vs image x-axis (creases surrogate).

Live overlays display current values and short cues:

- `✅ Good elbow elevation` / `❌ Raise/lower front elbow`
- `✅ Head over front knee` / `❌ Head not over front knee`
- `✅ Balanced spine lean` / `❌ Control spine lean`
- `✅ Foot direction ok` / `❌ Adjust front foot angle`

All thresholds are tweakable in `config.yaml`.

---

## 🧮 Final Shot Evaluation (end of video)

Saved into `output/evaluation.json` with **5 categories**, each scored **1–10**:

- Footwork
- Head Position
- Swing Control
- Balance
- Follow-through

Each category includes **1–2 lines of actionable feedback**. Scoring is rule-based using medians and stability of the above metrics.

---

## ⚙️ Notes, Assumptions & Limitations

- We use **MediaPipe Pose** for speed and portability; occlusions or extreme camera angles may reduce accuracy.
- The **“front” side** is inferred from `batter_handedness`. Set `--handed` if detection looks flipped.
- **Head-over-knee** uses horizontal alignment as a surrogate; true 3D alignment needs depth/camera calibration.
- **Foot direction vs crease** is approximated with the image x-axis; adjust thresholds to your setup.
- FPS is logged to console; for real-time goals, reduce `target_width` and/or cap FPS in `config.yaml`.

---

## 🏅 Optional Bonuses (implemented or easy to extend)

- ✅ **Temporal smoothness plot** (`metrics_plot.png`)
- ✅ **Real-time performance log (FPS)**
- ✅ **Modular function design** (easy to wrap `analyze_video(path)` in future)
- ⏳ Phase segmentation / contact detection / bat tracking are **not** included but stubs can be added.

---

## 🔁 Repro Checklist

- Processes entire video → **one** annotated output video
- Shows overlays with at least **three** live metrics
- Produces **evaluation.json** with 5 category scores + feedback
- Handles missing joints gracefully (N/A and continues)
- Clear setup & run instructions (this README)

---

## 🚀 Tips

- If MediaPipe quality is low, try `model_complexity=2` (slower) in the main script.
- For different camera layouts, tune `config.yaml` ranges (elbow/spine/foot/head).
- Use a stable 30+ FPS source if possible for smoother overlays.
