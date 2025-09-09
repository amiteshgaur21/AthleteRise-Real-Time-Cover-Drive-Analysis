#!/usr/bin/env python3
"""Real-Time Cover Drive Analysis (full video processing).

- Downloads or opens a video
- Runs MediaPipe Pose per-frame
- Computes live biomechanics metrics
- Draws overlays and feedback cues
- Writes annotated video + evaluation.json
- Exports optional metrics plot

Usage:
  python cover_drive_analysis_realtime.py --youtube https://youtube.com/shorts/vSX3IRxGnNY
  python cover_drive_analysis_realtime.py --video path/to/local.mp4

This script follows the AthleteRise assignment requirements.
"""

import os, sys, time, json, argparse, math
from pathlib import Path
from typing import Dict, Optional, List

import cv2
import numpy as np
import yaml
from tqdm import tqdm

# Local utils
from utils.pose import extract_keypoints
from utils.metrics import front_elbow_angle, spine_lean_deg, head_over_knee_xnorm, front_foot_direction_deg
from utils.drawing import draw_pose, put_texts, cue_text
from evaluate import compute_scores

def download_youtube(url: str, out_dir: Path) -> Path:
    """Download the best MP4 from YouTube using yt-dlp. Returns local path."""
    try:
        from yt_dlp import YoutubeDL
    except Exception as e:
        raise RuntimeError("yt-dlp is required for --youtube; install via pip.") from e

    out_dir.mkdir(parents=True, exist_ok=True)
    ydl_opts = {
        'format': 'mp4/bestaudio/best',
        'outtmpl': str(out_dir / '%(title)s.%(ext)s'),
        'noplaylist': True,
        'quiet': True,
        'no_warnings': True,
        'merge_output_format': 'mp4'
    }
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info)
        # Ensure mp4
        if not filename.endswith('.mp4'):
            base = os.path.splitext(filename)[0]
            alt = base + '.mp4'
            if os.path.exists(alt):
                filename = alt
        return Path(filename)

class EMA:
    def __init__(self, alpha: float = 0.2):
        self.a = float(alpha)
        self.v = None
    def update(self, x: Optional[float]):
        if x is None:
            return self.v
        if self.v is None:
            self.v = float(x)
        else:
            self.v = self.a*float(x) + (1.0 - self.a)*self.v
        return self.v

def parse_args():
    p = argparse.ArgumentParser(description='Real-Time Cover Drive Analysis')
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--youtube', type=str, help='YouTube URL of the video')
    src.add_argument('--video', type=str, help='Path to a local video file')
    p.add_argument('--output_dir', type=str, default='output', help='Directory for outputs')
    p.add_argument('--config', type=str, default='config.yaml', help='Path to config.yaml')
    p.add_argument('--handed', type=str, default=None, choices=['right','left'], help='Override batter handedness')
    p.add_argument('--show', action='store_true', help='Show a preview window while processing')
    return p.parse_args()

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def main():
    args = parse_args()
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    handed = args.handed or cfg['general'].get('batter_handedness', 'right')
    target_width = cfg['general'].get('target_width', None)
    fps_cap = cfg['general'].get('fps_cap', None)
    min_vis = cfg['general'].get('min_visibility', 0.5)
    alpha = cfg['general'].get('smoothing_alpha', 0.2)
    write_plot = bool(cfg['general'].get('write_metrics_plot', True))
    log_fps = bool(cfg['general'].get('console_fps_log', True))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Source video
    if args.youtube:
        print('[INFO] Downloading video from YouTube ...')
        video_path = download_youtube(args.youtube, Path('data'))
    else:
        video_path = Path(args.video)
        if not video_path.exists():
            print(f'[ERROR] Video path not found: {video_path}')
            sys.exit(1)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print('[ERROR] Failed to open video.')
        sys.exit(1)

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = 1.0
    ow, oh = src_w, src_h
    if target_width and target_width > 0 and src_w != target_width:
        scale = float(target_width) / float(src_w)
        ow = int(round(src_w * scale))
        oh = int(round(src_h * scale))

    out_fps = float(min(src_fps, fps_cap)) if fps_cap else float(src_fps)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video = out_dir / 'annotated_video.mp4'
    writer = cv2.VideoWriter(str(out_video), fourcc, out_fps, (ow, oh))

    # MediaPipe Pose
    import mediapipe as mp
    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # Metric storage
    elbow_series: List[Optional[float]] = []
    spine_series: List[Optional[float]] = []
    headx_series: List[Optional[float]] = []
    foot_series:  List[Optional[float]] = []

    # Smoothed live values
    ema_elbow = EMA(alpha); ema_spine = EMA(alpha); ema_headx = EMA(alpha); ema_foot = EMA(alpha)

    M = cfg['metrics']
    frame_idx = 0
    t0 = time.time()
    total_processed = 0

    try:
        pbar = tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), desc='Processing', unit='frame')
    except Exception:
        pbar = None

    while True:
        ok, frame = cap.read()
        if not ok: break
        total_processed += 1

        if scale != 1.0:
            frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        # Draw pose
        if results and results.pose_landmarks:
            draw_pose(frame, results)

        # Extract keypoints
        kpts = extract_keypoints(results, ow, oh, min_vis=min_vis) if results else {}

        # Metrics
        elbow = front_elbow_angle(kpts, handed) if kpts else None
        spine = spine_lean_deg(kpts) if kpts else None
        headx = head_over_knee_xnorm(kpts, handed, ow) if kpts else None
        footd = front_foot_direction_deg(kpts, handed) if kpts else None

        elbow_series.append(elbow if elbow is not None else np.nan)
        spine_series.append(spine if spine is not None else np.nan)
        headx_series.append(headx if headx is not None else np.nan)
        foot_series.append(footd if footd is not None else np.nan)

        # Smooth for live display
        s_elbow = ema_elbow.update(elbow)
        s_spine = ema_spine.update(spine)
        s_headx = ema_headx.update(headx)
        s_foot  = ema_foot.update(footd)

        # Cues
        elbow_ok = (s_elbow is not None) and (M['elbow_angle_deg_good'][0] <= s_elbow <= M['elbow_angle_deg_good'][1])
        spine_ok = (s_spine is not None) and (M['spine_lean_deg_good'][0] <= s_spine <= M['spine_lean_deg_good'][1])
        head_ok  = (s_headx is not None) and (s_headx <= M['head_over_knee_x_norm_max'])
        foot_ok  = (s_foot  is not None) and (M['foot_direction_deg_good'][0] <= s_foot <= M['foot_direction_deg_good'][1])

        lines = []
        lines.append(f'Elbow: {s_elbow:.1f}°' if s_elbow is not None else 'Elbow: N/A')
        lines.append(f'Spine: {s_spine:.1f}°' if s_spine is not None else 'Spine: N/A')
        lines.append(f'Head/Knee X: {s_headx:.3f}' if s_headx is not None else 'Head/Knee X: N/A')
        lines.append(f'Foot Dir: {s_foot:.1f}°' if s_foot is not None else 'Foot Dir: N/A')
        lines.append(cue_text(elbow_ok, 'Good elbow elevation', 'Raise/lower front elbow'))
        lines.append(cue_text(head_ok,  'Head over front knee',  'Head not over front knee'))
        lines.append(cue_text(spine_ok, 'Balanced spine lean',  'Control spine lean'))
        lines.append(cue_text(foot_ok,  'Foot direction ok',    'Adjust front foot angle'))

        put_texts(frame, lines, org=(10, 30))

        if args.show:
            cv2.imshow('Annotated', frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        writer.write(frame)
        frame_idx += 1
        if pbar: pbar.update(1)

    cap.release(); writer.release()
    if args.show:
        try: cv2.destroyAllWindows()
        except: pass

    elapsed = time.time() - t0
    fps = total_processed / max(1e-6, elapsed)
    if log_fps:
        print(f'[INFO] Processed {total_processed} frames in {elapsed:.2f}s -> {fps:.2f} FPS')

    # Compute final scores & feedback
    metrics = {
        'elbow_angle': elbow_series,
        'spine_lean': spine_series,
        'head_over_knee_x': headx_series,
        'foot_dir': foot_series
    }
    result = compute_scores(metrics, cfg)

    # Save evaluation
    evaluation_path = out_dir / 'evaluation.json'
    with open(evaluation_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'[OK] Saved: {evaluation_path}')

    # Optional: plot metrics
    if write_plot:
        try:
            import matplotlib.pyplot as plt
            t = np.arange(len(elbow_series)) / max(out_fps, 1)
            plt.figure(figsize=(10,4))
            plt.plot(t, elbow_series, label='Elbow angle (deg)')
            plt.plot(t, spine_series, label='Spine lean (deg)')
            plt.xlabel('Time (s)'); plt.ylabel('Degrees'); plt.title('Elbow & Spine vs Time'); plt.legend()
            plot_path = out_dir / 'metrics_plot.png'
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f'[OK] Saved: {plot_path}')
        except Exception as e:
            print('[WARN] Failed to write metrics plot:', e)

    print(f'[OK] Annotated video: {out_video}')

if __name__ == '__main__':
    main()
