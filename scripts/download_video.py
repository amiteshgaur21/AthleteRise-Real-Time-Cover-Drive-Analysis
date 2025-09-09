#!/usr/bin/env python3
"""Helper script to download a video from YouTube via yt-dlp."""
import argparse
from pathlib import Path
from cover_drive_analysis_realtime import download_youtube

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('url', type=str, help='YouTube URL')
    ap.add_argument('--out', type=str, default='data', help='Output directory')
    args = ap.parse_args()
    p = download_youtube(args.url, Path(args.out))
    print('Saved to', p)
