from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
import imageio
import numpy as np
from PIL import Image


def _uniform_indices(total: int, count: int) -> np.ndarray:
    if total <= 0:
        return np.array([], dtype=np.int64)
    count = max(1, min(count, total))
    return np.linspace(0, total - 1, num=count, dtype=np.int64)


def sample_frames_pil(video_path: str | Path, num_frames: int) -> List[Image.Image]:
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = set(_uniform_indices(total_frames, num_frames).tolist())
    frames: List[Image.Image] = []
    current = 0
    ok = True
    while ok and len(frames) < len(idxs):
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if current in idxs:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
        current += 1
    cap.release()
    return frames


def sample_frames_np(video_path: str | Path, num_frames: int) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = set(_uniform_indices(total_frames, num_frames).tolist())
    frames: List[np.ndarray] = []
    current = 0
    ok = True
    while ok and len(frames) < len(idxs):
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if current in idxs:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
        current += 1
    cap.release()
    return frames


def write_video(frames: List[np.ndarray], output_path: str | Path, fps: int = 8) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out), frames, fps=fps)
