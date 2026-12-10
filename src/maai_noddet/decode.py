"""From per-frame nod probabilities to nod segments.

Offline segments follow the evaluation protocol of the paper:
the 25 Hz probabilities are put on a 30 fps grid, thresholded, smoothed by a majority vote over 11 frames, and
runs of 5 frames (0.17 s) or less are dropped.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import FPS

GRID_FPS = 30.0


@dataclass
class Segment:
    start: float  # seconds
    end: float  # seconds
    score: float  # highest nod probability inside the segment

    @property
    def duration(self):
        return self.end - self.start


def to_grid(p25, fps=GRID_FPS):
    """25 Hz values -> `fps` grid (each grid frame takes the model frame that covers it)."""
    n = int(len(p25) * fps / FPS)
    return p25[np.minimum((np.arange(n) * FPS / fps).astype(int), len(p25) - 1)]


def majority(binary, half):
    if half == 0 or len(binary) <= 2 * half:
        return binary.astype(bool)
    return np.convolve(binary.astype(int), np.ones(2 * half + 1, int), mode="same") > half


def runs(binary):
    """Inclusive (start, end) frame indices of the runs of True."""
    y = np.concatenate([[0], binary.astype(np.int8), [0]])
    d = np.diff(y)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def segments(p25, threshold=0.5, smooth=5, min_frames=6, fps=GRID_FPS):
    """Nod segments of a whole recording. smooth: half-width of the majority vote (frames at `fps`);
    min_frames: shortest kept segment (frames at `fps`)."""
    p = to_grid(np.asarray(p25, np.float32), fps)
    b = majority(p >= threshold, smooth)
    out = []
    for s, e in runs(b):
        if e - s + 1 >= min_frames:
            out.append(Segment(start=s / fps, end=(e + 1) / fps, score=float(p[s:e + 1].max())))
    return out
