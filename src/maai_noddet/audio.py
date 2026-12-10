"""Speech input: Mimi latents (Kyutai, CC-BY 4.0) at 12.5 Hz, one latent per two model frames.

The models were trained on close-talk recordings normalised to a fixed active speech level, so input audio is
scaled to that level: over the whole recording offline, and with a running estimate (AGC) online.
"""
from __future__ import annotations

from math import gcd

import numpy as np
import torch

MIMI_RATE = 24000
MIMI_DIM = 512
TARGET_LEVEL = 0.0629  # active speech level (RMS of the loudest 10% of 40 ms frames) of the training audio


def active_level(x, top=0.1, hop=MIMI_RATE // 25):
    """RMS over the loudest `top` fraction of 40 ms frames."""
    n = len(x) // hop
    if n == 0:
        return 0.0
    e = np.sort((x[:n * hop].reshape(n, hop) ** 2).mean(1))
    return float(np.sqrt(e[-max(1, int(n * top)):].mean()))


def resample(x, rate, target=MIMI_RATE):
    from scipy.signal import resample_poly
    if rate == target:
        return x.astype(np.float32)
    d = gcd(int(rate), target)
    return resample_poly(x, target // d, int(rate) // d).astype(np.float32)


def load_mimi(device="cpu"):
    """Mimi encoder of moshi (downloads the weights from kyutai's Hugging Face repository on first use)."""
    from huggingface_hub import hf_hub_download
    from moshi.models import loaders
    return loaders.get_mimi(hf_hub_download(loaders.DEFAULT_REPO, loaders.MIMI_NAME), device=device).eval()


def read_wav(path, channel=None):
    """Mono float32 at 24 kHz. channel: index of the channel to use (default: mean of all channels)."""
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x[:, channel] if channel is not None else x.mean(1)
    return resample(x, sr)


@torch.inference_mode()
def encode_recording(mimi, x, n_frames, device="cpu", chunk=64):
    """Whole recording (24 kHz mono) -> (ceil(n_frames / 2), 512) latents aligned to the model frames.
    The level is normalised over the whole recording."""
    x = x * TARGET_LEVEL / max(active_level(x), 1e-6)
    fs = mimi.frame_size
    n = len(x) // fs
    out = []
    with mimi.streaming(batch_size=1):
        for i in range(0, n, chunk):
            k = min(chunk, n - i)
            seg = torch.from_numpy(np.ascontiguousarray(x[i * fs:(i + k) * fs])).to(device)[None, None]
            out.append(mimi.encode_to_latent(seg, quantize=False)[0].T.float().cpu().numpy())
    m = np.concatenate(out) if out else np.zeros((0, MIMI_DIM), np.float32)
    n_m = (n_frames + 1) // 2
    if len(m) < n_m:
        m = np.concatenate([m, np.zeros((n_m - len(m), MIMI_DIM), np.float32)])
    return m[:n_m].astype(np.float32)


class StreamingEncoder:
    """Incremental Mimi encoding of one audio channel with automatic gain control."""

    def __init__(self, mimi, device="cpu", agc=True):
        self.mimi, self.device, self.agc = mimi, device, agc
        self.ctx = mimi.streaming(batch_size=1)
        self.ctx.__enter__()
        self.buffer = np.zeros(0, np.float32)
        self.latents = []
        self.energy = []
        self.gain = 1.0

    def close(self):
        if self.ctx is not None:
            self.ctx.__exit__(None, None, None)
            self.ctx = None

    @torch.inference_mode()
    def add(self, pcm, rate):
        """float32 mono samples at `rate` Hz -> number of latents so far."""
        x = resample(np.asarray(pcm, np.float32), rate)
        self.buffer = np.concatenate([self.buffer, x])
        fs, hop = self.mimi.frame_size, MIMI_RATE // 25
        while len(self.buffer) >= fs:
            chunk = self.buffer[:fs].copy()
            self.buffer = self.buffer[fs:]
            if self.agc:
                self.energy.extend((chunk[:fs // hop * hop].reshape(-1, hop) ** 2).mean(1).tolist())
                self.energy = self.energy[-25 * 600:]  # last 10 minutes
                if len(self.energy) >= 25:
                    e = np.sort(self.energy)
                    level = float(np.sqrt(e[-max(1, len(e) // 10):].mean()))
                    self.gain = float(np.clip(TARGET_LEVEL / max(level, 1e-6), 0.1, 10))
                chunk = chunk * self.gain
            lat = self.mimi.encode_to_latent(torch.from_numpy(chunk).to(self.device)[None, None], quantize=False)
            self.latents.append(lat[0, :, 0].float().cpu().numpy())
        return len(self.latents)
