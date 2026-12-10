"""Offline nod detection on recorded video (annotation aid): the whole recording is seen at once."""
from __future__ import annotations

import time

import numpy as np
import torch

from . import audio as audio_mod
from .decode import segments
from .features import FPS, HOP, FrameFeaturizer, default_face_model
from .hub import load_model

WINDOW, MARGIN = 1500, 250  # 60 s windows with 10 s of context on each side (training crops are 20 s)


def pick_device(device="auto"):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def frames_25hz(video, max_seconds=None):
    """Frames of a video on the 25 Hz model grid: for bin k, the last frame shown before (k + 1) / 25 s.
    Yields (k, bgr). Frames are repeated if the video has fewer than 25 frames per second."""
    import av
    with av.open(str(video)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        k, prev = 0, None
        for fr in c.decode(s):
            if fr.pts is None:
                continue
            t = float(fr.pts * s.time_base) - (float(s.start_time * s.time_base) if s.start_time else 0.0)
            if max_seconds is not None and t > max_seconds:
                break
            while prev is not None and t >= (k + 1) * HOP:
                yield k, prev
                k += 1
            prev = fr.to_ndarray(format="bgr24")
        # the last frame fills the bins up to its own time stamp (as on the training grid)
        if prev is not None and k == 0:
            yield 0, prev


def video_duration(video):
    import av
    with av.open(str(video)) as c:
        s = c.streams.video[0]
        if s.duration:
            return float(s.duration * s.time_base)
        return float(c.duration / 1e6) if c.duration else None


@torch.inference_mode()
def run_offline(net, x, ms=None, mp=None, language="ja", device="cpu"):
    """Whole-recording nod probabilities with overlapping windows (full attention inside each window)."""
    n = len(x)
    out = np.zeros(n, np.float32)
    step = WINDOW - 2 * MARGIN
    for start in range(0, n, step):
        s = max(0, start - MARGIN)
        s -= s % 2  # windows start on a Mimi frame
        e = min(n, start + step + MARGIN)

        def a(m):
            return None if m is None else torch.from_numpy(m[s // 2:(e + 1) // 2])[None].to(device)

        logit = net(torch.from_numpy(x[s:e])[None].to(device), a(ms), a(mp), chunk=None, language=language)
        p = torch.sigmoid(logit)[0].float().cpu().numpy()
        end = min(n, start + step)
        out[start:end] = p[start - s:end - s]
    return out


class NodAnnotator:
    """Offline detector for annotation: video (+ optional own / partner speech) -> nod segments.

    >>> ann = NodAnnotator()                     # model "offline", device auto
    >>> segs = ann.annotate("person_a.mp4", self_audio="a.wav", partner_audio="b.wav")
    """

    def __init__(self, model="offline", device="auto", lang="ja", face_model=None):
        self.device = pick_device(device)
        self.model = load_model(model, self.device)
        if lang not in self.model.languages:
            raise ValueError(f"language {lang!r} not supported by this model (audio encoders: "
                             f"{list(self.model.languages)})")
        self.lang = lang
        self.face_model = face_model or default_face_model()
        self._mimi = None

    def mimi(self):
        if self._mimi is None:
            self._mimi = audio_mod.load_mimi(self.device)
        return self._mimi

    def features(self, video, max_seconds=None, progress=None):
        """(n, 94) raw features of the 25 Hz frames and the fraction of frames with a face."""
        fx = FrameFeaturizer(self.face_model)
        total = video_duration(video)
        total = min(total, max_seconds) if total and max_seconds else (total or max_seconds)
        t0 = time.time()
        try:
            for k, bgr in frames_25hz(video, max_seconds):
                fx.add(bgr, time_ms=k * 1000 / FPS)
                if progress and k % 250 == 0:
                    progress(k / FPS, total, time.time() - t0)
            x = fx.features()
            face = float(np.mean(fx.valid)) if len(fx) else 0.0
        finally:
            fx.close()
        return x, face

    def probabilities(self, video, self_audio=None, partner_audio=None, audio_offset=0.0, max_seconds=None,
                      progress=None):
        """-> (p (n,) nod probability on the 25 Hz grid, info dict).
        self_audio / partner_audio: wav path, optionally "path:channel" (0-based channel index).
        audio_offset: seconds to drop from the start of the audio (audio time = video time + offset)."""
        x, face = self.features(video, max_seconds, progress)
        n = len(x)
        if n == 0:
            raise RuntimeError(f"no frames read from {video}")
        m = {}
        for key, spec in (("self", self_audio), ("partner", partner_audio)):
            if spec:
                path, ch = _split_channel(spec)
                wav = audio_mod.read_wav(path, ch)
                if audio_offset > 0:
                    wav = wav[int(round(audio_offset * audio_mod.MIMI_RATE)):]
                elif audio_offset < 0:
                    wav = np.concatenate([np.zeros(int(round(-audio_offset * audio_mod.MIMI_RATE)), np.float32), wav])
                m[key] = audio_mod.encode_recording(self.mimi(), wav, n, self.device)
        p = run_offline(self.model.net, self.model.normalise(x), m.get("self"), m.get("partner"), self.lang,
                        self.device)
        return p, dict(frames=n, seconds=n / FPS, face_rate=face, audio=sorted(m))

    def annotate(self, video, self_audio=None, partner_audio=None, threshold=0.5, **kw):
        p, _ = self.probabilities(video, self_audio, partner_audio, **kw)
        return segments(p, threshold)


def _split_channel(spec):
    s = str(spec)
    head, sep, tail = s.rpartition(":")
    if sep and tail.isdigit() and head:
        return head, int(tail)
    return s, None
