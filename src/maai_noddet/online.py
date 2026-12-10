"""Online (causal) nod detection: one 25 Hz camera frame at a time, with optional own / partner speech.

Every frame gives the nod probability of that frame without looking ahead. A hysteresis on the probability turns
it into events: ``nod_start`` when the probability reaches ``on``, ``nod_end`` when it stays below ``off`` for
``hold`` seconds. Events carry the time of the frame that triggered them (seconds since ``reset``).
"""
from __future__ import annotations

import queue
import threading
import time

import numpy as np
import torch

from . import audio as audio_mod
from .features import FPS, FrameFeaturizer, default_face_model
from .hub import load_model
from .offline import pick_device

ROLES = ("self", "partner")


class EventDetector:
    """Hysteresis over per-frame probabilities -> nod_start / nod_end events."""

    def __init__(self, on=0.5, off=0.4, hold=0.12):
        self.on, self.off, self.hold = on, min(off, on), hold
        self.reset()

    def reset(self):
        self.active, self.start_t, self.peak, self.below_since = False, None, 0.0, None

    def update(self, p, t):
        if not self.active:
            if p >= self.on:
                self.active, self.start_t, self.peak, self.below_since = True, t, p, None
                return dict(type="nod_start", t=round(t, 3), p=round(p, 4))
            return None
        self.peak = max(self.peak, p)
        if p >= self.off:
            self.below_since = None
            return None
        if self.below_since is None:
            self.below_since = t
        if t - self.below_since + 1 / FPS >= self.hold:
            ev = dict(type="nod_end", t=round(self.below_since, 3), start=round(self.start_t, 3),
                      duration=round(self.below_since - self.start_t, 3), peak=round(self.peak, 4))
            self.reset()
            return ev
        return None


class NodDetector:
    """Real-time nod detector for one person.

    Direct use (frames and audio from your own loop)::

        det = NodDetector(lang="ja")
        r = det.process_frame(bgr)        # every 40 ms
        det.process_audio(pcm, 16000)     # own voice, float32 mono

    With inputs and a background thread (MaAI style)::

        det = NodDetector(video=NodInput.Camera(0), audio_self=NodInput.Mic())
        det.start()
        while True:
            r = det.get_result()          # dict: t, p, face, event (None, "nod_start" or "nod_end"), ...
    """

    def __init__(self, model="online", lang="ja", device="cpu", video=None, audio_self=None, audio_partner=None,
                 on=0.5, off=0.4, hold=0.12, use_audio=True, agc=True, face_model=None, threads=4):
        torch.set_num_threads(threads)
        self.device = pick_device(device)
        self.model = load_model(model, self.device)
        if self.model.mode != "online":
            print(f"warning: {self.model.path} is an {self.model.mode} model; online use needs a causal model",
                  flush=True)
        self.languages = list(self.model.languages)
        self.featurizer = FrameFeaturizer(face_model or default_face_model())
        self.mimi, self.audio_error = None, None
        if use_audio:
            try:
                self.mimi = audio_mod.load_mimi(self.device)
            except Exception as e:  # no network / moshi missing: video only
                self.audio_error = f"{type(e).__name__}: {e}"
                print(f"audio disabled: {self.audio_error}", flush=True)
        self.events = EventDetector(on, off, hold)
        self.inputs = dict(video=video, self=audio_self, partner=audio_partner)
        self.lock = threading.Lock()
        self.results = queue.Queue(maxsize=1000)
        self.listeners = []
        self._thread = None
        self._running = False
        self.encoders = {}
        self.reset(lang, agc)

    # ---- state ----
    @property
    def audio_available(self):
        return self.mimi is not None

    def info(self):
        return dict(model=self.model.path, mode=self.model.mode, device=self.device, fps=FPS,
                    languages=self.languages, audio=self.audio_available, audio_error=self.audio_error,
                    on=self.events.on, off=self.events.off, hold=self.events.hold)

    def reset(self, lang="ja", agc=True):
        """Start a new stream (time 0 = now). lang: language of the speech input."""
        if lang not in self.languages:
            raise ValueError(f"language must be one of {self.languages}")
        with self.lock:
            self.lang, self.agc = lang, agc
            for enc in self.encoders.values():
                enc.close()
            self.encoders = {}
            self.featurizer.reset()
            self.events.reset()
            self.times = []
            self.t0 = time.monotonic()

    def set_thresholds(self, on=None, off=None, hold=None):
        e = self.events
        e.on = e.on if on is None else float(on)
        e.off = min(e.on, e.off if off is None else float(off))
        e.hold = e.hold if hold is None else float(hold)

    # ---- input ----
    def process_audio(self, pcm, rate, role="self"):
        """float32 mono PCM of the person's own voice (role "self") or of the partner -> latents so far."""
        if self.mimi is None:
            raise ValueError("audio is not available")
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        with self.lock:
            if role not in self.encoders:
                self.encoders[role] = audio_mod.StreamingEncoder(self.mimi, self.device, self.agc)
            return self.encoders[role].add(pcm, rate)

    @torch.inference_mode()
    def process_frame(self, bgr, t=None):
        """One camera frame (BGR uint8) -> result dict. t: capture time in seconds since reset (for audio
        alignment); default: arrival time."""
        t_start = time.perf_counter()
        t = (time.monotonic() - self.t0) if t is None else float(t)
        fx = self.featurizer
        r = fx.add(bgr, time_ms=t * 1000)
        t_feat = time.perf_counter()
        self.times.append(t)
        net = self.model.net
        start = max(0, len(fx) - net.left_context)
        start -= start % 2
        x = self.model.normalise(fx.features(start))
        n = len(x)
        mimi = {}
        with self.lock:
            for role, enc in self.encoders.items():
                if enc.latents:
                    idx = (np.asarray(self.times[start::2]) / 0.08).astype(int)
                    have = idx < len(enc.latents)
                    if have.any():
                        m = np.zeros(((n + 1) // 2, audio_mod.MIMI_DIM), np.float32)
                        m[have] = np.asarray(enc.latents)[idx[have]]
                        mimi[role] = torch.from_numpy(m)[None].to(self.device)
        logit = net(torch.from_numpy(x)[None].to(self.device), mimi.get("self"), mimi.get("partner"), chunk=1,
                    language=self.lang)
        p = float(torch.sigmoid(logit[0, -1]))
        event = self.events.update(p, t)
        t_end = time.perf_counter()
        out = dict(t=round(t, 3), frame=len(fx) - 1, p=round(p, 4), nodding=self.events.active, event=event,
                   face=r["face"], box=[round(v, 4) for v in r["box"]] if r["box"] else None,
                   audio=sorted(mimi), ms=dict(features=round((t_feat - t_start) * 1000, 1),
                                               model=round((t_end - t_feat) * 1000, 1),
                                               total=round((t_end - t_start) * 1000, 1)))
        for f in self.listeners:
            f(out)
        return out

    # ---- MaAI-style background processing ----
    def start(self):
        """Read the given inputs in background threads; results go to get_result()."""
        if self.inputs["video"] is None:
            raise ValueError("start() needs a video input (e.g. NodInput.Camera())")
        self.inputs["video"].open()
        self.reset(self.lang, self.agc)  # time 0 for video and audio
        self._running = True
        for role in ROLES:
            src = self.inputs[role]
            if src is not None and self.mimi is not None:
                threading.Thread(target=self._audio_loop, args=(src, role), daemon=True).start()
        self._thread = threading.Thread(target=self._video_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        for src in self.inputs.values():
            if src is not None:
                src.close()

    def get_result(self, timeout=None):
        return self.results.get(timeout=timeout)

    def _video_loop(self):
        for bgr, t in self.inputs["video"].frames(self.t0):
            if not self._running:
                break
            r = self.process_frame(bgr, t)
            try:
                self.results.put_nowait(r)
            except queue.Full:  # nobody reads: drop the oldest
                self.results.get_nowait()
                self.results.put_nowait(r)
        self._running = False

    def _audio_loop(self, src, role):
        src.open()
        for pcm, rate in src.chunks():
            if not self._running:
                break
            self.process_audio(pcm, rate, role)
