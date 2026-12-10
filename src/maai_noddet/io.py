"""Inputs (camera, video file, microphone, wav file) and outputs (console bar, TCP) for NodDetector.

Video inputs yield ``(bgr, t)`` at 25 frames per second, t in seconds since the detector's time 0. Audio inputs
yield ``(float32 mono pcm, sample_rate)`` blocks.
"""
from __future__ import annotations

import json
import socket
import sys
import threading
import time


from .features import FPS


class _Source:
    def open(self):
        pass

    def close(self):
        pass


class Camera(_Source):
    """A camera (index or stream URL) through OpenCV, sampled at 25 fps."""

    def __init__(self, device=0, width=640, height=480):
        self.device, self.size, self.cap = device, (width, height), None

    def open(self):
        import cv2
        self.cap = cv2.VideoCapture(self.device)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {self.device!r}")

    def close(self):
        if self.cap is not None:
            self.cap.release()

    def frames(self, t0):
        """Latest camera image every 40 ms (frames are dropped or repeated to keep 25 fps)."""
        k = 0
        while True:
            ok, img = self.cap.read()
            if not ok:
                return
            now = time.monotonic() - t0
            if now < k / FPS:
                continue
            yield img, now
            k = int(now * FPS) + 1


class Video(_Source):
    """A video file played at 25 fps; realtime=True paces it like a live camera."""

    def __init__(self, path, realtime=True):
        self.path, self.realtime = path, realtime

    def frames(self, t0):
        from .offline import frames_25hz
        for k, img in frames_25hz(self.path):
            t = k / FPS
            if self.realtime:
                wait = t0 + t - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            yield img, t


class Mic(_Source):
    """A microphone through sounddevice (16 kHz mono, 80 ms blocks)."""

    def __init__(self, device=None, rate=16000, block=0.08):
        self.device, self.rate, self.block, self.stream, self.q = device, rate, block, None, None

    def open(self):
        import queue

        import sounddevice as sd
        self.q = queue.Queue()
        self.stream = sd.InputStream(device=self.device, samplerate=self.rate, channels=1, dtype="float32",
                                     blocksize=int(self.rate * self.block),
                                     callback=lambda x, n, t, s: self.q.put(x[:, 0].copy()))
        self.stream.start()

    def close(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()

    def chunks(self):
        while True:
            yield self.q.get(), self.rate


class Wav(_Source):
    """A wav file (one channel) streamed in 80 ms blocks; realtime=True paces it."""

    def __init__(self, path, channel=None, realtime=True, block=0.08):
        self.path, self.channel, self.realtime, self.block = path, channel, realtime, block

    def chunks(self):
        import soundfile as sf
        x, sr = sf.read(str(self.path), dtype="float32", always_2d=True)
        x = x[:, self.channel] if self.channel is not None else x.mean(1)
        n = int(sr * self.block)
        t0 = time.monotonic()
        for i in range(0, len(x), n):
            if self.realtime:
                wait = t0 + i / sr - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            yield x[i:i + n], sr


class NodInput:
    Camera, Video, Mic, Wav = Camera, Video, Mic, Wav


# ---- outputs ----
class ConsoleBar:
    """One updating console line: probability bar, face status and the last event."""

    def __init__(self, width=40, stream=sys.stdout):
        self.width, self.stream, self.last = width, stream, ""

    def update(self, r):
        if r.get("event"):
            e = r["event"]
            self.last = (f"nod_start {e['t']:.2f}s" if e["type"] == "nod_start"
                         else f"nod_end {e['t']:.2f}s ({e['duration']:.2f}s)")
        k = int(round(r["p"] * self.width))
        bar = ("#" if r["nodding"] else "=") * k + " " * (self.width - k)
        face = "face" if r["face"] else "no face"
        self.stream.write(f"\r{r['t']:8.2f}s |{bar}| {r['p']:.2f} {face:7s} {self.last:30s}")
        self.stream.flush()


class TCPTransmitter:
    """JSON-lines server: every connected client receives one line per result (events_only: only events)."""

    def __init__(self, host="127.0.0.1", port=50007, events_only=False):
        self.events_only, self.clients, self.lock = events_only, [], threading.Lock()
        self.srv = socket.create_server((host, port))
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            c, _ = self.srv.accept()
            with self.lock:
                self.clients.append(c)

    def update(self, r):
        if self.events_only and not r.get("event"):
            return
        msg = (json.dumps(r["event"] if self.events_only else r) + "\n").encode()
        with self.lock:
            for c in list(self.clients):
                try:
                    c.sendall(msg)
                except OSError:
                    self.clients.remove(c)


class NodOutput:
    ConsoleBar, TCPTransmitter = ConsoleBar, TCPTransmitter


__all__ = ["NodInput", "NodOutput"]
