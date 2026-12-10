"""Real-time nod detection server (WebSocket) with a browser demo page.

    maai-noddet serve [--host 127.0.0.1] [--port 8765] [--camera 0 [--mic]] [--tcp-port 50007]

Endpoints
  GET  /            browser demo: camera (and microphone) of the browser -> live nod probability and events
  GET  /api/info    model, device, languages, thresholds
  WS   /ws/stream   one client streams frames / audio and receives a result for every frame
  WS   /ws/events   any number of clients receive the events (?all=1: every per-frame result as well)

/ws/stream messages (client -> server)
  text   {"type": "reset", "lang": "ja", "agc": true}       start a new stream (time 0 = now)
  text   {"type": "thresholds", "on": 0.5, "off": 0.4, "hold": 0.12}
  binary 0x01 | float64 t (s, little endian) | JPEG                      one camera frame, every 40 ms
  binary 0x02 | uint32 sample rate | float32 PCM (mono, little endian)    own voice
  binary 0x03 | uint32 sample rate | float32 PCM                         partner's voice
server -> client: {"type": "result", "t", "p", "nodding", "event", "face", "box", ...} per frame;
events are {"type": "nod_start", "t", "p"} and {"type": "nod_end", "t", "start", "duration", "peak"}.

With --camera the server reads its own camera (and with --mic its own microphone) and only publishes to
/ws/events and the TCP port; the demo page then shows that stream.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import ssl
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

WEB = Path(__file__).resolve().parent / "web"
MAX_MESSAGE = 1 << 20  # a 640x480 JPEG is about 40 KB
MAX_PIXELS = 1920 * 1080
KIND_FRAME, KIND_SELF, KIND_PARTNER = 1, 2, 3


def build_app(det, capture=False):
    from aiohttp import WSMsgType, web

    pool = ThreadPoolExecutor(max_workers=1)  # Mimi's streaming state and the causal stream: one thread
    subscribers = {}  # ws -> wants every result
    state = dict(stream=None)
    loop_ref = {}

    async def publish(r):
        msgs = []
        if r.get("event"):
            msgs.append((False, json.dumps(r["event"])))
        msgs.append((True, json.dumps(dict(type="result", **r))))
        for ws, want_all in list(subscribers.items()):
            for only_all, text in msgs:
                if only_all and not want_all:
                    continue
                try:
                    await ws.send_str(text)
                except (ConnectionError, RuntimeError):
                    subscribers.pop(ws, None)

    def publish_threadsafe(r):
        loop = loop_ref.get("loop")
        if loop is not None and subscribers:
            asyncio.run_coroutine_threadsafe(publish(r), loop)

    det.listeners.append(publish_threadsafe)

    async def index(request):
        return web.FileResponse(WEB / "index.html")

    async def info(request):
        return web.json_response(dict(det.info(), capture=capture))

    async def events(request):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        subscribers[ws] = request.query.get("all") == "1"
        try:
            async for _ in ws:
                pass
        finally:
            subscribers.pop(ws, None)
        return ws

    def decode_frame(body):
        import cv2
        from PIL import Image
        import io
        w, h = Image.open(io.BytesIO(body)).size  # header only: refuse huge images before decoding
        if w * h > MAX_PIXELS:
            raise ValueError(f"frame of {w}x{h} pixels")
        img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("invalid JPEG")
        return img

    async def stream(request):
        if capture:
            raise web.HTTPConflict(text="the server reads its own camera (--camera); use /ws/events")
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=MAX_MESSAGE)
        await ws.prepare(request)
        if state["stream"] is not None:  # one stream at a time: the newer one wins
            await state["stream"].close(message=b"replaced by a newer stream")
        state["stream"] = ws
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(pool, det.reset, det.lang, det.agc)
        try:
            async for msg in ws:
                try:
                    if msg.type == WSMsgType.TEXT:
                        q = json.loads(msg.data)
                        if q.get("type") == "reset":
                            await loop.run_in_executor(pool, det.reset, q.get("lang", "ja"), bool(q.get("agc", True)))
                            await ws.send_json(dict(type="reset", ok=True))
                        elif q.get("type") == "thresholds":
                            det.set_thresholds(q.get("on"), q.get("off"), q.get("hold"))
                            await ws.send_json(dict(type="thresholds", on=det.events.on, off=det.events.off,
                                                    hold=det.events.hold))
                    elif msg.type == WSMsgType.BINARY:
                        data = msg.data
                        kind = data[0]
                        if kind == KIND_FRAME:
                            (t,) = struct.unpack_from("<d", data, 1)
                            img = decode_frame(data[9:])
                            r = await loop.run_in_executor(pool, det.process_frame, img, t)
                            await ws.send_str(json.dumps(dict(type="result", **r)))
                        elif kind in (KIND_SELF, KIND_PARTNER):
                            (rate,) = struct.unpack_from("<I", data, 1)
                            if not 8000 <= rate <= 192000:
                                raise ValueError("invalid sample rate")
                            pcm = np.frombuffer(data[5:], dtype="<f4")
                            role = "self" if kind == KIND_SELF else "partner"
                            await loop.run_in_executor(pool, det.process_audio, pcm, rate, role)
                        else:
                            raise ValueError(f"unknown message kind {kind}")
                except (ValueError, KeyError, struct.error) as e:
                    await ws.send_json(dict(type="error", error=str(e)))
        finally:
            if state["stream"] is ws:
                state["stream"] = None
        return ws

    async def on_startup(app):
        loop_ref["loop"] = asyncio.get_running_loop()

    app = web.Application(client_max_size=MAX_MESSAGE)
    app.on_startup.append(on_startup)
    app.router.add_get("/", index)
    app.router.add_get("/api/info", info)
    app.router.add_get("/ws/stream", stream)
    app.router.add_get("/ws/events", events)
    app.router.add_static("/static/", WEB)
    return app


def main(argv=None):
    ap = argparse.ArgumentParser(prog="maai-noddet serve", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap)
    run(ap.parse_args(argv))


def add_args(ap):
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept other machines (use --cert then)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", default="online", help='"online" or a model file')
    ap.add_argument("--lang", default="ja", help="language of the speech input")
    ap.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--no-audio", action="store_true", help="video only (do not load Mimi)")
    ap.add_argument("--on", type=float, default=0.5, help="nod_start when the probability reaches this")
    ap.add_argument("--off", type=float, default=0.4, help="nod_end when it stays below this ...")
    ap.add_argument("--hold", type=float, default=0.12, help="... for this many seconds")
    ap.add_argument("--camera", default=None, help="read this camera on the server (index or URL)")
    ap.add_argument("--mic", action="store_true", help="with --camera: also read the server's microphone")
    ap.add_argument("--tcp-port", type=int, default=None, help="also publish events as JSON lines over TCP")
    ap.add_argument("--cert", help="TLS certificate (browsers allow the camera only on https or localhost)")
    ap.add_argument("--key", help="TLS private key")


def run(a):
    from aiohttp import web

    from .io import NodInput, TCPTransmitter
    from .online import NodDetector
    capture = a.camera is not None
    cam = NodInput.Camera(int(a.camera) if str(a.camera).isdigit() else a.camera) if capture else None
    det = NodDetector(a.model, a.lang, a.device, video=cam, audio_self=NodInput.Mic() if capture and a.mic else None,
                      on=a.on, off=a.off, hold=a.hold, use_audio=not a.no_audio)
    if a.tcp_port:
        tcp = TCPTransmitter(a.host, a.tcp_port, events_only=True)
        det.listeners.append(tcp.update)
    app = build_app(det, capture)
    ctx = None
    if a.cert:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(a.cert, a.key)
    if capture:
        threading.Timer(1.0, det.start).start()
    scheme = "https" if ctx else "http"
    host = "localhost" if a.host in ("127.0.0.1", "0.0.0.0") else a.host
    print(f"MaAI-NodDet server: {scheme}://{host}:{a.port}  (model {det.model.path}, device {det.device}, "
          f"audio {'on' if det.audio_available else 'off'}"
          f"{', events over TCP :' + str(a.tcp_port) if a.tcp_port else ''})", flush=True)
    web.run_app(app, host=a.host, port=a.port, ssl_context=ctx, print=None)


if __name__ == "__main__":
    main()
