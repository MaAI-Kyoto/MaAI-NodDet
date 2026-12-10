"""Stream a video file (and its own-voice wav) to a running server over /ws/stream and print the events.
This is what the browser demo does with the camera; use it as a template for your own client.

    python examples/stream_client.py VIDEO [SELF_WAV] [--url ws://localhost:8765/ws/stream]
"""
import argparse
import asyncio
import json
import struct

import aiohttp
import cv2
import soundfile as sf

from maai_noddet.offline import frames_25hz

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("wav", nargs="?")
ap.add_argument("--url", default="ws://localhost:8765/ws/stream")
a = ap.parse_args()


async def main():
    wav, sr = (sf.read(a.wav, dtype="float32", always_2d=True) if a.wav else (None, None))
    async with aiohttp.ClientSession() as s, s.ws_connect(a.url, max_msg_size=0) as ws:
        await ws.send_str(json.dumps({"type": "reset", "lang": "ja"}))
        await ws.receive()
        for k, bgr in frames_25hz(a.video):
            t = k / 25
            if wav is not None:  # the audio of this 40 ms, before the frame
                blk = wav[int(t * sr):int((t + 0.04) * sr), 0]
                await ws.send_bytes(struct.pack("<BI", 2, sr) + blk.astype("<f4").tobytes())
            ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            await ws.send_bytes(struct.pack("<Bd", 1, t) + jpg.tobytes())
            r = json.loads((await ws.receive()).data)
            if r.get("event"):
                print(r["event"])


asyncio.run(main())
