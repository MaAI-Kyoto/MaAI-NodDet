"""Real-time nod detection from a local camera (and microphone), MaAI style.

    python examples/online_camera.py [--mic]
"""
import sys

from maai_noddet import NodDetector, NodInput, NodOutput

cam = NodInput.Camera(0)
mic = NodInput.Mic() if "--mic" in sys.argv else None

det = NodDetector(model="online", lang="ja", video=cam, audio_self=mic, device="cpu")
bar = NodOutput.ConsoleBar()

det.start()
while True:
    result = det.get_result()  # one result per 40 ms frame
    bar.update(result)
    if result["event"]:
        print("\n", result["event"])
