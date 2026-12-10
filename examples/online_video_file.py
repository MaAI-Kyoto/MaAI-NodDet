"""Run the online detector on a video file as if it were a live camera, and print the events.

    python examples/online_video_file.py VIDEO [SELF_WAV]
"""
import sys

from maai_noddet import NodDetector, NodInput

video = NodInput.Video(sys.argv[1], realtime=False)  # realtime=True paces the file at 25 fps
voice = NodInput.Wav(sys.argv[2], realtime=False) if len(sys.argv) > 2 else None

det = NodDetector(model="online", lang="ja", video=video, audio_self=voice)
det.start()
while True:
    r = det.get_result()
    if r["event"]:
        print(r["event"])
