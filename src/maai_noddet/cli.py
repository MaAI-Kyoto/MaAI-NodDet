"""Command line: ``maai-noddet annotate`` (offline, for annotation) and ``maai-noddet serve`` (online server).

    maai-noddet annotate VIDEO [VIDEO ...] [--self-audio WAV[:CH]] [--partner-audio WAV[:CH]]
                         [--format eaf,csv] [--out-dir DIR] [--threshold 0.5] [--tier nod]
    maai-noddet serve [--port 8765] [--camera 0 [--mic]] [--tcp-port 50007]

annotate writes <out-dir>/<video name>.nod.eaf and/or .nod.csv (default: both, next to the video). One video
shows one person; their own voice and the partner's voice (separate recordings, e.g. headset channels) are
optional and improve detection. The default output is the evaluated setting of the paper (threshold 0.5).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

FORMATS = ("eaf", "csv")


def annotate(a):
    from .decode import segments
    from .export import write_csv, write_eaf
    from .offline import NodAnnotator
    fmts = [f.strip().lower() for f in a.format.split(",") if f.strip()]
    if bad := set(fmts) - set(FORMATS):
        sys.exit(f"unknown format(s) {sorted(bad)}; choose from {FORMATS}")
    if len(a.video) > 1 and (a.self_audio or a.partner_audio):
        sys.exit("--self-audio / --partner-audio refer to one video: give one video at a time")
    ann = NodAnnotator(a.model, a.device, a.lang)
    print(f"model {ann.model.path} ({ann.model.mode}), device {ann.device}", flush=True)
    for video in a.video:
        video = Path(video)
        out_dir = Path(a.out_dir) if a.out_dir else video.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()

        def progress(done, total, elapsed):
            rate = done / max(elapsed, 1e-6)
            tail = f" / {total:.0f} s ({rate:.1f}x real time)" if total else ""
            print(f"\r  {video.name}: {done:.0f} s{tail}   ", end="", flush=True)

        p, info = ann.probabilities(video, a.self_audio, a.partner_audio, a.audio_offset, a.max_seconds,
                                    None if a.quiet else progress)
        segs = segments(p, a.threshold)
        if not a.quiet:
            print()
        def out(ext):
            return out_dir / f"{video.stem}.nod.{ext}"

        written = []
        if "eaf" in fmts:
            write_eaf(out("eaf"), segs, a.tier, a.value, media=str(video))
            written.append(out("eaf"))
        if "csv" in fmts:
            write_csv(out("csv"), segs, a.tier)
            written.append(out("csv"))
        if a.save_probabilities:
            import numpy as np
            np.save(out("prob.npy"), p)
            written.append(out("prob.npy"))
        warn = "  (face found in only {:.0%} of the frames)".format(info["face_rate"]) if info["face_rate"] < .8 else ""
        print(f"  {len(segs)} nods in {info['seconds']:.0f} s, audio: {', '.join(info['audio']) or 'none'}, "
              f"{time.time() - t0:.0f} s{warn}")
        for w in written:
            print(f"  -> {w}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="maai-noddet", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    an = sub.add_parser("annotate", help="detect nods in recorded videos -> ELAN .eaf / CSV")
    an.add_argument("video", nargs="+")
    an.add_argument("--self-audio", help="the person's own voice: WAV, or WAV:CHANNEL (0-based)")
    an.add_argument("--partner-audio", help="the conversation partner's voice: WAV or WAV:CHANNEL")
    an.add_argument("--audio-offset", type=float, default=0.0,
                    help="seconds of audio before the first video frame (audio time = video time + offset)")
    an.add_argument("--format", default="eaf,csv", help="eaf, csv or eaf,csv (default: both)")
    an.add_argument("--out-dir", help="default: next to each video")
    an.add_argument("--threshold", type=float, default=0.5, help="nod probability threshold (default 0.5)")
    an.add_argument("--tier", default="nod", help="ELAN tier name / CSV tier column")
    an.add_argument("--value", default="nod", help="annotation value in ELAN")
    an.add_argument("--lang", default="ja", help="language of the speech input")
    an.add_argument("--model", default="offline", help='"offline" or a model file')
    an.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    an.add_argument("--max-seconds", type=float, help="only the first N seconds")
    an.add_argument("--save-probabilities", action="store_true", help="also save the 25 Hz probabilities (.npy)")
    an.add_argument("--quiet", action="store_true")
    an.set_defaults(func=annotate)
    from . import server
    sv = sub.add_parser("serve", help="real-time server (WebSocket) with a browser demo")
    server.add_args(sv)
    sv.set_defaults(func=server.run)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
