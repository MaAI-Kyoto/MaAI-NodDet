"""Offline detection for annotation from Python (the CLI ``maai-noddet annotate`` does the same).

    python examples/annotate.py VIDEO [SELF_WAV] [PARTNER_WAV]
"""
import sys

from maai_noddet import NodAnnotator
from maai_noddet.export import write_csv, write_eaf

video = sys.argv[1]
ann = NodAnnotator(model="offline", lang="ja")
segs = ann.annotate(video, self_audio=sys.argv[2] if len(sys.argv) > 2 else None,
                    partner_audio=sys.argv[3] if len(sys.argv) > 3 else None)
for s in segs:
    print(f"{s.start:8.2f} - {s.end:8.2f} s  score {s.score:.2f}")
write_eaf("nods.eaf", segs, media=video)
write_csv("nods.csv", segs)
