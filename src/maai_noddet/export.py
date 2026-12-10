"""Writing nod segments as CSV and as ELAN annotation files (.eaf)."""
from __future__ import annotations

import csv
import datetime
import os
from xml.sax.saxutils import escape

MIME = {".mp4": "video/mp4", ".mov": "video/quicktime", ".avi": "video/x-msvideo", ".mkv": "video/x-matroska",
        ".webm": "video/webm", ".mpg": "video/mpeg", ".mpeg": "video/mpeg", ".wav": "audio/x-wav"}


def write_csv(path, segments, tier="nod"):
    """One row per segment: tier,start,end,duration,score (seconds)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tier", "start", "end", "duration", "score"])
        for s in sorted(segments, key=lambda s: s.start):
            w.writerow([tier, f"{s.start:.3f}", f"{s.end:.3f}", f"{s.duration:.3f}", f"{s.score:.3f}"])


def eaf_string(segments, tier="nod", value="nod", media=None, author="MaAI-NodDet"):
    """ELAN 3.0 document with one tier; annotations carry `value`."""
    segs = sorted(segments, key=lambda s: s.start)
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    q = {'"': "&quot;"}
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           f'<ANNOTATION_DOCUMENT AUTHOR="{escape(author, q)}" DATE="{now}" FORMAT="3.0" VERSION="3.0" '
           'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
           'xsi:noNamespaceSchemaLocation="http://www.mpi.nl/tools/elan/EAFv3.0.xsd">',
           '  <HEADER MEDIA_FILE="" TIME_UNITS="milliseconds">']
    if media:
        url = "file://" + os.path.abspath(media)
        mime = MIME.get(os.path.splitext(media)[1].lower(), "video/mp4")
        out.append(f'    <MEDIA_DESCRIPTOR MEDIA_URL="{escape(url, q)}" MIME_TYPE="{mime}" '
                   f'RELATIVE_MEDIA_URL="./{escape(os.path.basename(media), q)}"/>')
    out += [f'    <PROPERTY NAME="lastUsedAnnotationId">{len(segs)}</PROPERTY>', "  </HEADER>", "  <TIME_ORDER>"]
    for i, s in enumerate(segs):
        out.append(f'    <TIME_SLOT TIME_SLOT_ID="ts{2 * i + 1}" TIME_VALUE="{int(round(s.start * 1000))}"/>')
        out.append(f'    <TIME_SLOT TIME_SLOT_ID="ts{2 * i + 2}" TIME_VALUE="{int(round(s.end * 1000))}"/>')
    out.append("  </TIME_ORDER>")
    out.append(f'  <TIER LINGUISTIC_TYPE_REF="default-lt" TIER_ID="{escape(tier, q)}">')
    for i, _ in enumerate(segs):
        out += ["    <ANNOTATION>",
                f'      <ALIGNABLE_ANNOTATION ANNOTATION_ID="a{i + 1}" TIME_SLOT_REF1="ts{2 * i + 1}" '
                f'TIME_SLOT_REF2="ts{2 * i + 2}">',
                f"        <ANNOTATION_VALUE>{escape(value)}</ANNOTATION_VALUE>",
                "      </ALIGNABLE_ANNOTATION>", "    </ANNOTATION>"]
    out.append("  </TIER>")
    out += ['  <LINGUISTIC_TYPE GRAPHIC_REFERENCES="false" LINGUISTIC_TYPE_ID="default-lt" TIME_ALIGNABLE="true"/>',
            '  <CONSTRAINT DESCRIPTION="Time subdivision of parent annotation\'s time interval, no time gaps allowed '
            'within this interval" STEREOTYPE="Time_Subdivision"/>',
            '  <CONSTRAINT DESCRIPTION="Symbolic subdivision of a parent annotation. Annotations refering to the same '
            'parent are ordered" STEREOTYPE="Symbolic_Subdivision"/>',
            '  <CONSTRAINT DESCRIPTION="1-1 association with a parent annotation" STEREOTYPE="Symbolic_Association"/>',
            '  <CONSTRAINT DESCRIPTION="Time alignable annotations within the parent annotation\'s time interval, gaps '
            'are allowed" STEREOTYPE="Included_In"/>',
            "</ANNOTATION_DOCUMENT>", ""]
    return "\n".join(out)


def write_eaf(path, segments, tier="nod", value="nod", media=None):
    with open(path, "w", encoding="utf-8") as f:
        f.write(eaf_string(segments, tier, value, media))
