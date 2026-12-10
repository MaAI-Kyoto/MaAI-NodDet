"""Tests that need no model file, camera or network."""
import xml.etree.ElementTree as ET

import numpy as np
import torch

from maai_noddet.decode import Segment, segments, to_grid
from maai_noddet.export import eaf_string, write_csv
from maai_noddet.model import NodNet
from maai_noddet.online import EventDetector


def test_segments_follow_the_evaluation_protocol():
    p = np.zeros(250, np.float32)
    p[50:60] = 0.9  # 0.4 s nod
    p[100:103] = 0.9  # 0.12 s: removed by the majority vote
    segs = segments(p, 0.5)
    assert len(segs) == 1
    assert abs(segs[0].start - 2.0) < 0.05 and abs(segs[0].end - 2.4) < 0.05
    assert segs[0].score == np.float32(0.9)
    assert len(to_grid(p)) == 300


def test_eaf_is_valid_xml_with_one_tier(tmp_path):
    segs = [Segment(1.0, 1.5, 0.8), Segment(3.2, 3.6, 0.7)]
    root = ET.fromstring(eaf_string(segs, tier="A.nod", media="a.mp4"))
    tiers = root.findall("TIER")
    assert [t.get("TIER_ID") for t in tiers] == ["A.nod"]
    assert len(tiers[0].findall("ANNOTATION")) == 2
    slots = {s.get("TIME_SLOT_ID"): int(s.get("TIME_VALUE")) for s in root.iter("TIME_SLOT")}
    assert sorted(slots.values()) == [1000, 1500, 3200, 3600]
    write_csv(tmp_path / "x.csv", segs)
    assert (tmp_path / "x.csv").read_text().splitlines()[1].startswith("nod,1.000,1.500,0.500,0.800")


def test_event_detector_hysteresis():
    ev = EventDetector(on=0.5, off=0.4, hold=0.12)
    out = [ev.update(p, k / 25) for k, p in enumerate([0.1, 0.6, 0.7, 0.45, 0.3, 0.3, 0.3, 0.1])]
    kinds = [e["type"] for e in out if e]
    assert kinds == ["nod_start", "nod_end"]
    end = next(e for e in out if e and e["type"] == "nod_end")
    assert abs(end["start"] - 0.04) < 1e-6 and abs(end["t"] - 0.16) < 1e-6


def test_online_output_does_not_depend_on_the_future():
    torch.manual_seed(0)
    net = NodNet(head_dim=94, audio_languages=("ja",)).eval()
    x = torch.randn(1, 60, 94)
    a = torch.randn(1, 30, 512)
    with torch.no_grad():
        full = net(x, a, None, chunk=1)
        part = net(x[:, :40], a[:, :20], None, chunk=1)
    assert torch.allclose(full[:, :40], part, atol=1e-5)


def test_japanese_only_model_refuses_english_speech():
    net = NodNet(head_dim=94, audio_languages=("ja",)).eval()
    try:
        net(torch.zeros(1, 4, 94), torch.zeros(1, 2, 512), None, language="en")
    except ValueError:
        return
    raise AssertionError("expected ValueError")
