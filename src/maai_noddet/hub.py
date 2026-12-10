"""Locating and loading the released models and the MediaPipe face model.

A model is given by name ("offline" / "online") or by the path of a model file. A name stands for the file in
``MODEL_FILES``, which is looked up in ``$MAAI_NODDET_MODEL_DIR`` (default: ``models/`` of a source checkout), then in
the cache (``~/.cache/maai_noddet``), and finally downloaded from Hugging Face (``$MAAI_NODDET_HF_REPO``, default: the
Japanese models ``maai-kyoto/nod_det_jp``). File names follow the other MaAI models:
``<task>_<mode>_<audio encoder>_state_dict_<language>_<frame rate>_<context>.pt``.
"""
from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .model import NodNet

FORMAT = "maai-noddet/1"
MODEL_FILES = {
    "online": "nod_det_online_mimi_state_dict_jp_25hz_8000msec.pt",     # causal, attends to the past 8 s
    "offline": "nod_det_offline_mimi_state_dict_jp_25hz_60000msec.pt",  # bidirectional, 60 s windows
}
MODEL_NAMES = tuple(MODEL_FILES)
HF_REPO = os.environ.get("MAAI_NODDET_HF_REPO") or "maai-kyoto/nod_det_jp"
FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/"
                  "face_landmarker.task")
CACHE = Path(os.environ.get("MAAI_NODDET_CACHE", Path.home() / ".cache" / "maai_noddet"))
SOURCE_MODELS = Path(__file__).resolve().parents[2] / "models"


@dataclass
class NodModel:
    """A loaded model: network, input normalisation and the settings it was trained with."""
    net: NodNet
    mean: np.ndarray
    std: np.ndarray
    mode: str  # "offline" or "online"
    languages: tuple
    merge_gap: float
    path: str
    info: dict = field(default_factory=dict)

    def normalise(self, x):
        return ((x - self.mean) / self.std).astype(np.float32)


def model_dir():
    return Path(os.environ.get("MAAI_NODDET_MODEL_DIR", SOURCE_MODELS))


def resolve(name_or_path):
    """Model name or file path -> path of the model file (downloads a named model if needed)."""
    p = Path(name_or_path)
    if p.suffix == ".pt" or p.exists():
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    if name_or_path not in MODEL_NAMES:
        raise ValueError(f"unknown model {name_or_path!r}: give one of {MODEL_NAMES} or a model file")
    file = MODEL_FILES[name_or_path]
    for base in (model_dir(), CACHE):
        q = base / file
        if q.exists():
            return q
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(HF_REPO, file, cache_dir=CACHE / "hf"))


def load_model(name_or_path="online", device="cpu"):
    path = resolve(name_or_path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} model file (convert training checkpoints with "
                         "tools/export_model.py)")
    net = NodNet(**ck["cfg"])
    net.load_state_dict(ck["state"])
    net.to(device).eval()
    return NodModel(net=net, mean=np.asarray(ck["mean"], np.float32), std=np.asarray(ck["std"], np.float32),
                    mode=ck["mode"], languages=tuple(ck["cfg"]["audio_languages"]),
                    merge_gap=float(ck.get("merge_gap", 0.2)), path=str(path), info=ck.get("info", {}))


def face_landmarker_path():
    """MediaPipe face_landmarker.task (Apache-2.0): $MAAI_NODDET_FACE_MODEL, or downloaded once into the cache."""
    env = os.environ.get("MAAI_NODDET_FACE_MODEL")
    if env:
        return Path(env)
    p = CACHE / "face_landmarker.task"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        print(f"downloading the MediaPipe face model -> {p}", flush=True)
        urllib.request.urlretrieve(FACE_MODEL_URL, tmp)
        tmp.rename(p)
    return p
