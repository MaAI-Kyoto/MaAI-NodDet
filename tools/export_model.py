#!/usr/bin/env python3
"""Convert a training run (best.pt + stats.npz) into a MaAI-NodDet model file.

    python tools/export_model.py RUN_DIR OUT.pt --mode {offline,online} [--languages ja] [--note "..."]

The model file holds the network configuration, the weights the network uses at inference, the input
normalisation and a short description. --languages keeps only these audio encoders (e.g. drop an encoder
trained on data whose license does not allow redistributing derived weights).
"""
import argparse
import datetime
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from maai_noddet.hub import FORMAT  # noqa: E402
from maai_noddet.model import NodNet  # noqa: E402

FEATURES = ("head5", "acc", "trfit", "px", "flow", "flowhr")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--mode", required=True, choices=["offline", "online"])
    ap.add_argument("--languages", default=None, help="comma-separated audio encoders to keep (default: all)")
    ap.add_argument("--note", default="", help="free text stored in the model file (training data etc.)")
    a = ap.parse_args()
    ck = torch.load(a.run / "best.pt", map_location="cpu", weights_only=False)
    cfg, state = ck["cfg"], ck["state"]
    if tuple(ck["features"]) != FEATURES:
        sys.exit(f"features {ck['features']} != {FEATURES}")
    if ck.get("flow_variant") != "dis_fast":
        sys.exit(f"flow variant {ck.get('flow_variant')}: MaAI-NodDet computes DIS (fast) optical flow")
    unsupported = {k: cfg.get(k) for k in ("face", "tr3_head", "kato_aux", "role_audio", "flow_only")
                   if cfg.get(k)} | ({"n_gest": cfg["n_gest"]} if cfg.get("n_gest") else {})
    if cfg.get("fusion") != "xattn" or cfg.get("visual_indices") is not None or unsupported:
        sys.exit(f"unsupported configuration: fusion {cfg.get('fusion')}, {unsupported}")
    have = [lang for lang in ("ja", "en") if any(k.startswith(f"audio_enc_{lang}.") for k in state)]
    langs = a.languages.split(",") if a.languages else have
    if missing := set(langs) - set(have):
        sys.exit(f"the checkpoint has no audio encoder for {sorted(missing)} (has {have})")
    new_cfg = dict(head_dim=cfg["head_dim"], d=cfg["d"], layers=cfg["layers"], ff=cfg["ff"],
                   left_context=cfg["left_context"], audio_languages=langs, start_head=cfg["start_head"],
                   reg_head=cfg["reg_head"], role_embed=cfg.get("role_embed", True))
    net = NodNet(**new_cfg)
    own = net.state_dict()
    keep = {k: v for k, v in state.items() if k in own}
    dropped = sorted({k.split(".")[0] for k in state if k not in own})
    net.load_state_dict(keep, strict=True)
    stats = np.load(a.run / "stats.npz")
    mean, std = stats["mean"][:cfg["head_dim"]], stats["std"][:cfg["head_dim"]]
    info = dict(source=str(a.run.resolve().name), epoch=int(ck.get("epoch", -1)), languages=langs,
                features=list(FEATURES), note=a.note, exported=datetime.date.today().isoformat())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(format=FORMAT, mode=a.mode, cfg=new_cfg, state=keep, mean=mean.astype(np.float32),
                    std=std.astype(np.float32), merge_gap=float(ck.get("merge_gap", 0.2)), info=info), a.out)
    n = sum(v.numel() for v in keep.values())
    print(f"{a.out}: {a.mode}, audio encoders {langs}, {n / 1e6:.2f}M values, dropped {dropped or 'nothing'}")


if __name__ == "__main__":
    main()
