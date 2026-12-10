#!/usr/bin/env python3
"""Plot the test performance of the released models (the figure in the README).

    python tools/plot_performance.py docs/results.json \
        --out docs/img/performance.png --dark-out docs/img/performance_dark.png

results.json: {"offline"|"online": {"kyoto"|"chiba": {"visual"|"both": {"event_f1": ..}}}}
(event F1 at a threshold of 0.5). Requires matplotlib.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

THEMES = {  # colors match GitHub's light / dark page so the PNG sits on the README without a frame
    "light": dict(bg="#ffffff", ink="#1f2328", ink2="#59636e", muted="#818b98", grid="#e6e8eb",
                  band="#f3f4f6", offline="#2a78d6", online="#f5a300"),
    "dark": dict(bg="#0d1117", ink="#f0f6fc", ink2="#9198a1", muted="#7d8590", grid="#262c36",
                 band="#161b22", offline="#3987e5", online="#f5bd00"),
}
CORPORA = [("kyoto", "Ours", "two-party casual conversation"),
           ("chiba", "Chiba", "three-party conversation")]


def plot(res, out, theme):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": True})
    fig = plt.figure(figsize=(8, 3.9), dpi=200, facecolor=c["bg"])
    ax = fig.add_axes((0.07, 0.2, 0.91, 0.55), facecolor=c["bg"])
    fig.text(0.02, 0.94, "Nod detection on held-out conversations", fontsize=13, weight="bold", color=c["ink"])
    fig.text(0.02, 0.875, "Event F1 at threshold 0.5 · models trained on Ours + Chiba (Japanese)",
             fontsize=8.5, color=c["ink2"])
    x = np.arange(len(CORPORA))
    w = 0.34
    for k, (mode, color, label) in enumerate([("offline", c["offline"], "offline (annotation)"),
                                              ("online", c["online"], "online (real time, no lookahead)")]):
        if mode not in res:
            continue
        both = [res[mode][key]["both"]["event_f1"] for key, _, _ in CORPORA]
        vis = [res[mode][key]["visual"]["event_f1"] for key, _, _ in CORPORA]
        xs = x + (k - 0.5) * w
        ax.bar(xs, both, width=w * 0.92, color=color, lw=0, zorder=2, label=label)
        for xi, b, v in zip(xs, both, vis):
            ax.text(xi, b + 0.015, f"{b:.2f}", ha="center", va="bottom", fontsize=8, color=c["ink"])
            ax.plot([xi - w * 0.4, xi + w * 0.4], [v, v], color=c["bg"], lw=1.2, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{name}\n{sub}" for _, name, sub in CORPORA], fontsize=8.5, color=c["ink2"])
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.5, len(CORPORA) - 0.5)
    ax.set_ylabel("event F1", fontsize=8.5, color=c["ink2"])
    ax.tick_params(colors=c["muted"], labelcolor=c["ink2"], labelsize=8, length=3, width=0.6)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=c["grid"], lw=0.6, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(c["muted"])
    leg = ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.2), ncol=2, frameon=False, fontsize=8)
    for t in leg.get_texts():
        t.set_color(c["ink2"])
    fig.text(0.02, 0.03, "Bars: video + own and partner speech. Thin line in each bar: video only. "
             "Speakers and conversations of the test sets were not used in training.", fontsize=7, color=c["muted"])
    fig.savefig(out, facecolor=c["bg"])
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/img/performance.png"))
    ap.add_argument("--dark-out", type=Path, default=Path("docs/img/performance_dark.png"))
    a = ap.parse_args()
    res = json.loads(a.results.read_text())
    plot(res, a.out, "light")
    plot(res, a.dark_out, "dark")
    print(f"-> {a.out}\n-> {a.dark_out}")


if __name__ == "__main__":
    main()
