#!/usr/bin/env python3
"""Train and val loss vs optimizer step, from the history train.py writes.

  python plot_loss.py                                   lfm2.5-350m-triage.history.json -> loss_curve.png
  python plot_loss.py --history X.history.json --out X.png
Works while training is still running (plots what has been logged so far).
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
SURFACE, TEXT, TEXT_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
TRAIN, VAL = "#2a78d6", "#eb6834"   # categorical slots 1 and 2, validated on SURFACE
SMOOTH = 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", default=os.path.join(HERE, C.MODEL_DIR + ".history.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "loss_curve.png"))
    args = ap.parse_args()
    h = json.load(open(args.history))
    ts, tl = zip(*h["train"])
    mean = [sum(tl[max(0, i - SMOOTH + 1):i + 1]) / len(tl[max(0, i - SMOOTH + 1):i + 1]) for i in range(len(tl))]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
                         "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2})
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ax.plot(ts, mean, color=TRAIN, lw=2, label=f"train loss, mean of last {SMOOTH} steps")
    if h["val"]:
        vs, vl = zip(*h["val"])
        ax.plot(vs, vl, color=VAL, lw=2, marker="o", ms=5, mec=SURFACE, mew=1.5,
                label="val loss (held-out val split, both steps)")
        lo, hi = min(min(mean), min(vl)), max(max(mean), max(vl))
        ax.set_ylim(lo / 1.6, hi * 1.6)
    for e in h.get("epoch_ends", [])[:-1]:
        ax.axvline(e, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.text(e, 0.98, f" epoch {h['epoch_ends'].index(e) + 2} ", transform=ax.get_xaxis_transform(),
                ha="left", va="top", color=TEXT_2, fontsize=9)
    if h.get("best"):
        bs, bl = h["best"]
        ax.plot([bs], [bl], "o", ms=11, mfc="none", mec=TEXT, mew=1.5, zorder=5)
        ax.annotate(f"best: step {bs}, val loss {bl:.4f}\n(weights kept)", (bs, bl), xytext=(0, 14),
                    textcoords="offset points", ha="center" if bs < 0.9 * h.get("steps", 1e9) else "right",
                    va="bottom", color=TEXT, fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec="none", alpha=0.9))

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    # label the 2x and 5x minor ticks too, so a range inside one decade still has numbers
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: f"{y:g}" if f"{y:.0e}"[0] in "25" else ""))
    ax.set_xlim(0, h.get("steps", ts[-1]))
    ax.set_xlabel("optimizer step (batch 4 x 2 accumulation)")
    ax.set_ylabel("loss, answer tokens only (log scale)")
    ax.grid(True, which="major", axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(length=0)
    done = f"{ts[-1]}/{h['steps']} steps" if "steps" in h else f"{ts[-1]} steps"
    ax.set_title(f"{C.MODEL_DIR}: train and val loss ({done})", loc="left", fontsize=12,
                 color=TEXT, pad=12)
    ax.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=TEXT_2)
    fig.tight_layout()
    fig.savefig(args.out, facecolor=SURFACE)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
