"""
Summary figure of the approach for the report (Jue). Grey: YourMT3+ as it is.
Teal: what we added or changed. Drawn by hand with matplotlib, no data needed.

Output:  outputs/summary_figure/summary_figure.pdf (for the report) and .png
Run (from the project folder):
    .venv/Scripts/python.exe tools/make_summary_figure.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

INK = "#2b2b2b"
GREY_FILL, GREY_EDGE = "#f1f1f1", "#9a9a9a"
OURS_FILL, OURS_EDGE, OURS_TEXT = "#e3f2f0", "#1f7a70", "#13574f"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})

fig = plt.figure(figsize=(7.0, 3.05))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 43.6)
ax.axis("off")


def box(x, y, w, h, ours=False, dashed=False, lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=OURS_FILL if ours else GREY_FILL, ec=OURS_EDGE if ours else GREY_EDGE,
                                lw=lw, ls=(0, (3, 2)) if dashed else "-"))


def text(x, y, s, size=7, bold=False, color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal", color=color, ha=ha, va=va, **kw)


def arrow(x0, y0, x1, y1, color=INK, dashed=False, lw=0.9):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, color=color, lw=lw,
                                 ls=(0, (3, 2)) if dashed else "-", shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------- main row
TOP, H = 23.5, 15.5          # boxes from y=TOP to TOP+H
title_y = TOP + H - 2.3

# 1. singing audio
box(0.8, TOP, 11.4, H)
text(6.5, title_y, "Singing", bold=True)
t = np.linspace(0, 1, 400)
wave = np.sin(2 * np.pi * 14 * t) * (0.35 + 0.65 * np.abs(np.sin(2 * np.pi * 1.6 * t))) * np.exp(-0.6 * t)
ax.plot(1.8 + 9.4 * t, TOP + 6.5 + 3.2 * wave, color=INK, lw=0.5)
text(6.5, TOP + 1.9, "audio, 16 kHz", size=6, color="#555")

# 2. spectrogram in 2 s pieces
box(14.2, TOP, 12.4, H)
text(20.4, title_y, "Spectrogram", bold=True)
rng = np.random.default_rng(3)
spec = rng.random((10, 24)) ** 3
for k in range(24):
    spec[2 + (k // 6) % 4, k] += 1.2
    spec[5 + (k // 6) % 4, k] += 0.6
ax.imshow(spec, extent=(15.2, 25.6, TOP + 3.6, TOP + 10.4), cmap="Greys", aspect="auto", origin="lower", zorder=3)
for xs in (17.8, 20.4, 23.0):
    ax.plot([xs, xs], [TOP + 3.3, TOP + 10.7], color="#c0392b", lw=0.6, ls=(0, (2, 1.5)), zorder=4)
text(20.4, TOP + 1.9, "2.048 s pieces", size=6, color="#555")

# 3. encoder
box(28.6, TOP, 12.6, H)
text(34.9, title_y, "Encoder", bold=True)
text(34.9, TOP + 8.6, "Perceiver-TF\n+ mixture of\nexperts", size=6.3, linespacing=1.25)
text(34.9, TOP + 1.9, "21 M weights", size=6, color="#555")

# 4. decoder
box(43.2, TOP, 16.6, H)
text(51.5, title_y, "Decoder", bold=True)
text(51.5, TOP + 10.1, "multi-channel T5,\nwrites note tokens", size=6.3, linespacing=1.25)
tokens = [("t", "52"), ("on", "64"), ("t", "80"), ("off", "64")]
tx = 44.2
for kind, val in tokens:
    is_time = kind == "t"
    ax.add_patch(Rectangle((tx, TOP + 3.6), 3.5, 2.6, fc=OURS_FILL if is_time else "white",
                           ec=OURS_EDGE if is_time else GREY_EDGE, lw=0.6))
    text(tx + 1.75, TOP + 4.9, f"{kind} {val}", size=4.6)
    tx += 3.85
text(51.5, TOP + 1.9, "26 M weights", size=6, color="#555")

# 5. post-processing (ours)
box(61.8, TOP, 15.2, H, ours=True)
text(69.4, title_y, "Post-processing", bold=True, color=OURS_TEXT)
text(69.4, TOP + 7.6, "split rule\n(merged notes)\n\nonset snapping\n(late note starts)", size=6.1, linespacing=1.2,
     color=OURS_TEXT)

# 6. MIDI
box(79.0, TOP, 20.2, H)
text(89.1, title_y, "MIDI notes", bold=True)
notes = [(0.0, 0.18, 3), (0.2, 0.33, 5), (0.35, 0.47, 6), (0.49, 0.74, 5), (0.76, 0.98, 2)]
for start, end, pitch in notes:
    ax.add_patch(Rectangle((80.4 + 17.4 * start, TOP + 3.4 + 1.05 * pitch), 17.4 * (end - start) - 0.3, 0.85,
                           fc=INK, ec="none"))
text(89.1, TOP + 1.9, "onset, offset, pitch", size=6, color="#555")

for x0, x1 in ((12.2, 14.2), (26.6, 28.6), (41.2, 43.2), (59.8, 61.8), (77.0, 79.0)):
    arrow(x0, TOP + H / 2, x1, TOP + H / 2)

# ---------------------------------------------------------------- bottom row
BOT, BH = 1.0, 18.4

# fine-tuning (ours), under encoder + decoder
box(14.2, BOT, 45.6, BH, ours=True)
text(15.4, BOT + BH - 2.2, "Fine-tuning on 8.3 h of singing", bold=True, color=OURS_TEXT, ha="left")
text(15.4, BOT + BH - 5.0, "CSD English songs 1–40 + N20EMv2 train; best step on N20EMv2 valid", size=6.1,
     color=OURS_TEXT, ha="left")
chips = [("LoRA r4", "0.3 M"), ("LoRA r16", "1.2 M"), ("Decoder only", "26 M"), ("Full", "47 M")]
cx = 15.4
for name, size in chips:
    ax.add_patch(FancyBboxPatch((cx, BOT + 6.4), 10.3, 4.6, boxstyle="round,pad=0,rounding_size=0.8",
                                fc="white", ec=OURS_EDGE, lw=0.6))
    text(cx + 5.15, BOT + 9.5, name, size=6.3, bold=True, color=OURS_TEXT)
    text(cx + 5.15, BOT + 7.6, f"{size} trained", size=5.6, color=OURS_TEXT)
    cx += 11.0
text(15.4, BOT + 3.3, "+ Gaussian time loss: soft targets on the time tokens (σ = 20 ms),", size=6.1,
     color=OURS_TEXT, ha="left")
text(15.4, BOT + 1.4, "   so a note start 10 ms off costs less than one 500 ms off", size=6.1, color=OURS_TEXT, ha="left")
# fine-tuning trains the encoder and decoder
arrow(34.9, BOT + BH, 34.9, TOP, color=OURS_EDGE, dashed=True)
arrow(51.5, BOT + BH, 51.5, TOP, color=OURS_EDGE, dashed=True)
text(36.0, (BOT + BH + TOP) / 2, "frozen in decoder-only", size=5.5, color=OURS_TEXT, ha="left")

# faster inference (ours), under post-processing + MIDI
box(61.8, BOT, 37.4, BH, ours=True)
text(63.0, BOT + BH - 2.2, "Faster, smaller inference", bold=True, color=OURS_TEXT, ha="left")
lines = ["singing-only decoding: 1 of 13 channels,", "   13× smaller KV cache",
         "+ bfloat16, batch 64: 2.4× faster, same quality",
         "INT8 on the CPU: 3.6× smaller model", "merged LoRA: no extra cost"]
for i, line in enumerate(lines):
    text(63.0, BOT + BH - 5.2 - 2.35 * i, ("• " if not line.startswith("   ") else "  ") + line.strip(), size=6.1,
         color=OURS_TEXT, ha="left")

# evaluation, bottom left
box(0.8, BOT, 11.4, BH)
text(6.5, BOT + BH - 2.2, "Evaluation", bold=True)
text(6.5, BOT + 8.0, "6 test sets\nnever seen in\ntraining\n\nCOn, COnP,\nCOnPOff\n+ error types", size=5.9,
     linespacing=1.2)

# legend
ax.add_patch(Rectangle((79.2, 40.6), 2.2, 1.6, fc=OURS_FILL, ec=OURS_EDGE, lw=0.6))
text(81.9, 41.4, "our changes", size=6, ha="left", color=OURS_TEXT)
ax.add_patch(Rectangle((90.0, 40.6), 2.2, 1.6, fc=GREY_FILL, ec=GREY_EDGE, lw=0.6))
text(92.7, 41.4, "YourMT3+", size=6, ha="left")

OUT = Path(__file__).resolve().parents[1] / "outputs" / "summary_figure"
OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"summary_figure.{ext}", dpi=300)
print(f"Saved {OUT / 'summary_figure.pdf'} and .png")
