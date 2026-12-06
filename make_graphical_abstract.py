"""Render the graphical abstract to results/figures/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from pathlib import Path
OUT = str(Path(__file__).resolve().parents[1] / "results" / "figures" / "graphical_abstract")
Path(OUT).parent.mkdir(parents=True, exist_ok=True)
fig = plt.figure(figsize=(13.28, 5.31), dpi=200)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 133); ax.set_ylim(0, 53); ax.axis("off")

INK = "#1F2A37"; MUTE = "#55606E"
C_PROB, C_IN, C_HEAD, C_TAIL, C_FUSE, C_RES, C_CSS = "#FCE8E6", "#E8EEF9", "#FDF1DC", "#E3F4E8", "#EDE6F7", "#E6F4F1", "#FFF6D6"

def box(x, y, w, h, fc, ec="#3A4655", lw=1.0, r=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.25,rounding_size={r}", fc=fc, ec=ec, lw=lw))
def txt(x, y, s, fs=8, w="normal", c=INK, ha="center", va="center"):
    ax.text(x, y, s, fontsize=fs, fontweight=w, color=c, ha=ha, va=va, linespacing=1.25)
def arrow(x1, y1, x2, y2, c="#3A4655", lw=1.2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=lw))

# Title
txt(66.5, 50.6, "MultiScaleFERNet: multi-resolution residual-attention network with learned fusion for patient-monitoring FER",
    fs=11.5, w="bold")

# ---------------- Panel 1: Problem ----------------
box(1.2, 4.5, 23, 41.5, C_PROB, r=1.5)
txt(12.7, 43.2, "1  Problem", fs=10, w="bold")
txt(12.7, 35.5, "FER as a contactless\nsignal for patient\nmonitoring", fs=8.2)
txt(12.7, 25.5, "Baseline (Bisogni et al.,\nIEEE TII 2022): three CNNs\ncombined by a fixed\nsum / product score rule", fs=7.6, c=MUTE)
txt(12.7, 14.2, "Accuracy treats all errors\nequally — but reading a\ndistressed patient as calm\nis a missed alert", fs=7.6, c=MUTE)
txt(12.7, 7.2, "Dataset: KDEF, 7 expressions\n4,898 images, 50/50 split", fs=7.2, w="bold")

arrow(24.8, 25, 27.2, 25)

# ---------------- Panel 2: Method ----------------
box(27.6, 4.5, 55, 41.5, "#F7F9FC", r=1.5)
txt(55.1, 43.2, "2  Proposed method", fs=10, w="bold")
# input
box(29.6, 21.5, 7.2, 7, C_IN); txt(33.2, 25, "Face\ncrop\n200²", fs=7)
rows = [(34.5, "48×48"), (25.0, "96×96"), (15.5, "192×192")]
for y, lab in rows:
    arrow(37.2, 25, 39.2, y + 2.6)
    box(39.4, y, 7.2, 5.2, C_IN); txt(43.0, y + 2.6, lab, fs=7)
    arrow(46.9, y + 2.6, 48.3, y + 2.6)
    box(48.5, y, 7.4, 5.2, C_HEAD); txt(52.2, y + 2.6, "Head", fs=7)
    arrow(56.2, y + 2.6, 57.6, y + 2.6)
    box(57.8, y, 10.2, 5.2, C_TAIL); txt(62.9, y + 2.6, "4× Residual\n+ SE blocks", fs=6.6)
    arrow(68.3, y + 2.6, 70.2, 25.0)
box(70.4, 19.8, 10.6, 10.4, C_FUSE); txt(75.7, 25, "Learned\nfeature-level\nfusion\n(192→128→7)", fs=6.8)
txt(55.1, 12.4, "vs. baseline: fixed score rule → trainable fusion head;\nplain conv blocks → residual + Squeeze-and-Excitation tail;\nheads warm-started from per-resolution CNNs", fs=7.2, c=MUTE)
box(29.4, 5.0, 51.4, 3.6, C_CSS, ec="#B08900")
txt(55.1, 6.9, "New metric — Clinical Safety Score (CSS): missed distress cost 2.0 › false alarm 1.0 › same-group 0.5", fs=6.6, w="bold", c="#5C4600")

arrow(83.1, 25, 85.5, 25)

# ---------------- Panel 3: Results ----------------
box(85.9, 4.5, 46, 41.5, C_RES, r=1.5)
txt(108.9, 43.2, "3  Key results (KDEF)", fs=10, w="bold")

# bar chart inset: accuracy
bx = fig.add_axes([0.665, 0.42, 0.155, 0.37])
names = ["CNN₁", "CNN₂", "CNN₃", "Sum\nrule", "Ours"]
vals = [73.88, 76.16, 77.31, 78.61, 83.51]
cols = ["#9AA5B1"] * 4 + ["#2E7D6B"]
b = bx.bar(names, vals, color=cols, width=0.65)
for rect, v in zip(b, vals):
    bx.text(rect.get_x() + rect.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", fontsize=6.5, color=INK)
bx.set_ylim(70, 87); bx.set_ylabel("Accuracy (%)", fontsize=7)
bx.tick_params(labelsize=6.5); bx.spines[["top", "right"]].set_visible(False)
bx.set_facecolor(C_RES); bx.axhline(82.63, ls="--", lw=0.8, color="#B0413E")
bx.text(-0.35, 82.63 + 0.45, "published baseline 82.63%", fontsize=5.8, color="#B0413E", ha="left")

# key numbers
kx = 123.5
txt(kx, 38.0, "+4.9 pts", fs=12, w="bold", c="#1B5E50")
txt(kx, 34.6, "vs. sum-rule fusion\n95% CI 3.4–6.4\nMcNemar, Holm p < 0.001", fs=6.4, c=MUTE)
txt(kx, 27.2, "89.4%", fs=12, w="bold", c="#1B5E50")
txt(kx, 23.6, "distress recall\n(vs. 83.8%)", fs=6.4, c=MUTE)
txt(kx, 17.2, "CSS 0.907", fs=11, w="bold", c="#1B5E50")
txt(kx, 14.3, "(vs. 0.868)", fs=6.4, c=MUTE)

txt(108.9, 9.6, "Significantly better than all reproduced baselines (3 CNNs, sum & product rule).\n"
               "Matches published 82.63% (p = 0.31). Ablations: no single component significant\n"
               "→ gain comes from the full pipeline and training recipe.", fs=6.5, c=INK)
txt(108.9, 5.6, "Single split, single run per model; subject-disjoint evaluation is future work.", fs=6.0, c=MUTE)

for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=300 if ext == "png" else None, facecolor="white")
print("saved")
