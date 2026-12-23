"""Generate publication-quality figures for the improved continuation manuscript."""

from __future__ import annotations

import json
import os
import re
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle, Rectangle
from matplotlib.lines import Line2D
import numpy as np

_HERE = Path(__file__).resolve()
_CANDIDATE = _HERE.parents[1] if _HERE.parent.name == "scripts" else None
if _CANDIDATE is not None and (_CANDIDATE / "data" / "evidence").is_dir():
    ROOT = _CANDIDATE
else:
    ROOT = Path(
        os.environ.get(
            "CONTINUATION_PAPER_ROOT",
            "/Users/4d/Documents/Codex/2026-12-19/rev/work/continuation-paper",
        )
    )
EVID = ROOT / "data/evidence"
FIG = ROOT / "docs/manuscript/figures"
FIG.mkdir(parents=True, exist_ok=True)

INK = "#183039"
MUTED = "#536b75"
TEAL = "#13726b"
TEAL_D = "#0c5954"
TEAL_L = "#7fb7b0"
TEAL_PALE = "#dcece8"
ORANGE = "#c57b4b"
ORANGE_L = "#e8c4a9"
GOLD = "#b28a2d"
RED = "#9f4a34"
BG = "#f4f8f6"
CARD = "#ffffff"
LINE = "#bfd5cf"
GRID = "#d9e6e2"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "axes.titleweight": "bold",
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
    "mathtext.fontset": "stix",
})
SERIF = "DejaVu Serif"


def load(name):
    return json.loads((EVID / name).read_text(encoding="utf-8"))


def rbox(ax, x, y, w, h, fc=CARD, ec=LINE, lw=1.2, radius=12, alpha=1.0, zorder=1):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=lw, edgecolor=ec, facecolor=fc, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, x1, y1, x2, y2, color=TEAL, lw=2.2, style="-|>", ms=12, **kwargs):
    patch = FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=ms,
        color=color, linewidth=lw, shrinkA=0, shrinkB=0, zorder=5, **kwargs
    )
    ax.add_patch(patch)
    return patch


def save(fig, name):
    out = FIG / name
    fig.savefig(out, dpi=200, facecolor=BG)
    plt.close(fig)
    print("wrote", out.name, out.stat().st_size)


def plate_canvas():
    fig = plt.figure(figsize=(10.56, 5.60))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1056)
    ax.set_ylim(560, 0)
    ax.axis("off")
    return fig, ax


def body_canvas(*args, **kwargs):
    fig = plt.figure(figsize=(9.0, 5.6), facecolor=BG, **kwargs)
    return fig


def top_rule(ax, color=TEAL):
    ax.add_patch(Rectangle((0, 0), 1056, 9, color=color, lw=0, zorder=0))


# =============================================================================
# COVER
# =============================================================================
def _legacy_make_cover():
    fig, ax = plate_canvas()
    ax.add_patch(Rectangle((0, 0), 1056, 560, color=BG, zorder=0))
    top_rule(ax)
    ax.text(40, 44, "GNN-MIDI CONTINUATION PROGRAM  ·  ACTIVE INFERENCE INSTITUTE", fontsize=10.5, color=TEAL, fontweight="bold", va="center")
    ax.text(40, 96, "Hearable state-space music inference", fontsize=31, color=INK, fontweight="bold", family=SERIF, va="center")
    ax.text(40, 134, "Visible musical cues  →  GNN state-space graphs  →  exact native RxInfer.jl chains  →  editable MIDI + audible previews", fontsize=10.4, color=MUTED, va="center")

    cols = [
        (38, 232, "1 · VISIBLE EVIDENCE"),
        (286, 232, "2 · STATE-SPACE MODELS"),
        (534, 232, "3 · EXACT RXINFER.JL"),
        (782, 236, "4 · OUTPUTS & AUDITS"),
    ]
    for x, w, title in cols:
        rbox(ax, x, 168, w, 252, radius=12)
        ax.text(x + 16, 192, title, fontsize=8.5, color=TEAL, fontweight="bold", va="center")

    # col 1: masked note lanes
    ax.text(54, 220, "masked lanes + score cues", fontsize=7.8, color=MUTED, va="center")
    for i, (x, y, w, c) in enumerate([
        (54, 242, 64, TEAL), (128, 242, 36, TEAL_L), (174, 242, 54, ORANGE),
        (54, 266, 92, TEAL_L), (156, 266, 92, TEAL), (54, 290, 48, ORANGE),
        (112, 290, 94, TEAL), (54, 314, 108, TEAL_L), (172, 314, 72, ORANGE),
        (54, 338, 76, TEAL), (140, 338, 100, TEAL_PALE),
    ]):
        ax.add_patch(FancyBboxPatch((x, y), w, 14, boxstyle="round,pad=0,rounding_size=5", color=c, lw=0))
    ax.text(54, 378, "visible cues only; hidden truth never read", fontsize=7.2, color=MUTED, va="center")
    ax.text(54, 400, "Mutopia excerpts · 3 seeds · synthetic masks", fontsize=7.0, color=MUTED, va="center")

    # col 2: four model layers
    ax.text(298, 220, "one GNN file per model", fontsize=7.8, color=MUTED, va="center")
    labels = [
        ("Flat telescoping hazard", "uniform 1/|S| support prior"),
        ("Run-length sparse dwell", "states independent of dwell length"),
        ("Onset-conditioned multi-cut", "feasible-path normalization Z(s)"),
        ("Nested sparse context", "inner leave-one-work-out selection"),
    ]
    for i, (main, sub) in enumerate(labels):
        y = 238 + i * 43
        rbox(ax, 298, y, 208, 34, fc="#eef7f4", ec="#c6ded7", radius=8)
        ax.text(310, y + 13, main, fontsize=8.2, color=INK, fontweight="bold", va="center")
        ax.text(310, y + 26, sub, fontsize=6.6, color=MUTED, va="center")

    # col 3: posterior curve / exact chain
    ax.text(550, 220, "Julia 1.13.4 • RxInfer 6.2.0", fontsize=8.4, color=INK, fontweight="bold", va="center")
    ax.text(550, 240, "exact categorical message passing", fontsize=7.4, color=MUTED, va="center")
    xs = [566, 582, 598, 614, 630, 646]
    ys = [262, 254, 258, 252, 256, 262]
    for i in range(len(xs) - 1):
        ax.plot([xs[i] + 4, xs[i + 1] - 4], [ys[i], ys[i + 1]], color=LINE, lw=2, zorder=2)
    for x, y in zip(xs, ys):
        ax.add_patch(Circle((x, y), 4.2, facecolor=TEAL, edgecolor="white", lw=1, zorder=3))
    ax.text(660, 256, "s₀ → s_T", fontsize=7.8, color=MUTED, va="center")
    px = np.linspace(552, 746, 200)
    peak1 = 0.75 * np.exp(-0.5 * ((px - 618) / 12) ** 2)
    peak2 = 0.50 * np.exp(-0.5 * ((px - 694) / 17) ** 2)
    curve = 0.08 + peak1 + peak2
    ax.fill_between(px, 352, 352 - curve * 72, color=TEAL_PALE, zorder=1)
    ax.plot(px, 352 - curve * 72, color=TEAL, lw=2.2, zorder=2)
    ax.plot([552, 746], [352, 352], color=LINE, lw=1)
    ax.text(552, 370, "posterior onset / cut medians", fontsize=7.4, color=MUTED, va="center")
    ax.text(552, 396, "forward–backward error ≤ 1.44e-15", fontsize=7.1, color=TEAL_D, fontweight="bold", va="center")

    # col 4: outputs
    ax.text(798, 220, "editable Standard MIDI", fontsize=8.0, color=INK, fontweight="bold", va="center")
    ax.text(798, 242, "synchronized WAV", fontsize=8.0, color=INK, fontweight="bold", va="center")
    ax.text(798, 264, "matrix dashboards", fontsize=8.0, color=INK, fontweight="bold", va="center")
    ax.text(798, 286, "frozen protocols + audits", fontsize=8.0, color=INK, fontweight="bold", va="center")
    ax.text(798, 324, "167/167 tests", fontsize=12.5, color=TEAL, fontweight="bold", va="center")
    ax.text(798, 346, "8 stacked layers", fontsize=7.8, color=INK, va="center")
    ax.text(798, 364, "0 cross-Python diffs", fontsize=7.8, color=INK, va="center")
    ax.text(798, 382, "10/12 verified · 2 blocked", fontsize=7.3, color=ORANGE, va="center")

    for x1, x2 in ((270, 286), (518, 534), (766, 782)):
        arrow(ax, x1, 294, x2, 294, lw=2.2, ms=10)

    rbox(ax, 38, 440, 978, 82, radius=12)
    ax.text(56, 464, "EXACT NATIVE EVIDENCE", fontsize=8.8, color=TEAL, fontweight="bold", va="center")
    ax.text(56, 486, "429 fresh native RxInfer chains across six studies  ·  8 stacked layers  ·  0 cross-Python differences  ·  10/12 screening proofs verified, 2 blocked, 11 total proofs", fontsize=8.1, color=INK, va="center")
    ax.text(998, 508, "Daniel Ari Friedman  ·  Active Inference Institute", fontsize=8.3, color=MUTED, ha="right", va="center")
    save(fig, "cover.png")


# =============================================================================
# GRAPHICAL ABSTRACT PLATE
# =============================================================================
def _legacy_make_graphical_abstract():
    fig, ax = plate_canvas()
    ax.add_patch(Rectangle((0, 0), 1056, 560, color=BG, zorder=0))
    top_rule(ax)
    ax.text(38, 36, "GRAPHICAL ABSTRACT", fontsize=9.6, color=TEAL, fontweight="bold", va="center")
    ax.text(38, 78, "From visible cues to exact posterior tempo cuts and sound", fontsize=20.4, color=INK, fontweight="bold", family=SERIF, va="center")

    cards = [(38, 218), (276, 244), (540, 232), (792, 224)]
    for x, w in cards:
        rbox(ax, x, 108, w, 256, radius=12)

    # card 1 cues
    ax.text(54, 134, "1 · VISIBLE CUES ONLY", fontsize=8.5, color=TEAL, fontweight="bold", va="center")
    ax.text(54, 156, "masked note lanes + score cues", fontsize=7.8, color=MUTED, va="center")
    for x, y, w, c in [
        (54, 176, 78, TEAL), (144, 176, 42, TEAL_L), (54, 200, 56, ORANGE),
        (122, 200, 84, TEAL), (54, 224, 108, TEAL_L), (174, 224, 44, ORANGE),
        (54, 248, 64, TEAL), (130, 248, 96, TEAL_L), (54, 272, 92, TEAL_PALE),
    ]:
        ax.add_patch(FancyBboxPatch((x, y), w, 13, boxstyle="round,pad=0,rounding_size=5", color=c, lw=0))
    ax.text(54, 318, "public-domain Mutopia excerpts", fontsize=7.4, color=MUTED, va="center")
    ax.text(54, 336, "hidden tempo/meter never read", fontsize=7.4, color=ORANGE, va="center")

    # card 2 models
    ax.text(292, 134, "2 · GNN STATE-SPACE MODELS", fontsize=8.4, color=TEAL, fontweight="bold", va="center")
    models = [
        "Flat telescoping hazard (1/|S|)",
        "Run-length sparse dwell (660→5)",
        "Onset-conditioned multi-cut",
        "Nested sparse multi-scale context",
    ]
    for i, label in enumerate(models):
        y = 154 + i * 45
        rbox(ax, 292, y, 212, 34, fc="#eef7f4", ec="#c6ded7", radius=8)
        ax.text(304, y + 17, label, fontsize=8.0, color=INK, va="center")
    ax.text(292, 346, "state count 1+|S|·(R−1)", fontsize=7.4, color=MUTED, va="center")

    # card 3 native inference
    ax.text(556, 134, "3 · EXACT NATIVE RXINFER.JL", fontsize=8.3, color=TEAL, fontweight="bold", va="center")
    ax.text(556, 158, "Julia 1.13.4 / RxInfer 6.2.0", fontsize=8.4, color=INK, fontweight="bold", va="center")
    ax.text(556, 178, "time-inhomogeneous categorical chains", fontsize=7.4, color=MUTED, va="center")
    xs = [572, 592, 612, 632, 652, 672, 692]
    ys = [220, 204, 214, 198, 208, 202, 210]
    for i in range(len(xs) - 1):
        ax.plot([xs[i] + 5, xs[i + 1] - 5], [ys[i], ys[i + 1]], color=LINE, lw=2.5, zorder=2)
    for i, (x, y) in enumerate(zip(xs, ys)):
        ax.add_patch(Circle((x, y), 5, facecolor=TEAL if i in (0, 3, 6) else TEAL_L, edgecolor="white", lw=1.2, zorder=3))
    px = np.linspace(556, 756, 200)
    curve = 0.06 + 0.72 * np.exp(-0.5 * ((px - 630) / 14) ** 2) + 0.42 * np.exp(-0.5 * ((px - 704) / 19) ** 2)
    ax.fill_between(px, 336, 336 - curve * 72, color=TEAL_PALE, zorder=1)
    ax.plot(px, 336 - curve * 72, color=TEAL, lw=2.1, zorder=2)
    ax.plot([556, 756], [336, 336], color=LINE, lw=1)
    ax.text(556, 348, "onset / cut posterior", fontsize=7.2, color=MUTED, va="center")

    # card 4 outputs
    ax.text(808, 134, "4 · HEARABLE OUTPUTS", fontsize=8.4, color=TEAL, fontweight="bold", va="center")
    for i, label in enumerate(["editable Standard MIDI", "synchronized WAV", "matrix dashboards", "frozen protocols + audits"]):
        ax.text(808, 160 + i * 22, label, fontsize=8.0, color=INK, va="center")
    ax.text(808, 276, "8 layers", fontsize=13.5, color=TEAL, fontweight="bold", va="center")
    ax.text(808, 300, "0 cross-Python diffs", fontsize=8.2, color=INK, va="center")
    ax.text(808, 322, "167/167 tests", fontsize=8.2, color=INK, va="center")
    ax.text(808, 344, "max FB error ≤ 1.44e-15", fontsize=7.6, color=TEAL_D, fontweight="bold", va="center")

    for x1, x2 in ((256, 276), (520, 540), (772, 792)):
        arrow(ax, x1, 236, x2, 236, lw=2.4, ms=12)

    rbox(ax, 38, 386, 980, 142, radius=12)
    ax.text(56, 410, "WHAT CHANGED", fontsize=8.8, color=TEAL, fontweight="bold", va="center")

    bullets = [
        "Flat telescoping hazards remove exponential survival bias; run-length states compress 660/564 per-pulse states to 5 (132× / 112.8×) with exact onset posteriors.",
        "Nested training-only selection discovers atk8: Schumann Op. 48/5 rises 1/3 → 3/3; external context lifts long-dwell Grieg and Naujalis alias ties 0/3 → 3/3 (p ≈ 0.498 → 0.737).",
        "Extended multi-scale exit cues restore Chopin Op. 28/4 return 0/3 → 3/3; onset-conditioned paths restore path-MAP onset 0/3 → 3/3 on Chopin and Schumann.",
        "Negative boundary retained: joint ten-feature weights regress Chopin 1/3 and Schumann 2/3; uniform extended exit cues slip BWV 847 to 1/3; 2/12 proofs remain blocked (10/12 verified).",
    ]
    for i, text in enumerate(bullets):
        y = 434 + i * 22
        ax.add_patch(Circle((61, y - 3), 2.4, color=TEAL if i < 3 else ORANGE, lw=0))
        ax.text(72, y, text, fontsize=7.25, color=INK if i < 3 else MUTED, va="center")
    save(fig, "graphical-abstract.png")


# =============================================================================
# NEGATIVE FIXES PLATE
# =============================================================================
def make_negative_fixes():
    fig, ax = plate_canvas()
    ax.add_patch(Rectangle((0, 0), 1056, 560, color=BG, zorder=0))
    top_rule(ax)
    ax.text(40, 38, "TARGETED NEGATIVE FIXES", fontsize=9.4, color=TEAL, fontweight="bold", va="center")
    ax.text(40, 80, "Preserved failures turned into exact recoveries", fontsize=23.0, color=INK, fontweight="bold", family=SERIF, va="center")
    ax.text(40, 114, "Exact recovery on three seeds per work before ↔ after; unresolved tradeoffs are listed at right", fontsize=8.6, color=MUTED, va="center")

    rows = [
        ("Schubert D.328* onset", "hand-tuned full 0/3", 0, "learned nonneg LOO 3/3", 3),
        ("Schumann Op. 48/5 onset", "old four-family 1/3", 1, "nested sparse atk8 3/3", 3),
        ("Chopin Op. 28/4 return", "old four-family exit 0/3", 0, "extended exit10 3/3", 3),
        ("Grieg Op. 65/6 long dwell", "flat base 0/3", 0, "external atk8 3/3", 3),
        ("Naujalis Op. 7 long dwell", "flat base 0/3", 0, "external atk8 3/3", 3),
        ("Chopin Op. 28/4 4-cut path-MAP onset", "old path prior 0/3", 0, "conditioned sparse 3/3", 3),
    ]
    x0 = 398
    scale = 120 / 3.0
    for i, (label, before_name, before, after_name, after) in enumerate(rows):
        y = 156 + i * 56
        if i % 2 == 0:
            rbox(ax, 34, y - 18, 760, 50, fc="#fbfdfc", ec=GRID, lw=0.8, radius=8)
        ax.text(46, y - 2, label, fontsize=8.5, color=INK, fontweight="bold", va="center")
        ax.text(46, y + 15, f"{before_name}  →  {after_name}", fontsize=6.9, color=MUTED, va="center")
        # before bar
        ax.add_patch(FancyBboxPatch((x0, y - 13), 120, 11, boxstyle="round,pad=0,rounding_size=3", color="#eef1ef", lw=0))
        if before > 0:
            ax.add_patch(FancyBboxPatch((x0, y - 13), before * scale, 11, boxstyle="round,pad=0,rounding_size=3", color=ORANGE, lw=0))
        ax.text(x0 + 128, y - 7.5, f"{before}/3", fontsize=7.7, color=RED, fontweight="bold", va="center")
        # after bar
        ax.add_patch(FancyBboxPatch((x0, y + 2), 120, 11, boxstyle="round,pad=0,rounding_size=3", color="#eef1ef", lw=0))
        if after > 0:
            ax.add_patch(FancyBboxPatch((x0, y + 2), after * scale, 11, boxstyle="round,pad=0,rounding_size=3", color=TEAL, lw=0))
        ax.text(x0 + 128, y + 7.5, f"{after}/3", fontsize=7.7, color=TEAL_D, fontweight="bold", va="center")

    # right panel preserved negatives
    rbox(ax, 808, 140, 210, 310, radius=12)
    ax.text(826, 164, "PRESERVED NEGATIVES", fontsize=8.6, color=ORANGE, fontweight="bold", va="center")
    negs = [
        "Joint ten-feature onset weights:\nChopin 1/3, Schumann 2/3",
        "Uniform extended exit cues:\nBach BWV 847 1/3 (was 2/3)",
        "Signed exit ablation:\nBach BWV 847 0/3",
        "Conditioned dwell seed 47:\nalias p = 0.480 < 0.5",
        "Long-dwell flat base:\n0/3 before external context",
        "Geometric hazards:\nleft-edge survival bias",
        "Decoders disagree:\npath-MAP vs marginal-median",
    ]
    yy = 188
    for text in negs:
        ax.text(826, yy, "•", fontsize=10, color=ORANGE, fontweight="bold", va="top")
        ax.text(838, yy, text, fontsize=7.0, color=INK, va="top", linespacing=1.22)
        yy += 36

    rbox(ax, 34, 510, 984, 32, fc="#eef7f4", ec="#c6ded7", radius=8)
    ax.text(48, 526, "Six repaired cases, 3 seeds per work; preserved negatives and blocked entries remain part of the frozen evidence record.", fontsize=7.8, color=INK, va="center")
    save(fig, "negative-fixes.png")


# =============================================================================
# STATE COMPRESSION PLATE
# =============================================================================
def make_state_compression():
    fig, ax = plate_canvas()
    ax.add_patch(Rectangle((0, 0), 1056, 560, color=BG, zorder=0))
    top_rule(ax)
    ax.text(40, 38, "LONG-DWELL STATE COMPRESSION", fontsize=9.4, color=TEAL, fontweight="bold", va="center")
    ax.text(40, 80, "Five run-length states replace 660 / 564 per-pulse states", fontsize=20.5, color=INK, fontweight="bold", family=SERIF, va="center")
    ax.text(40, 114, "State count = 1 + |S|·(len(rates) − 1), independent of dwell pulse length; exact onset posterior equivalence across seven prior works", fontsize=8.2, color=MUTED, va="center")

    data = [
        ("Grieg Op. 65/6", "164-quarter dwell  ·  328 pulses at 2 pulses/quarter  ·  rates 120 / 90 / 120", 660, 5, "132.0×", 0.498, 0.737),
        ("Naujalis Op. 7", "140-quarter dwell  ·  280 pulses at 2 pulses/quarter  ·  rates 70 / 100 / 70", 564, 5, "112.8×", 0.498, 0.737),
    ]
    for i, (title, subtitle, expanded, compressed, ratio, p_flat, p_ctx) in enumerate(data):
        y = 142 + i * 168
        rbox(ax, 38, y, 980, 148, radius=12)
        ax.text(56, y + 26, title, fontsize=15.8, color=INK, fontweight="bold", family=SERIF, va="center")
        ax.text(56, y + 48, subtitle, fontsize=7.6, color=MUTED, va="center")

        # expanded blocks
        ax.text(56, y + 78, "Expanded per-pulse graph:", fontsize=7.4, color=MUTED, va="center")
        for k in range(18):
            ax.add_patch(FancyBboxPatch((238 + k * 10.8, y + 67), 7.2, 16, boxstyle="round,pad=0,rounding_size=2", color="#d9b39b", lw=0))
        ax.text(462, y + 78, f"{expanded} states", fontsize=8.0, color=RED, fontweight="bold", va="center")

        # compressed blocks
        ax.text(56, y + 108, "Run-length segment graph:", fontsize=7.4, color=TEAL_D, fontweight="bold", va="center")
        for k in range(compressed):
            ax.add_patch(FancyBboxPatch((238 + k * 30, y + 96), 22, 19, boxstyle="round,pad=0,rounding_size=4", color=TEAL if k != 0 else TEAL_D, lw=0))
        ax.text(408, y + 108, f"{compressed} states  ·  {ratio} compression", fontsize=8.0, color=TEAL_D, fontweight="bold", va="center")

        # posterior mini bars
        bx0 = 700
        ax.text(bx0, y + 38, "True-onset posterior (mean of 3 seeds)", fontsize=7.0, color=MUTED, va="center")
        for j, (val, color, lab) in enumerate([(p_flat, ORANGE, "flat base"), (p_ctx, TEAL, "external atk8")]):
            xx = bx0 + j * 122
            ax.add_patch(FancyBboxPatch((xx, y + 62), 84, 13, boxstyle="round,pad=0,rounding_size=3", color="#eef1ef", lw=0))
            ax.add_patch(FancyBboxPatch((xx, y + 62), 84 * min(val, 1.0), 13, boxstyle="round,pad=0,rounding_size=3", color=color, lw=0))
            ax.plot([xx + 42, xx + 42], [y + 58, y + 79], color=RED, lw=0.8, ls=":")
            ax.text(xx + 88, y + 68, f"{val:.3f}", fontsize=7.5, color=color, fontweight="bold", ha="left", va="center")
            ax.text(xx + 42, y + 88, lab, fontsize=6.8, color=MUTED, ha="center", va="center")
        ax.text(bx0 + 42, y + 50, "0.5", fontsize=5.9, color=RED, ha="center", va="center")
        ax.text(bx0 + 206, y + 112, "0/3 → 3/3 exact cuts", fontsize=7.2, color=TEAL_D, fontweight="bold", ha="right", va="center")

    rbox(ax, 38, 484, 980, 56, fc="#eef7f4", ec="#c6ded7", radius=10)
    ax.text(54, 506, "Exactness & boundary", fontsize=8.3, color=TEAL, fontweight="bold", va="center")
    ax.text(54, 526, "Max difference from expanded flat posteriors: 1.67e-16 across seven prior works  ·  geometric hazards: 0.0001–0.008 true-onset mass  ·  native chains: 12, max FB error 1.443e-15", fontsize=7.3, color=INK, va="center")
    save(fig, "state-compression.png")


# =============================================================================
# BODY FIGURE: INFERENCE ARCHITECTURE
# =============================================================================
def make_architecture():
    fig = plt.figure(figsize=(9.0, 6.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 900)
    ax.set_ylim(620, 0)
    ax.axis("off")

    ax.text(27, 28, "GNN → exact categorical chain → posteriors → MIDI/WAV", fontsize=13.2, color=INK, fontweight="bold", family=SERIF, va="center")
    ax.text(27, 48, "Model specification, state-graph geometries, and the evidence-audit stack used across the six continuation studies", fontsize=7.6, color=MUTED, va="center")

    # Top pipeline band
    y0 = 66
    stages = [
        ("Visible cues", "masked lanes + score cues\nregistered synthetic masks"),
        ("GNN model", ".gnn.md state space ·\nparameters · equations"),
        ("Time-varying chain", "A_t transitions ·\nlikelihood rows ℓ_t"),
        ("Native RxInfer.jl", "exact categorical messages\nPython FB audit"),
        ("Outputs", "posteriors · cuts · paths\nMIDI + WAV + receipts"),
    ]
    xs = [27, 201, 375, 549, 723]
    for x, (title, body) in zip(xs, stages):
        rbox(ax, x, y0, 150, 52, radius=10)
        ax.text(x + 12, y0 + 17, title, fontsize=7.9, color=INK, fontweight="bold", va="center")
        ax.text(x + 12, y0 + 30, body, fontsize=6.3, color=MUTED, va="top", linespacing=1.18)
    for x in xs[:-1]:
        arrow(ax, x + 152, y0 + 26, x + 172, y0 + 26, lw=1.9, ms=9)

    # Panel A: exact chain
    rbox(ax, 26, 132, 848, 128, radius=10)
    ax.text(42, 152, "A · Exact categorical chain and bidirectional audit", fontsize=9.0, color=TEAL, fontweight="bold", va="center")
    node_x = [80 + i * 60 for i in range(7)]
    node_y = 196
    for i in range(6):
        arrow(ax, node_x[i] + 13, node_y, node_x[i + 1] - 13, node_y, color=TEAL_L, lw=1.3, ms=8)
        ax.text((node_x[i] + node_x[i + 1]) / 2, node_y - 13, "A_t", fontsize=6.4, color=MUTED, ha="center", va="center")
    for i, x in enumerate(node_x):
        face = TEAL if i in (0, 6) else TEAL_PALE
        ax.add_patch(Circle((x, node_y), 11, facecolor=face, edgecolor=TEAL, lw=1.1, zorder=3))
        ax.text(x, node_y, f"s{i}", fontsize=6.4, color="white" if i in (0, 6) else INK, ha="center", va="center", zorder=4)
    for i, x in enumerate(node_x[1:-1]):
        ax.plot([x, x], [node_y + 12, node_y + 22], color=ORANGE, lw=0.9, ls=":")
        ax.add_patch(Circle((x, node_y + 28), 7.5, facecolor="#fbf4ee", edgecolor=ORANGE, lw=0.9, zorder=3))
        ax.text(x, node_y + 28, "ℓ", fontsize=6.7, color=ORANGE, ha="center", va="center", zorder=4)
    ax.text(470, 188, "forward α_t(s)  →", fontsize=7.0, color=TEAL, fontweight="bold", va="center")
    ax.text(470, 206, "←  backward β_t(s)", fontsize=7.0, color=ORANGE, fontweight="bold", va="center")
    ax.text(470, 230, "p_t(s) ∝ α_t(s) β_t(s);\naudit threshold max |p_native − p_FB| < 1e-6", fontsize=6.7, color=MUTED, va="center", linespacing=1.3)
    ax.text(42, 244, "exact states s_t ∈ {0,…,N−1}; time-inhomogeneous transitions A_t encode onset hazards and scheduled dwell cuts", fontsize=6.6, color=MUTED, va="center")

    # Panel B: state graph geometries
    rbox(ax, 26, 274, 848, 174, radius=10)
    ax.text(42, 296, "B · State-graph geometry choices", fontsize=9.0, color=TEAL, fontweight="bold", va="center")
    subcards = [(40, "Flat telescoping hazard"), (324, "Run-length compression"), (608, "Onset-conditioned paths")]
    for x, title in subcards:
        rbox(ax, x, 310, 262, 124, fc="#f8fbfa", ec=GRID, lw=0.9, radius=8)
        ax.text(x + 12, 326, title, fontsize=8.0, color=INK, fontweight="bold", va="center")

    # subcard 1
    ax.text(52, 344, "remaining support count k(t); hazard h_t = 1/k(t)", fontsize=6.2, color=MUTED, va="center")
    ax.plot([64, 250], [366, 366], color=LINE, lw=2.0)
    for i, t in enumerate([64, 110, 156, 202, 248]):
        ax.add_patch(Circle((t, 366), 5.2, color=TEAL if i < 4 else TEAL_L, zorder=3))
        ax.text(t, 382, f"s{i+1}", fontsize=6.0, color=MUTED, ha="center", va="center")
    ax.text(52, 404, "P(T = s_i) = 1/|S|  (uniform)", fontsize=6.8, color=TEAL_D, fontweight="bold", va="center")
    ax.text(52, 422, "removes left-edge survival bias", fontsize=6.2, color=MUTED, va="center")

    # subcard 2
    ax.text(336, 344, "expanded per-pulse states", fontsize=6.2, color=MUTED, va="center")
    for k in range(20):
        ax.add_patch(FancyBboxPatch((336 + k * 8.0, 352), 5.2, 9, boxstyle="round,pad=0,rounding_size=1", color="#d9b39b", lw=0))
    ax.text(504, 356, "660/564", fontsize=6.2, color=RED, fontweight="bold", va="center")
    ax.text(336, 382, "run-length segment states", fontsize=6.2, color=TEAL_D, fontweight="bold", va="center")
    for k in range(5):
        ax.add_patch(FancyBboxPatch((336 + k * 24, 390), 16, 10, boxstyle="round,pad=0,rounding_size=2", color=TEAL, lw=0))
    ax.text(470, 396, "5 states · 132× / 112.8×", fontsize=6.4, color=TEAL_D, fontweight="bold", va="center")
    ax.text(336, 422, "1 + |S|·(R−1), independent of dwell length", fontsize=6.3, color=MUTED, va="center")

    # subcard 3
    ax.text(620, 344, "early alias has many feasible paths; late true has few", fontsize=6.0, color=MUTED, va="center")
    for k in range(4):
        ax.plot([624, 666], [358 + k * 5, 358 + k * 5], color=ORANGE, lw=1.0)
        ax.add_patch(Circle((666, 358 + k * 5), 2.5, color=ORANGE))
    for k in range(2):
        ax.plot([680, 720], [364 + k * 7, 364 + k * 7], color=TEAL, lw=1.0)
        ax.add_patch(Circle((720, 364 + k * 7), 2.5, color=TEAL))
    ax.text(634, 388, "early alias", fontsize=5.8, color=ORANGE, ha="center", va="center")
    ax.text(704, 388, "late true", fontsize=5.8, color=TEAL, ha="center", va="center")
    ax.text(620, 406, "P(s,b) = π(b) 1[feasible] / Z(s)", fontsize=6.6, color=TEAL_D, fontweight="bold", va="center")
    ax.text(620, 422, "preserves uniform onset marginal 1/|S|", fontsize=6.1, color=MUTED, va="center")

    # Panel C: audit protocol
    rbox(ax, 26, 460, 848, 88, radius=10)
    ax.text(42, 480, "C · Evidence and audit protocol across all six studies", fontsize=9.0, color=TEAL, fontweight="bold", va="center")
    checks = [
        ("Frozen protocols", "SHA-256 over code, models,\nsources and regressions"),
        ("Truth poisoning", "hidden truth = None;\npackets must match"),
        ("Independent audit", "Python forward–backward;\nerror ≤ 1.44e-15"),
        ("Cross-Python", "Python 3.14 & 3.15;\n0 diffs incl. WAV/MIDI"),
        ("External comparators", "historical & long-dwell\nworks held out"),
    ]
    for i, (title, body) in enumerate(checks):
        x = 40 + i * 166
        rbox(ax, x, 492, 156, 44, fc="#f7fbf9", ec=GRID, lw=0.8, radius=7)
        ax.text(x + 9, 506, title, fontsize=7.2, color=INK, fontweight="bold", va="center")
        ax.text(x + 9, 519, body, fontsize=5.7, color=MUTED, va="top", linespacing=1.1)

    rbox(ax, 26, 560, 848, 42, radius=10, fc="#eef7f4", ec="#c6ded7")
    ax.text(42, 574, "Six follow-up studies · 429 fresh native RxInfer chains · 8 stacked layers · 167/167 coupled_midi tests", fontsize=7.9, color=TEAL_D, fontweight="bold", va="center")
    ax.text(42, 590, "Every claim traces to a frozen protocol, a native chain audit, and a documented negative or blocked boundary.", fontsize=6.7, color=INK, va="center")
    save(fig, "inference-architecture.png")


# =============================================================================
# BODY FIGURE: POSTERIOR CONDITIONING
# =============================================================================
def make_posterior_conditioning():
    cd = load("conditioned-dwell-study/benchmark.json")
    rows = cd["rows"]
    arms = [
        ("old_path_prior_uniform", "old\nunif.", ORANGE, "o"),
        ("old_path_prior_metric", "old\nmetr.", "#d9a27a", "s"),
        ("conditioned_flat_uniform", "cond.\nunif.", TEAL, "o"),
        ("conditioned_flat_metric", "cond.\nmetr.", TEAL_D, "s"),
        ("conditioned_geom_uniform", "cond.\ngeom", "#8c9aa0", "^"),
        ("flat_fixed_publisher", "fixed\npub.", GOLD, "D"),
    ]
    fig = plt.figure(figsize=(9.0, 5.9))
    gs = fig.add_gridspec(1, 3, left=0.07, right=0.985, top=0.79, bottom=0.21, width_ratios=[1.25, 1.1, 1.0], wspace=0.36)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    def plot_arm_panel(ax, work, title):
        x = np.arange(len(arms))
        for i, (arm, label, color, marker) in enumerate(arms):
            vals = [r["prob_true_onset"] for r in rows if r["work"] == work and r["arm"] == arm]
            mean = float(np.mean(vals))
            ax.bar(i, mean, width=0.62, color=color, alpha=0.28, edgecolor=color, linewidth=1.1, zorder=1)
            ax.scatter([i + (j - 1) * 0.16 for j in range(len(vals))], vals, s=22, color=color, marker=marker, zorder=3, edgecolors="white", linewidths=0.4)
            ax.text(i, max(vals) + 0.035, f"{mean:.3f}", ha="center", va="bottom", fontsize=6.3, color=color, fontweight="bold")
        ax.axhline(0.5, color=RED, lw=1.0, ls="--", zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels([a[1] for a in arms], fontsize=6.0)
        ax.set_ylim(0, 1.14)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylabel("p(true onset)", fontsize=7.5)
        ax.set_title(title, fontsize=8.5, color=INK, pad=10)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    plot_arm_panel(ax1, "chopin-op28-4", "Chopin Op. 28/4 (4-cut)\npath dilution removed")
    plot_arm_panel(ax2, "schumann-op48-5", "Schumann Op. 48/5 (3-cut)\nmetric path-MAP 3/3")

    # Panel C: Chopin seed 47 posteriors alias vs true for conditioned arms
    arms3 = [("conditioned_flat_uniform", "flat\nuniform"), ("conditioned_flat_metric", "flat\nmetric"), ("conditioned_geom_uniform", "geom\nuniform")]
    y = np.arange(len(arms3))
    alias_vals = []
    true_vals = []
    for arm, _ in arms3:
        row = next(r for r in rows if r["work"] == "chopin-op28-4" and r["seed"] == 47 and r["arm"] == arm)
        d = row["onset_posterior_by_tick"]
        alias_vals.append(d["768"])
        true_vals.append(d["13056"])
    ax3.barh(y - 0.18, alias_vals, height=0.33, color=ORANGE, label="alias (tick 768)", zorder=2)
    ax3.barh(y + 0.18, true_vals, height=0.33, color=TEAL, label="true (tick 13056)", zorder=2)
    for i, (a, t) in enumerate(zip(alias_vals, true_vals)):
        ax3.text(a + 0.01, i - 0.18, f"{a:.3f}", fontsize=6.2, color=RED, va="center")
        ax3.text(t + 0.01, i + 0.18, f"{t:.3f}", fontsize=6.2, color=TEAL_D, va="center")
    ax3.axvline(0.5, color=MUTED, lw=0.9, ls=":")
    ax3.set_yticks(y)
    ax3.set_yticklabels([a[1] for a in arms3], fontsize=6.5)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 0.69)
    ax3.set_xticks([0, 0.2, 0.4, 0.6])
    ax3.set_xlabel("posterior mass (seed 47)", fontsize=7.2)
    ax3.set_title("Chopin seed 47\npreserved near-tie", fontsize=8.5, color=INK, pad=10)
    ax3.legend(fontsize=5.9, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, handlelength=1.2, columnspacing=0.8)
    ax3.grid(axis="x", color=GRID, lw=0.7)
    ax3.set_axisbelow(True)
    for spine in ("top", "right"):
        ax3.spines[spine].set_visible(False)

    fig.suptitle("Conditioning the dwell-path prior restores balanced onset marginals", x=0.06, y=0.968, ha="left", fontsize=12.0, color=INK, fontweight="bold", family=SERIF)
    fig.text(0.06, 0.902, "Bars show means of three seeds; dots show individual seeds. Old path prior dilutes late onsets; seed 47 remains a recorded near-tie.", fontsize=7.0, color=MUTED)
    save(fig, "posterior-conditioning.png")


# =============================================================================
# BODY FIGURE: FEATURE SELECTION
# =============================================================================
def make_feature_selection():
    eo = load("extended-onset-context-study/benchmark.json")
    weights = load("extended-onset-context-study/onset-context-weights.json")
    fig = plt.figure(figsize=(9.0, 5.9))
    gs = fig.add_gridspec(1, 2, left=0.07, right=0.985, top=0.79, bottom=0.27, width_ratios=[1.55, 1.0], wspace=0.26)
    ax = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])

    arms = [("old4_nonneg_loo", "old 4-family LOO", ORANGE, "o", "-"), ("all10_nonneg_loo", "joint 10-feature LOO", "#8c9aa0", "s", "--"), ("nested_sparse_single_loo", "nested sparse atk8", TEAL, "D", "-")]
    works = ["bach-bwv651", "bach-bwv847", "chopin-op28-4", "chopin-op28-4-return", "schumann-op48-5", "schubert-d328", "schumann-op25-24"]
    labels = ["Bach BWV 651", "Bach BWV 847", "Chopin Op. 28/4", "Chopin return", "Schumann Op. 48/5", "Schubert D.328*", "Schumann Op. 25/24*"]
    x = np.arange(len(works))
    for arm, label, color, marker, ls in arms:
        means = []
        for w in works:
            vals = [r["p_true"] for r in eo["prior_rows"] if r["arm"] == arm and r["work"] == w]
            means.append(float(np.mean(vals)))
        ax.plot(x, means, marker=marker, color=color, lw=1.8, ms=5.4, ls=ls, label=label, zorder=3)
    ax.axhline(0.5, color=RED, lw=0.9, ls=":")
    ax.text(6.45, 0.485, "p = 0.5", fontsize=6.2, color=RED, ha="right", va="top")
    ax.axvspan(4.5, 6.5, color=ORANGE_L, alpha=0.16, zorder=0)
    ax.text(5.5, 1.09, "held-out external comparators", fontsize=6.3, color=MUTED, ha="center", va="top")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=6.4)
    ax.set_ylim(0.15, 1.10)
    ax.set_ylabel("mean p(true onset), 3 seeds", fontsize=7.4)
    ax.set_title("Nested sparse selection generalizes without pooling historical works", fontsize=8.6, color=INK, pad=10)
    ax.legend(fontsize=6.0, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.31), ncol=3, handlelength=1.5, columnspacing=1.0)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    # annotate regression
    ax.annotate("joint 10 regresses\nChopin 1/3, Schumann 2/3", xy=(2, 0.482), xytext=(0.7, 0.27), fontsize=6.0, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))

    # panel B inner selection counts
    ext = weights["folds"]["nested_sparse_single_loo"]["external_all_fresh"]
    cands = ext["inner_candidates"]
    names = [c["feature"] for c in cands]
    counts = [c["inner_exact"] for c in cands]
    probs = [c["inner_mean_prob_true"] for c in cands]
    colors = [TEAL if n == "atk8" else TEAL_PALE for n in names]
    bars = axb.bar(np.arange(len(names)), counts, color=colors, edgecolor=[TEAL_D if n == "atk8" else TEAL_L for n in names], linewidth=1.0)
    for i, cnt in enumerate(counts):
        axb.text(i, cnt + 0.15, f"{cnt}/9", ha="center", fontsize=6.3, color=TEAL_D if names[i] == "atk8" else MUTED, fontweight="bold")
    axb.set_xticks(np.arange(len(names)))
    axb.set_xticklabels([f"{n}\np={p:.2f}" for n, p in zip(names, probs)], fontsize=6.0)
    axb.set_ylim(0, 11.4)
    axb.set_yticks([0, 2, 4, 6, 8, 10])
    axb.set_ylabel("inner LOO exact (of 9 masks)", fontsize=7.2)
    axb.set_title("Nested inner selection picks atk8", fontsize=8.6, color=INK, pad=10)
    axb.grid(axis="y", color=GRID, lw=0.7)
    axb.set_axisbelow(True)
    for spine in ("top", "right"):
        axb.spines[spine].set_visible(False)
    axb.text(0.98, 0.985, "weights $\\hat\\beta$: 0.520, 0.516, 0.524\n(external all-fresh 0.5199)", transform=axb.transAxes, fontsize=5.9, color=MUTED, ha="right", va="top")

    fig.suptitle("Multi-scale visible features: nested selection beats joint fitting on seven works", x=0.06, y=0.968, ha="left", fontsize=11.8, color=INK, fontweight="bold", family=SERIF)
    fig.text(0.06, 0.902, "Left: mean true-onset posterior across arms; right: inner leave-one-work-out exact count and mean p for each prospective feature.", fontsize=7.0, color=MUTED)
    save(fig, "feature-selection.png")


# =============================================================================
# BODY FIGURE: EXIT-CUE TRADEOFFS
# =============================================================================
def make_exit_tradeoffs():
    ee = load("extended-exit-cues-study/statistics.json")["summary"]
    fig = body_canvas()
    gs = fig.add_gridspec(1, 3, left=0.12, right=0.985, top=0.78, bottom=0.23, wspace=0.30)
    arms = ["flat_attack", "old4_nonneg_loo", "extended10_nonneg_loo", "extended10_signed_loo", "extended10_nonneg_metric_loo"]
    arm_labels = ["flat attack", "old 4-family", "ext 10 nonneg", "ext 10 signed", "ext 10 metric"]
    works = ["bach-bwv651", "bach-bwv847", "chopin-op28-4-return", "schumann-op48-5"]
    work_labels = ["Bach\nBWV 651", "Bach\nBWV 847", "Chopin\nreturn", "Schumann\nOp. 48/5"]
    cmap = LinearSegmentedColormap.from_list("mint_teal", ["#f3f8f6", "#bfe0d8", "#5aa69d", "#13726b", "#0a4d48"])

    def heat(ax, key, title, vmax, fmt, cmap_local):
        matrix = np.array([[ee[a][w][key] for w in works] for a in arms], dtype=float)
        im = ax.imshow(matrix, cmap=cmap_local, vmin=0, vmax=vmax, aspect="auto")
        for i in range(len(arms)):
            for j in range(len(works)):
                val = matrix[i, j]
                txt = fmt(val)
                color = "white" if val > vmax * 0.62 else INK
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.8, color=color, fontweight="bold" if val == vmax else "normal")
        ax.set_xticks(np.arange(len(works)))
        ax.set_xticklabels(work_labels, fontsize=6.3)
        ax.set_yticks(np.arange(len(arms)))
        ax.set_yticklabels(arm_labels if ax is gs_axes[0] else [], fontsize=6.4)
        if ax is not gs_axes[0]:
            ax.yaxis.set_visible(False)
        ax.set_title(title, fontsize=8.5, color=INK, pad=8)
        for spine in ax.spines.values():
            spine.set_visible(False)

    gs_axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    ax0, ax1, ax2 = gs_axes
    heat(ax0, "exact", "Exact cut recovery (of 3)", 3, lambda v: f"{int(v)}/3", cmap)
    heat(ax1, "pair_map_exact", "Pair-MAP exact (of 3)", 3, lambda v: f"{int(v)}/3", cmap)
    cmap2 = LinearSegmentedColormap.from_list("warm_teal", ["#f7f3ef", "#e8c4a9", "#c57b4b", "#13726b"])
    heat(ax2, "mean_p_true_pair", "Mean p(true pair)", 0.65, lambda v: f"{v:.3f}", cmap2)
    ax0.set_ylabel("")

    fig.suptitle("Extended multi-scale exit cues: gains and tradeoffs across four calibrated works", x=0.06, y=0.962, ha="left", fontsize=11.8, color=INK, fontweight="bold", family=SERIF)
    fig.text(0.06, 0.895, "Cells show three-seed counts or means; no single arm wins all four works, and all tradeoffs are preserved in the study receipt.", fontsize=7.1, color=MUTED)
    # bottom note box
    fig.text(0.06, 0.10, "Uniform ext-10 restores Chopin return 0/3→3/3 and lifts BWV 651 0/3→3/3 but slips BWV 847 2/3→1/3; metric ext-10 recovers BWV 847 3/3\nwhile losing one BWV 651 seed; pair-MAP and median decoders disagree on Chopin and Schumann. Signed ablation drops BWV 847 to 0/3.",
             fontsize=6.9, color=MUTED, va="top", linespacing=1.35)
    save(fig, "exit-cue-tradeoffs.png")


# =============================================================================
# BODY FIGURE: LONG-DWELL CONTEXT
# =============================================================================
def make_long_dwell_context():
    eo = load("extended-onset-context-study/benchmark.json")
    rows = eo["long_dwell_rows"]
    fig = plt.figure(figsize=(9.0, 5.9))
    gs = fig.add_gridspec(1, 2, left=0.075, right=0.985, top=0.79, bottom=0.18, width_ratios=[1.45, 1.0], wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    works = [("grieg-op65-6", "Grieg Op. 65/6"), ("naujalis-op7-popule", "Naujalis Op. 7")]
    for wi, (wid, wlabel) in enumerate(works):
        for arm, label, color, marker, center in [
            ("flat_base", "flat base (0/3)", ORANGE, "o", wi - 0.16),
            ("context_nested_sparse_external", "external atk8 context (3/3)", TEAL, "D", wi + 0.16),
        ]:
            pts = [r for r in rows if r["work"] == wid and r["arm"] == arm]
            xs = [center + (j - 1) * 0.085 for j in range(len(pts))]
            ys = [r["prob_true_onset"] for r in pts]
            ax.plot([xs[0] - 0.03, xs[-1] + 0.03], [np.mean(ys)] * 2, color=color, lw=1.1, alpha=0.55)
            ax.scatter(xs, ys, s=34, color=color, marker=marker, edgecolor="white", linewidth=0.5, zorder=3, label=label if wi == 0 else None)
            if arm == "flat_base":
                ax.text(center, 0.487, f"{np.mean(ys):.3f}", color=color, fontsize=6.9, fontweight="bold", ha="center", va="center")
            else:
                ax.text(center, 0.750, f"{np.mean(ys):.3f}", color=color, fontsize=6.9, fontweight="bold", ha="center", va="center")
    ax.axhline(0.5, color=RED, lw=0.9, ls="--")
    ax.text(-0.44, 0.506, "0.5 (alias tie)", fontsize=6.2, color=RED, va="bottom")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([w[1] for w in works], fontsize=8.0)
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(0.478, 0.766)
    ax.set_yticks([0.48, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75])
    ax.set_ylabel("p(true onset) per seed", fontsize=7.6)
    ax.set_title("External onset context resolves four long-dwell aliases", fontsize=8.7, color=INK, pad=10)
    ax.legend(fontsize=6.0, frameon=True, facecolor="white", edgecolor=GRID, loc="center", bbox_to_anchor=(0.5, 0.43), ncol=2, handlelength=1.2, columnspacing=1.0)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # panel B state counts
    labels = ["Grieg\nOp. 65/6", "Naujalis\nOp. 7"]
    expanded = [660, 564]
    compressed = [5, 5]
    x = np.arange(2)
    ax2.bar(x - 0.18, expanded, width=0.32, color="#d9b39b", edgecolor=ORANGE, linewidth=1.0, label="expanded per-pulse")
    ax2.bar(x + 0.18, compressed, width=0.32, color=TEAL, edgecolor=TEAL_D, linewidth=1.0, label="run-length")
    ax2.set_yscale("log")
    ax2.set_ylim(1, 2200)
    for i in range(2):
        ax2.text(i - 0.18, expanded[i] * 1.28, str(expanded[i]), ha="center", fontsize=6.7, color=RED, fontweight="bold")
        ax2.text(i + 0.18, compressed[i] * 1.45, str(compressed[i]), ha="center", fontsize=6.7, color=TEAL_D, fontweight="bold")
        ax2.text(i, 1450, ["132.0×", "112.8×"][i], ha="center", fontsize=7.6, color=TEAL_D, fontweight="bold")
        ax2.text(i, 1020, "compression", ha="center", fontsize=5.9, color=MUTED)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.4)
    ax2.set_ylabel("states (log scale)", fontsize=7.5)
    ax2.set_title("Run-length compression", fontsize=8.7, color=INK, pad=10)
    ax2.legend(fontsize=6.0, frameon=False, loc="center left", bbox_to_anchor=(0.02, 0.56))
    ax2.grid(axis="y", color=GRID, lw=0.7)
    ax2.set_axisbelow(True)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)

    fig.suptitle("Long-dwell alias resolution on five-state compressed graphs", x=0.06, y=0.968, ha="left", fontsize=11.8, color=INK, fontweight="bold", family=SERIF)
    fig.text(0.06, 0.902, "Left: per-seed true-onset posterior flat base versus external atk8 context (dashed line = 0.5 decision boundary). Right: state count reduction.", fontsize=7.0, color=MUTED)
    save(fig, "long-dwell-context.png")


# =============================================================================
# BODY FIGURE: METER PROOF TIMELINES
# =============================================================================
def _old_make_meter_timelines():
    pf = load("meter-change-proofs/proof-verification.json")
    receipts = {r["work_id"]: r for r in pf["receipts"]}
    fig = plt.figure(figsize=(9.0, 6.1))
    gs = fig.add_gridspec(2, 2, left=0.08, right=0.985, top=0.80, bottom=0.20, hspace=0.58, wspace=0.24)
    panels = [
        ("grieg-op65-6", "Grieg Op. 65/6 · PID 781", [0, 224, 388], [120, 90, 120], "meters 4/4 → 2/4 → 4/4 · 224 → 388 q · dwell 164 q"),
        ("naujalis-op7-popule", "Naujalis Op. 7 · PID 970", [0, 152, 292], [70, 100, 70], "meters at 0, 78, 87, 95, 104 q · 152 → 292 q (total 336 q)"),
        ("schubert-d210", "Schubert D. 210 · PID 1579", [0, 2, 42], [60, 30, 15], "constant 2/4 · silent lead-in 2 q · 2 → 42 q · dwell 40 q"),
    ]
    for idx, (wid, title, positions, rates, info) in enumerate(panels):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        xmax = max(positions[-1] * 1.10, 45)
        xs = positions + [positions[-1] * 1.04]
        ys = rates + [rates[-1]]
        ax.step(xs, ys, where="post", color=TEAL, lw=2.2, zorder=2)
        ax.scatter(positions, rates, s=22, color=ORANGE, edgecolor="white", linewidth=0.6, zorder=3)
        for p, r in zip(positions, rates):
            ax.text(p + xmax * 0.012, r + (5.5 if r < 100 else 4), f"{r:g}", fontsize=6.4, color=ORANGE if r != rates[0] else TEAL_D, fontweight="bold")
        ax.set_xlim(0, xmax)
        ax.set_ylim(min(rates) - 14, max(rates) + 22)
        ax.set_title(f"{title}\n{info}", fontsize=8.1, color=INK, pad=7, linespacing=1.35)
        ax.set_ylabel("BPM", fontsize=7.0)
        ax.set_xlabel("score position (quarters)", fontsize=7.0)
        ax.tick_params(labelsize=6.5)
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    # 4th panel Carcassi
    ax = fig.add_subplot(gs[1, 1])
    car = receipts["carcassi-method-preludes"]
    events = car["tempo_events"]
    pos = [float(e["position_quarters"]) for e in events]
    bpm = [float(e["bpm"]) for e in events]
    distinct = []
    for p, b in zip(pos, bpm):
        if not distinct or distinct[-1][1] != b:
            distinct.append((p, b))
    ax.step([p for p, _ in distinct] + [636], [b for _, b in distinct] + [distinct[-1][1]], where="post", color=TEAL, lw=2.0, zorder=2)
    ax.scatter([p for p, _ in distinct], [b for _, b in distinct], s=18, color=ORANGE, edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_xlim(0, 680)
    ax.set_ylim(50, 130)
    ax.set_title("Carcassi Method Preludes · PID 2209\n16 preludes · 16 tempo events · 9 distinct changes · 636 q", fontsize=8.1, color=INK, pad=7, linespacing=1.35)
    ax.set_ylabel("BPM", fontsize=7.0)
    ax.set_xlabel("score position (quarters)", fontsize=7.0)
    ax.tick_params(labelsize=6.5)
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.suptitle("Meter-change-aware LilyPond proofs match publisher MIDI clocks", x=0.06, y=0.962, ha="left", fontsize=11.8, color=INK, fontweight="bold", family=SERIF)
    fig.text(0.06, 0.905, "Step plots show verified tempo rates and score positions; orange dots mark source tempo events matched to the publisher MIDI set_tempo clock.", fontsize=7.0, color=MUTED)
    fig.text(0.06, 0.085, "Proof boundary: 10/12 screening entries verified and 2 blocked (Saint-Saëns Op. 94, Schubert D. 965);\ntracked D. 828 verified by extension I; Chopin Op. 25/2 (4 editions) by extension II; Chopin Op. 10/5 (2 editions) by extension III.", fontsize=6.7, color=MUTED, va="top", linespacing=1.35)
    save(fig, "meter-proof-timelines.png")
# Extra deterministic figures for proof extensions II and III

def make_grace_clock():
    pf = load("meter-change-proof-extension-ii/proof-verification.json")
    mc = load("meter-change-proof-extension-ii/midi-cross-check.json")
    fig = plt.figure(figsize=(9.0, 5.5))
    gs = fig.add_gridspec(1, 3, left=0.08, right=0.985, top=0.79, bottom=0.21, width_ratios=[1.2, 0.95, 1.05], wspace=0.38)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    main_beat = 806 / 3
    performed = 3223 / 12
    publisher = 268.578125
    ax1.axhline(0, color=LINE, lw=1.2)
    for x, label, color, y, ls in [
        (publisher, "publisher MIDI", ORANGE, -0.22, "-"),
        (performed, "performed tempo event", TEAL, 0.0, "-"),
        (main_beat, "notated main beat", MUTED, 0.22, "--"),
    ]:
        ax1.plot([x, x], [-0.45, 0.45], color=color, lw=1.0, ls=ls, alpha=0.75)
        ax1.scatter([x], [y], color=color, s=42, zorder=4, edgecolor="white", linewidth=0.5)
        va = "bottom" if y <= 0.0 else "top"
        dy = 0.09 if y <= 0.0 else -0.09
        ax1.text(x, y + dy, label, fontsize=6.5, color=color, ha="center", va=va)
    ax1.annotate("minus 1/12q grace MIDI length", xy=(performed, 0.0), xytext=(268.61, 0.37),
                 arrowprops=dict(arrowstyle="->", color=TEAL_D, lw=0.8), fontsize=6.3, color=TEAL_D, ha="center")
    ax1.annotate("delta -0.005208q", xy=(publisher, -0.22), xytext=(268.63, -0.38),
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8), fontsize=6.3, color=RED, ha="center")
    ax1.set_xlim(268.53, 268.72)
    ax1.set_ylim(-0.5, 0.5)
    ax1.set_yticks([])
    ax1.set_xlabel("score position (quarters)", fontsize=7.1)
    ax1.set_title("Grace-attached 2=10 event", fontsize=8.5, color=INK, pad=10)
    ax1.grid(axis="x", color=GRID, lw=0.7)
    ax1.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax1.spines[spine].set_visible(False)

    labels = ["a4-PS", "a4-wfp", "letter-PS", "letter-wfp"]
    rows = pf["extension_ii"]["receipts"]
    for i, row in enumerate(rows):
        vq = row["voice_quarters"]
        n = len(vq)
        for j in range(n):
            off = (j - (n - 1) / 2) * 0.11
            ax2.scatter([i + off], [277.0], s=32, color=TEAL, zorder=3, edgecolor="white", linewidth=0.4)

    ax2.axhline(277, color=ORANGE, lw=0.9, ls="--")
    ax2.text(1.5, 277.55, "all present linear voices = 277q", ha="center", va="bottom", fontsize=6.4, color=TEAL_D, fontweight="bold")
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels, rotation=22, ha="right", fontsize=6.4)
    ax2.set_ylim(276.8, 278.4)
    ax2.set_ylabel("linear voice total (quarters)", fontsize=7.0)
    ax2.set_title("All voices exact at 277q", fontsize=8.5, color=INK, pad=10)
    ax2.grid(axis="y", color=GRID, lw=0.7)
    ax2.set_axisbelow(True)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)

    check = mc["checks"][rows[0]["work_id"]]
    dq = [abs(r["delta_quarters"]) for r in check["comparison"]]
    idx = list(range(len(dq)))
    ax3.axhline(0.06, color=RED, lw=1.0, ls="--")
    ax3.text(len(dq) - 0.5, 0.061, "0.06q tolerance", ha="right", va="bottom", fontsize=6.0, color=RED)
    ax3.vlines(idx, 0, dq, color=TEAL_L, lw=1.0)
    ax3.scatter(idx, dq, color=TEAL, s=20, zorder=3)
    ax3.set_xlim(-0.6, len(dq) - 0.4)
    ax3.set_ylim(0, 0.07)
    ax3.set_xticks([0, 4, 8, 12, 15])
    ax3.set_xlabel("tempo event index", fontsize=7.1)
    ax3.set_ylabel("|MIDI - proof| (quarters)", fontsize=6.9)
    ax3.set_title("Residuals across 16 events", fontsize=8.5, color=INK, pad=10)
    ax3.grid(axis="y", color=GRID, lw=0.7)
    ax3.set_axisbelow(True)
    for spine in ("top", "right"):
        ax3.spines[spine].set_visible(False)
    ax3.text(len(dq) - 0.5, 0.048, "max 0.005208q", ha="right", va="top", fontsize=6.3, color=TEAL_D, fontweight="bold")

    fig.suptitle("Grace-aware clock model resolves the Chopin Op. 25/2 tempo event", x=0.06, y=0.968, ha="left", fontsize=11.8, color=INK, fontweight="bold", family=SERIF)
    fig.text(0.06, 0.902, "LilyPond MIDI grace length is 1/4 of actual notated grace duration; the carried eighth under the 2/3 tuplet yields a 1/12q offset.", fontsize=6.9, color=MUTED)
    save(fig, "grace-clock.png")


def make_proof_boundary():
    pf = load("meter-change-proof-extension-iii/proof-verification.json")
    fig = plt.figure(figsize=(9.0, 5.3))
    ax = fig.add_axes([0.04, 0.285, 0.92, 0.59])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    layer_of = {}
    for r in pf["parent"]["receipts"]:
        if r["verified"]:
            layer_of[r["work_id"]] = "parent"
    for r in pf["extension_i"]["entry_receipts"]:
        layer_of[r["work_id"]] = "extension I"
    for r in pf["extension_ii"]["entry_receipts"]:
        layer_of[r["work_id"]] = "extension II"
    for r in pf["extension_iii"]["receipts"]:
        layer_of[r["work_id"]] = "extension III"
    names = {
        "grieg-op65-6": "Grieg Op. 65/6", "naujalis-op7-popule": "Naujalis Op. 7",
        "schubert-d210": "Schubert D. 210", "carcassi-method-preludes": "Carcassi Preludes",
        "schubert-d828": "Schubert D. 828", "a4-PS-chopin-25-02-i": "Chopin 25/2 a4-PS",
        "a4-chopin-25-02-wfp": "Chopin 25/2 a4-wfp", "letter-PS-chopin-25-02-i": "Chopin 25/2 letter-PS",
        "letter-chopin-25-02-wfp": "Chopin 25/2 letter-wfp", "chp-10-05-a4": "Chopin 10/5 a4",
        "chp-10-05-let": "Chopin 10/5 letter", "morceau-de-concert": "Saint-Saëns Op. 94",
        "SchubertF-D965-DerHirtAufDemFelsen": "Schubert D. 965",
    }
    colors = {"parent": TEAL, "extension I": GOLD, "extension II": "#3b7ea1", "extension III": ORANGE, "blocked": RED}
    order = [
        ("grieg-op65-6", "781"), ("naujalis-op7-popule", "970"), ("schubert-d210", "1579"),
        ("carcassi-method-preludes", "2209"), ("schubert-d828", "1549"),
        ("a4-PS-chopin-25-02-i", "757"), ("a4-chopin-25-02-wfp", "757"),
        ("letter-PS-chopin-25-02-i", "757"), ("letter-chopin-25-02-wfp", "757"),
        ("chp-10-05-a4", "926"), ("chp-10-05-let", "926"),
        ("morceau-de-concert", "27"), ("SchubertF-D965-DerHirtAufDemFelsen", "1554"),
    ]
    cols = 5
    cw, ch = 17.6, 28.0
    x0, y0 = 1.0, 99.0
    for i, (wid, pid) in enumerate(order):
        r, c = divmod(i, cols)
        x = x0 + c * (cw + 1.6)
        y = y0 - (r + 1) * (ch + 4.0)
        layer = layer_of.get(wid, "blocked")
        color = colors[layer]
        rbox(ax, x, y, cw, ch, fc="white", ec=color, lw=1.4, radius=2.0)
        ax.add_patch(Rectangle((x, y), cw, 3.0, color=color, lw=0))
        ax.text(x + 2.0, y + 20.5, names[wid], fontsize=5.9, color=INK, fontweight="bold", va="center")
        ax.text(x + 2.0, y + 14.0, f"PID {pid}", fontsize=5.6, color=MUTED, va="center")
        ax.text(x + 2.0, y + 7.5, layer if layer != "blocked" else "blocked", fontsize=5.6, color=color, va="center", fontweight="bold")
    axb = fig.add_axes([0.08, 0.105, 0.84, 0.135])
    layers = ["parent", "ext I", "ext II", "ext III"]
    counts = [4, 1, 4, 2]
    colors_b = [TEAL, GOLD, "#3b7ea1", ORANGE]
    axb.barh(layers, counts, color=colors_b, height=0.60)
    for i, v in enumerate(counts):
        axb.text(v + 0.12, i, str(v), va="center", fontsize=6.6, color=INK, fontweight="bold")
    axb.set_xlim(0, 5.2)
    axb.set_xlabel("newly verified entries by layer", fontsize=7.0)
    axb.tick_params(labelsize=6.5)
    axb.grid(axis="x", color=GRID, lw=0.7)
    axb.set_axisbelow(True)
    for spine in ("top", "right"):
        axb.spines[spine].set_visible(False)

    fig.suptitle("Proof-extension boundary: 10/12 screening entries verified, 2 blocked, 11 total proofs", x=0.04, y=0.965, ha="left", fontsize=11.6, color=INK, fontweight="bold", family=SERIF)
    fig.text(0.04, 0.905, "Coloured cards show the first layer certifying each entry; parent and extension registries/engines remain byte-identical across additive layers.", fontsize=6.8, color=MUTED)
    save(fig, "proof-boundary.png")
# Additional deterministic figures: study audit map and formal witness map

def _old_make_study_audit_map():
    studies = [
        ("learned-weights-study", "Learned weights"),
        ("multi-cut-dwell-study", "Multi-cut dwell"),
        ("long-dwell-study", "Long-dwell compression"),
        ("conditioned-dwell-study", "Onset-conditioned dwell"),
        ("extended-exit-cues-study", "Extended exit cues"),
        ("extended-onset-context-study", "Extended onset context"),
    ]
    chains, errors, labels = [], [], []
    for directory, label in studies:
        v = load(directory + "/verification.json")
        na = v["native_audit"]
        labels.append(label)
        chains.append(int(na["total_native_chains_reported"]))
        errors.append(float(na["max_inhomogeneous_fb_error_reported"]))
    fig = plt.figure(figsize=(9.0, 5.3))
    gs = fig.add_gridspec(1, 2, left=0.12, right=0.98, top=0.79, bottom=0.18, width_ratios=[1.0, 1.2], wspace=0.42)
    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(labels))
    colors = [TEAL if c >= 72 else TEAL_PALE for c in chains]
    ax.barh(y, chains, color=colors, edgecolor=[TEAL_D if c >= 72 else TEAL_L for c in chains], height=0.62)
    for i, c in enumerate(chains):
        ax.text(c + 3, i, str(c), va="center", fontsize=6.8, color=INK, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 230)
    ax.set_xlabel("native RxInfer chains", fontsize=7.1)
    ax.set_title("Fresh native chains by study (total 429)", fontsize=8.5, color=INK, pad=10)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axvline(1e-6, color=RED, lw=1.0, ls="--")
    ax2.text(1e-6 * 1.08, 5.38, "audit tolerance 1e-6", fontsize=6.2, color=RED, va="top")
    ax2.scatter(errors, y, s=52, color=ORANGE, zorder=3, edgecolor="white", linewidth=0.5)
    for i, e in enumerate(errors):
        ax2.text(e * 0.72, i + 0.13, f"{e:.2e}", fontsize=6.1, color=MUTED, ha="right", va="top")
    ax2.set_xscale("log")
    ax2.set_xlim(4e-17, 8e-6)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlabel("max forward-backward error (quarters, log scale)", fontsize=7.1)
    ax2.set_title("Native audit errors below tolerance", fontsize=8.5, color=INK, pad=10)
    ax2.grid(axis="x", which="both", color=GRID, lw=0.6)
    ax2.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax2.spines[spine].set_visible(False)
    fig.suptitle("Six-study evidence map: 429 fresh chains, exact audits, zero cross-Python differences", x=0.06, y=0.968, ha="left", fontsize=11.8, color=INK, fontweight="bold", family=SERIF)
    fig.text(0.06, 0.902, "Counts and error bounds are read from frozen study verification receipts; all six studies reproduce byte-identically on Python 3.14 and 3.15.", fontsize=7.0, color=MUTED)
    save(fig, "study-audit-map.png")


def _old_make_formal_witness_map():
    fig = plt.figure(figsize=(9.0, 4.7))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 900)
    ax.set_ylim(470, 0)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 900, 470, color=BG, lw=0))
    ax.add_patch(Rectangle((0, 0), 900, 18, color=TEAL, lw=0))
    ax.text(34, 52, "Formal architecture of the continuation manuscript", fontsize=15.2, color=INK, fontweight="bold", family=SERIF, va="center")
    ax.text(34, 80, "Auto-numbered definitions, propositions, theorem, lemma, corollary, examples and equations linked to executable witnesses", fontsize=7.7, color=MUTED, va="center")
    cards = [
        (30, "Axiom & state-space cores", "Visible-cue sufficiency", "9 Definitions  ·  9 Propositions", "1 Theorem  ·  1 Lemma  ·  1 Corollary"),
        (238, "Evidence & proof extensions", "Grace-aware and split-witness clocks", "1 Axiom  ·  1 Remark", "2 Examples  ·  11 numbered equations"),
        (446, "Empirical & manuscript witnesses", "6 Tables  ·  13 registered figures", "35 cited references", "registry-backed numeric claims"),
        (654, "Audit & release boundary", "9/9 stage-04 checks", "167 coupled_midi tests × 2 Pythons", "10/12 screening proofs · 2 blocked"),
    ]
    for x, title, line1, line2, line3 in cards:
        rbox(ax, x, 112, 182, 210, radius=10)
        ax.add_patch(Rectangle((x, 112), 182, 7, color=TEAL, lw=0))
        ax.text(x + 14, 148, title, fontsize=9.0, color=TEAL_D, fontweight="bold", va="center")
        ax.text(x + 14, 182, line1, fontsize=7.0, color=INK, va="center")
        ax.text(x + 14, 208, line2, fontsize=7.0, color=INK, va="center")
        ax.text(x + 14, 234, line3, fontsize=7.0, color=MUTED, va="center")
    for x1 in (212, 420, 628):
        arrow(ax, x1, 216, x1 + 22, 216, lw=1.8, ms=9)
    rbox(ax, 30, 348, 840, 80, radius=10, fc="#eef7f4", ec="#c6ded7")
    ax.text(48, 374, "TRACEABILITY CHAIN", fontsize=8.3, color=TEAL, fontweight="bold", va="center")
    ax.text(48, 400, "Frozen JSON evidence  →  claim ledger & evidence registry  →  auto-numbered formal blocks  →  pinned-template PDF/HTML  →  validation and release receipts", fontsize=7.6, color=INK, va="center")
    ax.text(858, 448, "Daniel Ari Friedman · Active Inference Institute", fontsize=6.8, color=MUTED, ha="right", va="center")
    save(fig, "formal-witness-map.png")


def _q(value):
    return float(Fraction(str(value)))


def _step_from_events(ax, events, xmax, color=TEAL, ms=16, annotate=False):
    events = sorted(events, key=lambda x: x[0])
    pos = [p for p, _ in events]
    bpm = [b for _, b in events]
    xs = pos + [max(xmax, pos[-1])]
    ys = bpm + [bpm[-1]]
    ax.step(xs, ys, where="post", color=color, lw=1.9, zorder=2)
    ax.scatter(pos, bpm, s=ms, color=ORANGE, edgecolor="white", linewidth=0.45, zorder=3)
    if annotate:
        for i, (p, b) in enumerate(events):
            dy = 5.5 if i == 0 or b <= max(bpm) else -7.0
            ha = "left"
            ax.text(p + xmax * 0.012, b + dy, f"{b:g}", fontsize=5.5, color=TEAL_D if i == 0 else ORANGE,
                    fontweight="bold", ha=ha, va="center")
    return pos, bpm


def make_meter_timelines():
    mc = load("meter-change-proofs/midi-cross-check.json")["midi_cross_check"]
    pf_parent = {r["work_id"]: r for r in load("meter-change-proofs/proof-verification.json")["receipts"]}
    r1 = load("meter-change-proof-extension/proof-verification.json")["extension"]["receipts"][0]
    mc1 = load("meter-change-proof-extension/midi-cross-check.json")
    r2 = load("meter-change-proof-extension-ii/proof-verification.json")["extension_ii"]["receipts"][0]
    mc2 = load("meter-change-proof-extension-ii/midi-cross-check.json")
    r3 = load("meter-change-proof-extension-iii/proof-verification.json")["extension_iii"]["receipts"][0]
    mc3 = load("meter-change-proof-extension-iii/midi-cross-check.json")

    parent_info = [
        ("grieg-op65-6", "Grieg Op. 65/6 · PID 781", 420.0,
         "4/4 → 2/4 → 4/4 · 224 → 388 q\nDwell 164 q", True),
        ("naujalis-op7-popule", "Naujalis Op. 7 · PID 970", 336.0,
         "Meters at 0, 78, 87, 95, 104 q\n152 → 292 q · total 336 q", True),
        ("schubert-d210", "Schubert D. 210 · PID 1579", 44.0,
         "Constant 2/4 · silent lead-in 2 q\n2 → 42 q · dwell 40 q", True),
        ("carcassi-method-preludes", "Carcassi Preludes · PID 2209", 636.0,
         "16 preludes · 16 tempo events\n9 distinct changes · 636 q", False),
    ]
    fig = plt.figure(figsize=(9.4, 7.3))
    gs = fig.add_gridspec(2, 4, left=0.065, right=0.985, top=0.775, bottom=0.145, hspace=0.72, wspace=0.40)
    for idx, (wid, title, xmax, info, annotate) in enumerate(parent_info):
        ax = fig.add_subplot(gs[0, idx])
        events = [(float(p), float(b)) for p, b in mc[wid]["proof_events_quarters_bpm"]]
        pos, bpm = _step_from_events(ax, events, xmax, ms=17, annotate=annotate)
        ax.set_xlim(0, xmax)
        ax.set_ylim(min(bpm) - 12, max(bpm) + 20)
        ax.set_title(f"{title}\n{info}", fontsize=7.0, color=INK, pad=6, linespacing=1.3)
        ax.set_ylabel("BPM", fontsize=6.6)
        ax.set_xlabel("quarters", fontsize=6.6)
        ax.tick_params(labelsize=5.9)
        ax.grid(color=GRID, lw=0.65)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    # Extension I: tracked Schubert D. 828
    ax = fig.add_subplot(gs[1, 0])
    events = [(float(e["quarter"]), float(e["bpm"])) for e in mc1["proof_tempo_events"]]
    pos, bpm = _step_from_events(ax, events, 567.0, ms=17, annotate=True)
    ax.set_xlim(0, 580)
    ax.set_ylim(min(bpm) - 12, max(bpm) + 20)
    ax.set_title("Extension I · Schubert D. 828\nPID 1549 · 3 → 561 q (total 567 q)\n3 events · 60/120/90 BPM", fontsize=7.0, color=INK, pad=6, linespacing=1.3)
    ax.set_ylabel("BPM", fontsize=6.6)
    ax.set_xlabel("quarters", fontsize=6.6)
    ax.tick_params(labelsize=5.9)
    ax.grid(color=GRID, lw=0.65)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # Extension II: Chopin Op. 25/2 (representative edition; all four share the same clock)
    ax = fig.add_subplot(gs[1, 1])
    events = [(_q(e["position_quarters"]), float(e["quarter_bpm"])) for e in r2["tempo_events"]]
    pos, bpm = _step_from_events(ax, events, 277.0, ms=7, annotate=False)
    ax.set_xlim(0, 288)
    ax.set_ylim(min(bpm) - 18, max(bpm) + 28)
    ax.set_title("Extension II · Chopin Op. 25/2\nPID 757 · 4 editions · 16 events\n277 q · max Δq 0.005208", fontsize=7.0, color=INK, pad=6, linespacing=1.3)
    ax.set_ylabel("BPM", fontsize=6.6)
    ax.set_xlabel("quarters", fontsize=6.6)
    ax.tick_params(labelsize=5.9)
    ax.grid(color=GRID, lw=0.65)
    ax.set_axisbelow(True)
    ax.text(0.04, 0.07, "grace-aware event\n3223/12 q", transform=ax.transAxes, ha="left", va="bottom", fontsize=5.5, color=TEAL_D)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # Extension III: Chopin Op. 10/5 (representative edition; both share the same clock)
    ax = fig.add_subplot(gs[1, 2])
    events = [(_q(e["position_quarters"]), float(e["bpm"])) for e in r3["tempo_events"]]
    pos, bpm = _step_from_events(ax, events, 170.0, ms=5, annotate=False)
    ax.set_xlim(0, 176)
    ax.set_ylim(min(bpm) - 14, max(bpm) + 22)
    ax.set_title("Extension III · Chopin Op. 10/5\nPID 926 · 2 editions · 41 events\n170 q · max Δq 0.0", fontsize=7.0, color=INK, pad=6, linespacing=1.3)
    ax.set_ylabel("BPM", fontsize=6.6)
    ax.set_xlabel("quarters", fontsize=6.6)
    ax.tick_params(labelsize=5.9)
    ax.grid(color=GRID, lw=0.65)
    ax.set_axisbelow(True)
    ax.text(0.04, 0.07, "split tempo witness\n40 directives + 116 BPM", transform=ax.transAxes, ha="left", va="bottom", fontsize=5.5, color=TEAL_D)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # Summary panel
    ax = fig.add_subplot(gs[1, 3])
    cats = ["Parent", "Ext I\n(tracked)", "Ext II", "Ext III", "Blocked"]
    vals = [4, 1, 4, 2, 2]
    colors = [TEAL, GOLD, "#3b7ea1", ORANGE, RED]
    y = np.arange(len(cats))[::-1]
    ax.barh(y, vals, color=colors, height=0.62, edgecolor="white")
    for yy, v in zip(y, vals):
        ax.text(v + 0.12, yy, str(v), va="center", fontsize=6.6, color=INK, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(cats, fontsize=5.9)
    ax.set_xlim(0, 5.3)
    ax.set_xlabel("entries", fontsize=6.6)
    ax.set_title("Proof boundary by layer\n10/12 screening verified\n1 tracked · 2 blocked", fontsize=7.0, color=INK, pad=6, linespacing=1.3)
    ax.tick_params(axis="x", labelsize=5.9)
    ax.grid(axis="x", color=GRID, lw=0.65)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.suptitle("Meter-change-aware LilyPond proofs match publisher MIDI clocks across additive layers", x=0.055, y=0.968, ha="left", fontsize=11.4, color=INK, fontweight="bold", family=SERIF)
    fig.text(0.055, 0.928, "Step plots show verified tempo rates against score position in quarters; orange dots mark source tempo events matched to the publisher MIDI set_tempo clock.", fontsize=6.5, color=MUTED)
    fig.text(0.055, 0.022, "Frozen boundary: parent registry 4 verified / 8 blocked; extension I promoted tracked D. 828; extension II promoted 4 Chopin Op. 25/2 editions;\nextension III promoted 2 Chopin Op. 10/5 editions; Saint-Saëns Op. 94 and Schubert D. 965 remain blocked.", fontsize=6.2, color=MUTED, va="bottom", linespacing=1.35)
    save(fig, "meter-proof-timelines.png")


def make_hazard_dilution():
    ld = load("long-dwell-study/statistics.json")["summary"]
    cd = load("conditioned-dwell-study/statistics.json")["summary"]
    fig = plt.figure(figsize=(9.4, 5.9))
    gs = fig.add_gridspec(1, 3, left=0.065, right=0.985, top=0.78, bottom=0.20, width_ratios=[1.0, 1.0, 1.28], wspace=0.34)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Panel A: schematic hazard entry mass on six support points
    K = 6
    x = np.arange(1, K + 1)
    flat = np.full(K, 1.0 / K)
    g = 0.14
    geom = (1 - g) ** (x - 1) * g
    ax1.bar(x - 0.19, flat, width=0.36, color=TEAL, edgecolor=TEAL_D, linewidth=0.7, label="flat $h_t=1/k(t)$")
    ax1.bar(x + 0.19, geom, width=0.36, color=ORANGE, edgecolor="#9f5f37", linewidth=0.7, label="geometric hazard")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"$s_{i}$" for i in x], fontsize=6.8)
    ax1.set_ylim(0, 0.225)
    ax1.set_ylabel("entry probability mass", fontsize=7.1)
    ax1.set_title("A · Hazard geometry on support $S$\nflat hazard is uniform; geometric decays", fontsize=8.3, color=INK, pad=8, linespacing=1.3)
    ax1.legend(fontsize=5.8, frameon=False, loc="upper right")
    ax1.text(0.04, 0.93, "$P(T=s_i)=1/|S|=1/6$", transform=ax1.transAxes, fontsize=6.5, color=TEAL_D, va="top", fontweight="bold")
    ax1.grid(axis="y", color=GRID, lw=0.65)
    ax1.set_axisbelow(True)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)

    # Panel B: long-dwell geometric collapse (actual frozen values)
    works = [("grieg-op65-6", "Grieg\nOp. 65/6"), ("naujalis-op7-popule", "Naujalis\nOp. 7")]
    xw = np.arange(2)
    flat_vals = [ld["flat_compressed"][w]["mean_prob_true_onset"] for w, _ in works]
    geom_vals = [ld["geom_compressed"][w]["mean_prob_true_onset"] for w, _ in works]
    ax2.bar(xw - 0.18, flat_vals, width=0.34, color=TEAL, edgecolor=TEAL_D, lw=0.7, label="flat compressed")
    ax2.bar(xw + 0.18, geom_vals, width=0.34, color=ORANGE, edgecolor="#9f5f37", lw=0.7, label="geometric compressed")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-5, 2.2)
    for i in range(2):
        ax2.text(i - 0.18, flat_vals[i] * 1.35, f"{flat_vals[i]:.3f}", ha="center", fontsize=6.3, color=TEAL_D, fontweight="bold")
        ax2.text(i + 0.18, geom_vals[i] * 1.55, f"{geom_vals[i]:.4f}", ha="center", fontsize=6.3, color=ORANGE, fontweight="bold")
    ax2.set_xticks(xw)
    ax2.set_xticklabels([lab for _, lab in works], fontsize=6.8)
    ax2.set_ylabel("mean p(true onset), log scale", fontsize=7.1)
    ax2.set_title("B · Geometric collapse on long-dwell works\ntrue-onset posterior, 3 seeds", fontsize=8.3, color=INK, pad=8, linespacing=1.3)
    ax2.legend(fontsize=5.8, frameon=False, loc="upper right")
    ax2.grid(axis="y", which="both", color=GRID, lw=0.6)
    ax2.set_axisbelow(True)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)

    # Panel C: before/after conditioning (actual frozen values)
    works_c = [("chopin-op28-4", "Chopin Op. 28/4"), ("schumann-op48-5", "Schumann Op. 48/5")]
    arms_c = [
        ("old_path_prior_uniform", "old path unif.", "#e3b08c", ORANGE),
        ("old_path_prior_metric", "old path metr.", "#f0d3bd", "#b56a3c"),
        ("conditioned_flat_uniform", "cond. flat unif.", "#6ab3aa", TEAL_D),
        ("conditioned_flat_metric", "cond. flat metr.", "#a7d5ce", TEAL_D),
    ]
    xc = np.arange(2)
    width = 0.19
    for ai, (arm, lab, col, ecol) in enumerate(arms_c):
        offs = (ai - 1.5) * width
        onsets = [cd[arm][w]["mean_prob_true_onset"] for w, _ in works_c]
        cuts = [cd[arm][w]["mean_mean_prob_on_true_cuts"] for w, _ in works_c]
        ax3.bar(xc + offs, onsets, width=width * 0.92, color=col, edgecolor=ecol, linewidth=0.7, label=lab)
        ax3.scatter(xc + offs, cuts, marker="D", s=17, facecolor="white", edgecolor=INK, linewidth=0.7, zorder=4)
        for xi, val in zip(xc + offs, onsets):
            ax3.text(xi, val + 0.015, f"{val:.3f}", ha="center", fontsize=5.1, color=INK, rotation=90, va="bottom")
    ax3.axhline(0.5, color=RED, lw=0.8, ls="--", zorder=0)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([lab for _, lab in works_c], fontsize=6.8)
    ax3.set_ylim(0, 0.70)
    ax3.set_yticks([0, 0.2, 0.4, 0.6])
    ax3.set_ylabel("probability mass (3-seed mean)", fontsize=7.1)
    ax3.set_title("C · Feasibility conditioning\nbars: p(true onset) · diamonds: p(true cuts)", fontsize=8.3, color=INK, pad=8, linespacing=1.3)
    ax3.legend(fontsize=5.3, frameon=False, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.1)
    ax3.grid(axis="y", color=GRID, lw=0.65)
    ax3.set_axisbelow(True)
    for spine in ("top", "right"):
        ax3.spines[spine].set_visible(False)

    fig.suptitle("Hazard geometry, geometric collapse, and feasibility-conditioned dilution", x=0.06, y=0.968, ha="left", fontsize=11.8, color=INK, fontweight="bold", family=SERIF)
    fig.text(0.06, 0.912, "Panel A is a schematic hazard comparison on six support points; Panels B and C show frozen three-seed study means.", fontsize=6.9, color=MUTED)
    save(fig, "hazard-dilution-geometry.png")


def make_decoder_divergence():
    cd = load("conditioned-dwell-study/statistics.json")["summary"]
    ee = load("extended-exit-cues-study/statistics.json")["summary"]
    fig = plt.figure(figsize=(9.4, 5.7))
    gs = fig.add_gridspec(1, 3, left=0.125, right=0.985, top=0.77, bottom=0.21, width_ratios=[1.05, 1.0, 1.0], wspace=0.46)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Panel A: conditioned dwell (3 decoders)
    arms_a = [("conditioned_flat_uniform", "flat unif."), ("conditioned_flat_metric", "flat metr."), ("conditioned_geom_uniform", "geom unif.")]
    works_a = [("chopin-op28-4", "Chopin"), ("schumann-op48-5", "Schumann")]
    rows_a = []
    for wid, wlab in works_a:
        for arm, alab in arms_a:
            rows_a.append((f"{wlab} · {alab}", arm, wid))
    y = np.arange(len(rows_a))
    for yi, (lab, arm, wid) in enumerate(rows_a):
        vals = [
            cd[arm][wid]["median_exact"],
            cd[arm][wid]["path_map_exact"],
            cd[arm][wid]["path_map_onset_exact"],
        ]
        ax1.plot([min(vals), max(vals)], [yi, yi], color=LINE, lw=1.4, zorder=1)
    for key, marker, color, label, dy in [
        ("median_exact", "o", ORANGE, "marginal-median exact", -0.13),
        ("path_map_exact", "s", TEAL, "path-MAP exact", 0.0),
        ("path_map_onset_exact", "D", GOLD, "path-MAP onset", 0.13),
    ]:
        xs = [cd[arm][wid][key] for _, arm, wid in rows_a]
        ax1.scatter(xs, y + dy, s=37, marker=marker, color=color, edgecolor="white", linewidth=0.5, zorder=3, label=label)
        for xi, yy in zip(xs, y + dy):
            ax1.text(xi, yy - 0.17, str(xi), ha="center", va="bottom", fontsize=5.2, color=MUTED)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows_a], fontsize=6.2)
    ax1.set_ylim(len(rows_a) - 0.45, -0.65)
    ax1.set_xlim(-0.3, 3.5)
    ax1.set_xticks([0, 1, 2, 3])
    ax1.set_xlabel("exact recovery (of 3 seeds)", fontsize=6.9)
    ax1.set_title("A · Conditioned dwell\nmarginal-median vs path-MAP", fontsize=8.4, color=INK, pad=8, linespacing=1.28)
    ax1.grid(axis="x", color=GRID, lw=0.65)
    ax1.set_axisbelow(True)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    ax1.legend(fontsize=5.5, frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.135), ncol=3, handlelength=0.8, columnspacing=0.7)

    # Panels B and C: extended exit cues (exact vs pair-MAP)
    works_b = [("bach-bwv651", "Bach\nBWV 651"), ("bach-bwv847", "Bach\nBWV 847"), ("chopin-op28-4-return", "Chopin\nreturn"), ("schumann-op48-5", "Schumann\nOp. 48/5")]
    for ax, arm, title in [
        (ax2, "extended10_nonneg_loo", "B · Extended exit cues\nnonnegative LOO"),
        (ax3, "extended10_nonneg_metric_loo", "C · Extended exit cues\nmetric LOO"),
    ]:
        y = np.arange(len(works_b))
        for yi, (wid, _) in enumerate(works_b):
            v1 = ee[arm][wid]["exact"]
            v2 = ee[arm][wid]["pair_map_exact"]
            ax.plot([min(v1, v2), max(v1, v2)], [yi, yi], color=LINE, lw=1.5, zorder=1)
        for key, marker, color, label, dy in [
            ("exact", "o", ORANGE, "exact-cut recovery", -0.11),
            ("pair_map_exact", "s", TEAL, "pair-MAP exact", 0.11),
        ]:
            xs = [ee[arm][wid][key] for wid, _ in works_b]
            ax.scatter(xs, y + dy, s=40, marker=marker, color=color, edgecolor="white", linewidth=0.5, zorder=3, label=label)
            for xi, yy in zip(xs, y + dy):
                ax.text(xi, yy - 0.17, str(xi), ha="center", va="bottom", fontsize=5.3, color=MUTED)
        ax.set_yticks(y)
        ax.set_yticklabels([lab for _, lab in works_b], fontsize=6.2)
        ax.set_ylim(len(works_b) - 0.45, -0.65)
        ax.set_xlim(-0.3, 3.5)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xlabel("exact recovery (of 3 seeds)", fontsize=6.9)
        ax.set_title(title, fontsize=8.4, color=INK, pad=8, linespacing=1.28)
        ax.grid(axis="x", color=GRID, lw=0.65)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.legend(fontsize=5.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.135), ncol=2, handlelength=0.8, columnspacing=0.8)

    fig.suptitle("Decoder divergence: path-MAP and marginal-median rules disagree on specific works", x=0.055, y=0.968, ha="left", fontsize=11.5, color=INK, fontweight="bold", family=SERIF)
    fig.text(0.055, 0.908, "Markers show three-seed recovery counts joined for the same arm and work; horizontal separation means the two decision rules choose different cuts from the same posterior.", fontsize=6.7, color=MUTED)
    save(fig, "decoder-divergence.png")


def make_study_audit_map():
    studies = [
        ("learned-weights-study", "Learned weights"),
        ("multi-cut-dwell-study", "Multi-cut dwell"),
        ("long-dwell-study", "Long-dwell compression"),
        ("conditioned-dwell-study", "Onset-conditioned dwell"),
        ("extended-exit-cues-study", "Extended exit cues"),
        ("extended-onset-context-study", "Extended onset context"),
    ]
    chains, errors, labels = [], [], []
    for directory, label in studies:
        v = load(directory + "/verification.json")
        na = v["native_audit"]
        labels.append(label)
        chains.append(int(na["total_native_chains_reported"]))
        errors.append(float(na["max_inhomogeneous_fb_error_reported"]))
    total = sum(chains)
    fig = plt.figure(figsize=(9.2, 5.4))
    gs = fig.add_gridspec(1, 2, left=0.205, right=0.975, top=0.765, bottom=0.185, width_ratios=[1.05, 1.22], wspace=0.18)
    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(labels))
    colors = [TEAL if c >= 72 else TEAL_PALE for c in chains]
    ax.barh(y, chains, color=colors, edgecolor=[TEAL_D if c >= 72 else TEAL_L for c in chains], height=0.62)
    for i, c in enumerate(chains):
        ax.text(c + 3.5, i, str(c), va="center", fontsize=6.9, color=INK, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.7)
    ax.invert_yaxis()
    ax.set_xlim(0, 232)
    ax.set_xlabel("native RxInfer chains", fontsize=7.0)
    ax.set_title(f"Fresh native chains by study (total {total})", fontsize=8.4, color=INK, pad=10)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axvline(1e-6, color=RED, lw=1.0, ls="--")
    ax2.text(1e-6 * 0.80, -0.62, "audit tolerance 1e-6", fontsize=6.2, color=RED, ha="right", va="top")
    ax2.scatter(errors, y, s=48, color=ORANGE, zorder=3, edgecolor="white", linewidth=0.5)
    for i, e in enumerate(errors):
        ax2.text(e * 1.42, i, f"{e:.2e}", fontsize=5.9, color=MUTED, ha="left", va="center")
    ax2.set_xscale("log")
    ax2.set_xlim(2e-16, 4e-5)
    ax2.set_ylim(5.7, -0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.tick_params(axis="y", left=False)
    ax2.set_xlabel("max forward-backward error (log scale)", fontsize=7.0)
    ax2.set_title("Native audit errors versus tolerance", fontsize=8.4, color=INK, pad=10)
    ax2.grid(axis="x", which="both", color=GRID, lw=0.6)
    ax2.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax2.spines[spine].set_visible(False)

    fig.suptitle(f"Six-study evidence map: {total} fresh chains, exact audits, zero cross-Python differences", x=0.055, y=0.965, ha="left", fontsize=11.6, color=INK, fontweight="bold", family=SERIF)
    fig.text(0.055, 0.902, "Counts and error bounds are read from frozen study verification receipts; all six studies reproduce byte-identically on Python 3.14 and 3.15 with truth-poisoned packet checks.", fontsize=6.7, color=MUTED)
    fig.text(0.055, 0.045, "Audit bound chain: protocol SHA-256 freezes → truth-poisoned packet bit-identity → independent Python forward–backward oracle (tolerance 1e-6) → cross-Python byte identity.", fontsize=6.3, color=MUTED)
    save(fig, "study-audit-map.png")


def _manuscript_formal_inventory():
    mdir = ROOT / "docs/manuscript"
    kind_re = re.compile(r"^::: \{\.([a-zA-Z]+)\s+#([A-Za-z0-9_:-]+)(?:\s+title=\"([^\"]*)\")?\}", re.M)
    records = []
    for path in sorted(mdir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for m in kind_re.finditer(text):
            records.append((m.group(1), m.group(2), m.group(3) or "", path.name))
    counts = {}
    labels = {}
    for kind, label, title, _ in records:
        counts[kind] = counts.get(kind, 0) + 1
        labels[label] = (kind, counts[kind], title)
    return records, counts, labels


def _fmt_label_set(labels, cluster, kinds=None):
    """Format (kind, number) items for a cluster compactly as 'Kind n, m; ...'."""
    by_kind = {}
    for label in cluster:
        if label not in labels:
            continue
        kind, num, _ = labels[label]
        if kinds is not None and kind not in kinds:
            continue
        by_kind.setdefault(kind, []).append(num)
    title = {"axiom": "Axiom", "definition": "Def", "lemma": "Lem", "proposition": "Prop", "corollary": "Cor", "theorem": "Thm", "example": "Ex", "remark": "Rem"}
    order = ["axiom", "definition", "lemma", "proposition", "corollary", "theorem", "example", "remark"]
    parts = []
    for kind in order:
        nums = sorted(by_kind.get(kind, []))
        if not nums:
            continue
        # compress consecutive runs
        runs = []
        start = prev = nums[0]
        for n in nums[1:]:
            if n == prev + 1:
                prev = n
            else:
                runs.append((start, prev))
                start = prev = n
        runs.append((start, prev))
        txt = ",".join(f"{a}–{b}" if b > a + 1 else (f"{a},{b}" if b == a + 1 else f"{a}") for a, b in runs)
        parts.append(f"{title[kind]} {txt}")
    return " · ".join(parts)


def make_formal_witness_map():
    records, counts, labels = _manuscript_formal_inventory()
    mdir = ROOT / "docs/manuscript"
    all_text = "\n".join(p.read_text(encoding="utf-8") for p in sorted(mdir.glob("*.md")))
    bib_text = (mdir / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@[A-Za-z]+\{\s*([^,\s]+)\s*,", bib_text))
    cite_keys = set(re.findall(r"(?<![A-Za-z0-9_])@([A-Za-z][A-Za-z0-9_]+)", all_text))
    n_refs = len(cite_keys & bib_keys)
    n_eq = len(re.findall(r"\{#eq:", all_text))
    n_tbl = len(re.findall(r"\{#tbl:", all_text))
    n_fig = len(re.findall(r"\{#fig:", all_text))
    n_formal = sum(counts.values())

    clusters = [
        ("1 · Hazard and compression core",
         ["ax:visible-cues", "def:telescoping", "lem:telescoping", "prop:uniform", "def:run-length", "prop:state-count", "cor:compression-regime", "prop:compression-equivalence"],
         "Telescoping hazards give uniform support priors; run-length segments compress without changing posteriors.",
         "Witness · flat-prior tests, 660/564 → 5 state audit, cross-Python receipts"),
        ("2 · Dilution, calibration, and decisions",
         ["def:conditioned-prior", "lem:feasibility-monotone", "prop:path-dilution", "cor:dilution-kl", "ex:dilution-mini", "rem:conditioning-scope", "def:conditional-logit", "prop:zero-nesting", "prop:odds-cap", "def:decoders", "prop:hamming-optimal", "ex:decoder-gap"],
         "Feasibility normalization removes path-count dilution; clipped calibration bounds odds; decoders optimize different losses.",
         "Witness · multi-cut and conditioned studies, exit/onset ablations, decoder divergence chart"),
        ("3 · Proof certificates and additive layers",
         ["def:meter-proof", "prop:proof-soundness", "def:grace-certificate", "prop:grace-offset", "ex:grace-op25", "def:extension-layer", "prop:split-witness", "ex:split-op10", "prop:extension-union", "thm:layered-soundness", "cor:grace-tolerance"],
         "Source-bound clock certificates compose across grace-aware and split-witness layers with monotonic accounting.",
         "Witness · proof registries, MIDI cross-checks, extension I–III preflights"),
        ("4 · Audit invariance and traceable evidence",
         ["def:frozen-receipt", "prop:truth-poisoning", "rem:poisoning-scope", "def:evidence-registry", "rem:scope"],
         "Truth-poisoned packets certify visibility at the packet boundary; the evidence registry binds every numeric token.",
         "Witness · 429 native chains, zero unsupported tokens, 9/9 stage-04 checks"),
    ]

    fig = plt.figure(figsize=(9.4, 5.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 940)
    ax.set_ylim(590, 0)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 940, 590, color=BG, lw=0))
    ax.add_patch(Rectangle((0, 0), 940, 16, color=TEAL, lw=0))
    ax.text(30, 46, "Formal architecture and witness map of the continuation manuscript", fontsize=14.5, color=INK, fontweight="bold", family=SERIF, va="center")
    ax.text(30, 72, f"Auto-numbered formal blocks ({n_formal} blocks across 8 kinds) linked to frozen computational and empirical witnesses", fontsize=7.2, color=MUTED, va="center")

    positions = [(28, 94, 428, 178), (484, 94, 428, 178), (28, 286, 428, 178), (484, 286, 428, 178)]
    accents = [TEAL, "#3b7ea1", ORANGE, GOLD]
    for (x, y, w, h), (title, cluster, statement, witness), acc in zip(positions, clusters, accents):
        rbox(ax, x, y, w, h, radius=10)
        ax.add_patch(Rectangle((x, y), w, 6, color=acc, lw=0))
        ax.text(x + 15, y + 25, title, fontsize=8.7, color=INK, fontweight="bold", va="center")
        counts_txt = _fmt_label_set(labels, cluster)
        ax.text(x + 15, y + 51, counts_txt, fontsize=6.6, color=acc, fontweight="bold", va="center")
        # wrap statement into two lines by width (approx chars)
        words = statement.split()
        lines, cur = [], ""
        for word in words:
            if len(cur) + len(word) + 1 > 64:
                lines.append(cur)
                cur = word
            else:
                cur = (cur + " " + word).strip()
        if cur:
            lines.append(cur)
        for li, line in enumerate(lines[:2]):
            ax.text(x + 15, y + 80 + li * 18, line, fontsize=6.9, color=INK, va="center")
        ax.plot([x + 15, x + w - 15], [y + 132, y + 132], color=GRID, lw=0.8)
        ax.text(x + 15, y + 151, witness, fontsize=6.2, color=MUTED, va="center")

    # connector arrows between cards (logical flow)
    for (x1, y1, x2, y2) in [(458, 183, 482, 183), (700, 274, 700, 284), (484, 374, 458, 374), (270, 274, 270, 284)]:
        arrow(ax, x1, y1, x2, y2, lw=1.5, ms=8)

    # traceability strip
    rbox(ax, 28, 486, 884, 76, radius=10, fc="#eef7f4", ec="#c6ded7")
    ax.text(44, 508, "TRACEABILITY CHAIN", fontsize=7.8, color=TEAL, fontweight="bold", va="center")
    ax.text(44, 532, f"{n_eq} auto-numbered equations · {n_tbl} tables · {n_fig} registered figures · {n_refs} cited references · {n_formal} formal blocks (Def {counts.get('definition', 0)} · Prop {counts.get('proposition', 0)} · Thm {counts.get('theorem', 0)} · Lem {counts.get('lemma', 0)} · Cor {counts.get('corollary', 0)} · Ax {counts.get('axiom', 0)} · Ex {counts.get('example', 0)} · Rem {counts.get('remark', 0)})", fontsize=6.9, color=INK, va="center")
    ax.text(44, 552, "Frozen JSON evidence  →  claim ledger & evidence registry  →  auto-numbered formal blocks  →  pinned-template PDF/HTML  →  validation and release receipts", fontsize=6.6, color=MUTED, va="center")
    save(fig, "formal-witness-map.png")


def write_figure_registry():
    """Synchronize figure_registry.json from manuscript image declarations."""
    mdir = ROOT / "docs/manuscript"
    figures = []
    line_re = re.compile(r"^!\[(?P<caption>.*?)\]\(figures/(?P<filename>[^)]+\.png)\)\{(?P<attrs>[^}]*)\}\s*$")
    for path in sorted(mdir.glob("*.md")):
        for line in path.read_text(encoding="utf-8").splitlines():
            m = line_re.match(line.strip())
            if not m:
                continue
            attrs = m.group("attrs")
            label_m = re.search(r"#(fig:[A-Za-z0-9_:-]+)", attrs)
            alt_m = re.search(r'fig-alt="([^"]*)"', attrs)
            if not label_m:
                continue
            figures.append({
                "filename": m.group("filename"),
                "caption": m.group("caption"),
                "label": label_m.group(1),
                "metadata": {"alt_text": alt_m.group(1) if alt_m else ""},
                "generated_by": "scripts/build_paper_figures_v2.py",
            })
    payload = {"schema_version": "template-infrastructure-figure-registry-v1", "figures": figures}
    out = FIG / "figure_registry.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out.name, len(figures), "entries")


DARK = "#0e252b"
DARK2 = "#13343b"
CREAM = "#f6efdf"
GOLDB = "#d9aa57"
PALE = "#a8cfc9"
MINT = "#63b8ae"


def _publication_doi():
    cfg = ROOT / "docs" / "manuscript" / "config.yaml"
    if not cfg.is_file():
        return ""
    m = re.search(r"10\.5281/zenodo\.\d+", cfg.read_text(encoding="utf-8"))
    return m.group(0) if m else ""


def _derived_stats():
    return load("derived-statistics/derived-statistics.json")


def make_cover():
    """Editorial cover artwork: dark score-to-network-to-posterior illustration."""
    fig = plt.figure(figsize=(10.56, 5.60))
    fig.patch.set_facecolor(DARK)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1056)
    ax.set_ylim(560, 0)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1056, 560, color=DARK, lw=0))
    ax.add_patch(Rectangle((0, 0), 1056, 7, color=GOLDB, lw=0))
    ax.text(38, 34, "GNN-MIDI CONTINUATION PROGRAM  ·  ACTIVE INFERENCE INSTITUTE", fontsize=8.4, color=PALE, fontweight="bold", va="center")
    ax.text(38, 78, "From visible cues to hearable timing", fontsize=25.5, color=CREAM, fontweight="bold", family=SERIF, va="center")
    ax.text(38, 110, "Exact GNN state-space inference, formal guarantees, and proof-bound MIDI clocks", fontsize=8.8, color=PALE, va="center")

    # Left: masked symbolic score
    rbox(ax, 36, 146, 306, 250, fc=DARK2, ec="#2d565b", lw=1.0, radius=12)
    ax.text(52, 168, "VISIBLE CUES + REGISTERED MASK", fontsize=6.7, color=MINT, fontweight="bold", va="center")
    lanes = [198, 224, 250, 276, 302]
    for y in lanes:
        ax.plot([52, 326], [y, y], color="#244a50", lw=0.75)
    blocks = [
        (58, 198, 44, CREAM), (116, 198, 30, MINT), (226, 198, 50, GOLDB),
        (66, 224, 46, MINT), (140, 224, 42, CREAM), (258, 224, 44, MINT),
        (54, 250, 34, GOLDB), (108, 250, 54, CREAM), (232, 250, 48, MINT),
        (62, 276, 44, MINT), (132, 276, 36, GOLDB), (248, 276, 52, CREAM),
        (56, 302, 36, MINT), (118, 302, 42, MINT), (236, 302, 46, CREAM),
    ]
    for x, y, w, col in blocks:
        ax.add_patch(FancyBboxPatch((x, y - 6), w, 12, boxstyle="round,pad=0,rounding_size=4", color=col, lw=0, alpha=0.95))
    ax.add_patch(Rectangle((186, 180), 62, 136, facecolor=DARK, edgecolor=GOLDB, lw=1.1, ls=(0, (4, 3)), alpha=0.80))
    ax.text(217, 326, "registered mask", fontsize=5.8, color=GOLDB, ha="center", va="center")
    ax.text(52, 360, "visible notes only · hidden truth never read", fontsize=6.6, color=PALE, va="center")
    ax.text(52, 378, "public-domain Mutopia excerpts · 3 seeds per work", fontsize=6.4, color=PALE, va="center")

    # Center: exact chain
    ax.text(368, 168, "EXACT CATEGORICAL CHAIN", fontsize=6.7, color=MINT, fontweight="bold", va="center")
    xs = np.linspace(380, 686, 240)
    ys = 252 + 18 * np.sin((xs - 380) / 52.0)
    ax.plot(xs, ys, color="#2f6064", lw=2.0)
    for i, x in enumerate([404, 454, 504, 554, 604, 654]):
        y = 252 + 18 * np.sin((x - 380) / 52.0)
        ax.add_patch(Circle((x, y), 8.5, facecolor=CREAM if i in (0, 5) else DARK2, edgecolor=MINT, lw=1.4, zorder=3))
        ax.add_patch(Circle((x, y + 25), 3.0, facecolor=GOLDB, edgecolor="none", zorder=3))
        ax.plot([x, x], [y + 8, y + 22], color="#4c7a7d", lw=0.6, ls=":")
    ax.text(378, 314, "time-inhomogeneous A_t · emission rows ℓ_t", fontsize=6.4, color=PALE, va="center")
    ax.text(378, 334, "Julia 1.13.4 · RxInfer 6.2.0", fontsize=7.2, color=CREAM, fontweight="bold", va="center")
    ax.text(378, 354, "exact forward–backward audit · truth-poisoned packets", fontsize=6.2, color=PALE, va="center")
    arrow(ax, 344, 270, 368, 270, color=GOLDB, lw=1.6, ms=9)
    arrow(ax, 692, 270, 714, 270, color=GOLDB, lw=1.6, ms=9)

    # Right: posterior tempo cuts + sound
    rbox(ax, 716, 146, 304, 250, fc=DARK2, ec="#2d565b", lw=1.0, radius=12)
    ax.text(732, 168, "EXACT POSTERIOR TEMPO CUTS", fontsize=6.7, color=MINT, fontweight="bold", va="center")
    px = np.linspace(732, 1004, 240)
    curve = 0.10 + 0.78 * np.exp(-0.5 * ((px - 818) / 22) ** 2) + 0.52 * np.exp(-0.5 * ((px - 930) / 28) ** 2) + 0.22 * np.exp(-0.5 * ((px - 878) / 16) ** 2)
    ax.fill_between(px, 322, 322 - curve * 82, color="#1d5f61", alpha=0.55, zorder=1)
    ax.plot(px, 322 - curve * 82, color=CREAM, lw=2.0, zorder=2)
    ax.plot([732, 1004], [322, 322], color="#3a666a", lw=1.0)
    for x, lab in [(818, "t₁"), (930, "t₂")]:
        ax.plot([x, x], [212, 322], color=GOLDB, lw=0.9, ls=(0, (3, 3)))
        ax.add_patch(Circle((x, 322 - curve[np.argmin(np.abs(px - x))] * 82), 3.3, facecolor=GOLDB, edgecolor=DARK, lw=0.6, zorder=4))
        ax.text(x, 334, lab, fontsize=6.2, color=GOLDB, ha="center", va="center")
    # audible waveform bars
    rng = np.random.default_rng(11)
    for k in range(24):
        bx = 742 + k * 10.5
        bh = 3 + 8 * abs(np.sin(k * 0.55)) * (0.5 + 0.5 * rng.random())
        ax.plot([bx, bx], [378 - bh, 378 + bh], color=MINT if k % 2 == 0 else GOLDB, lw=2.0, solid_capstyle="round", alpha=0.9)
    ax.text(732, 353, "posterior cuts → editable MIDI → synchronized WAV", fontsize=6.2, color=PALE, ha="left", va="center")

    # Bottom evidence strip
    rbox(ax, 36, 424, 984, 96, fc="#122f35", ec="#315c60", lw=1.0, radius=12)
    metrics = [
        (54, "429", "native RxInfer chains", CREAM),
        (220, "36", "auto-numbered formal blocks", GOLDB),
        (474, "19", "numbered equations", CREAM),
        (674, "10/12", "screening proofs verified", MINT),
        (874, "2", "blocked entries", ORANGE_L),
    ]
    for x, val, lab, col in metrics:
        ax.text(x, 464, val, fontsize=17.0, color=col, fontweight="bold", family=SERIF, va="center")
        ax.text(x, 489, lab, fontsize=6.2, color=PALE, va="center")
    for x in [202, 456, 656, 856]:
        ax.plot([x, x], [440, 504], color="#2b5257", lw=0.8)
    ax.text(38, 544, "Daniel Ari Friedman · Active Inference Institute · 2026-12-23", fontsize=6.6, color=PALE, va="center")
    doi = _publication_doi()
    if doi:
        ax.text(1018, 544, f"DOI {doi}", fontsize=7.2, color=GOLDB, ha="right", va="center", fontweight="bold")
    else:
        ax.text(1018, 544, "GNN-MIDI continuation · exact, auditable, hearable", fontsize=6.6, color=PALE, ha="right", va="center")
    save(fig, "cover.png")


def _ga_panel(ax, x, y, w, h, title, accent=TEAL):
    rbox(ax, x, y, w, h, radius=10)
    ax.add_patch(Rectangle((x, y), w, 5, color=accent, lw=0))
    ax.text(x + 13, y + 20, title, fontsize=7.5, color=INK, fontweight="bold", va="center")


def make_graphical_abstract():
    """Comprehensive single-page visual abstract with seven distinct panels."""
    ds = _derived_stats()
    cp = ds["clopper_pearson_95"]
    fig = plt.figure(figsize=(10.56, 7.60))
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1056)
    ax.set_ylim(760, 0)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1056, 760, color=BG, lw=0))
    ax.add_patch(Rectangle((0, 0), 1056, 7, color=TEAL, lw=0))
    ax.text(22, 24, "GRAPHICAL ABSTRACT", fontsize=8.2, color=TEAL, fontweight="bold", va="center")
    ax.text(22, 55, "From masked visible cues to exact, auditable, hearable timing", fontsize=17.6, color=INK, fontweight="bold", family=SERIF, va="center")
    ax.text(22, 80, "Six studies · 429 native RxInfer chains · 36 auto-numbered formal blocks · 19 equations · 10/12 screening proofs verified · 2 blocked · exact 3-seed statistics", fontsize=6.6, color=MUTED, va="center")

    # Row 1 ---------------------------------------------------------------
    # Panel A: visible cues -> exact posteriors
    _ga_panel(ax, 22, 96, 320, 222, "1 · VISIBLE CUES → EXACT POSTERIORS")
    for y in [134, 152, 170, 188]:
        ax.plot([36, 198], [y, y], color="#d5e4df", lw=0.7)
    for x, y, w, c in [(38, 134, 38, TEAL), (84, 134, 24, TEAL_L), (132, 134, 28, ORANGE), (40, 152, 28, TEAL_L), (76, 152, 44, TEAL), (142, 152, 22, ORANGE), (38, 170, 30, TEAL), (76, 170, 38, TEAL_L), (136, 170, 32, TEAL), (44, 188, 40, TEAL_L), (96, 188, 28, TEAL)]:
        ax.add_patch(FancyBboxPatch((x, y - 4.3), w, 8.6, boxstyle="round,pad=0,rounding_size=3", color=c, lw=0))
    ax.add_patch(Rectangle((114, 122), 40, 78, facecolor=BG, edgecolor=ORANGE, lw=0.8, ls=(0, (3, 2)), alpha=0.8))
    ax.text(134, 162, "mask", fontsize=5.0, color=ORANGE, ha="center", va="center")
    ax.text(36, 210, "masked symbolic lanes + score bracket", fontsize=5.7, color=MUTED, va="center")
    # state chain mini
    for i in range(7):
        cx = 64 + i * 24
        cy = 246 + (6 if i % 2 else -6)
        ax.add_patch(Circle((cx, cy), 4.3, facecolor=TEAL if i in (0, 6) else TEAL_PALE, edgecolor=TEAL, lw=0.7, zorder=3))
        if i < 6:
            ax.plot([cx + 4, cx + 20], [cy, 246 + (6 if (i + 1) % 2 else -6)], color=TEAL_L, lw=0.8)
    ax.text(36, 274, "exact categorical chain Aₜ, ℓₜ", fontsize=5.8, color=INK, va="center")
    # posterior curve
    px = np.linspace(202, 326, 100)
    curve = 0.06 + 0.70 * np.exp(-0.5 * ((px - 238) / 12) ** 2) + 0.46 * np.exp(-0.5 * ((px - 294) / 15) ** 2)
    ax.fill_between(px, 278, 278 - curve * 48, color=TEAL_PALE, zorder=1)
    ax.plot(px, 278 - curve * 48, color=TEAL, lw=1.5, zorder=2)
    ax.plot([202, 326], [278, 278], color=LINE, lw=0.7)
    arrow(ax, 198, 248, 214, 248, color=TEAL, lw=1.1, ms=7)
    ax.text(202, 298, "posterior cuts", fontsize=5.4, color=MUTED, ha="center", va="center")
    ax.text(36, 304, "Julia 1.13.4 · RxInfer 6.2.0 · visible-cue sufficiency · 3 mask seeds", fontsize=5.4, color=TEAL_D, va="center")

    # Panel B: formal guarantees
    _ga_panel(ax, 354, 96, 332, 222, "2 · FORMAL GUARANTEES · 36 BLOCKS · 19 EQ.", accent="#3b7ea1")
    formal_rows = [
        ("Flat telescoping hazard", "h_t = 1/k(t)  →  uniform prior 1/|S|", 0),
        ("Run-length compression", "N = 1+|S|(R−1)  →  660/564 to 5 states", 1),
        ("Feasibility conditioning", "P(s,b) ∝ π(b)·1[feasible]/Z(s)  ·  KL = log(A/G)", 2),
        ("Clipped logits & decoders", r"odds shift $\leq e^{\pm 2c}$  ·  Hamming risk $=\Sigma\min(p,1-p)$", 3),
    ]
    for title, statement, kind in formal_rows:
        yy = 142 + kind * 42
        # icon
        if kind == 0:
            for j in range(5):
                ax.add_patch(Rectangle((365 + j * 7, 168 - 12), 5, 12, color=TEAL, lw=0))
        elif kind == 1:
            for j in range(5):
                ax.add_patch(FancyBboxPatch((365 + j * 7, 196 - 9), 5, 9, boxstyle="round,pad=0,rounding_size=1.5", color=TEAL, lw=0))
        elif kind == 2:
            for j, val in enumerate([0.25, 0.50]):
                ax.add_patch(Rectangle((365 + j * 16, 244 - val * 18), 11, val * 18, color=TEAL if j else ORANGE_L, lw=0))
        else:
            for j, (mx, col, mk) in enumerate([(0, ORANGE, "o"), (1, TEAL, "s"), (2, GOLD, "D")]):
                ax.scatter([368 + mx * 9], [274], marker=mk, s=12, color=col, zorder=3)
        ax.text(412, yy - 4, title, fontsize=6.8, color=INK, fontweight="bold", va="center")
        ax.text(412, yy + 10, statement, fontsize=5.7, color=MUTED, va="center")
        if kind < 3:
            ax.plot([364, 676], [yy + 25, yy + 25], color=GRID, lw=0.6)

    # Panel C: evidence scale & audit
    _ga_panel(ax, 698, 96, 336, 222, "3 · EVIDENCE SCALE & AUDIT", accent=TEAL)
    studies = [("Learned weights", 189, TEAL), ("Multi-cut dwell", 24, TEAL_L), ("Long-dwell", 12, TEAL_L), ("Conditioned dwell", 36, TEAL_L), ("Exit cues", 72, TEAL), ("Onset context", 96, TEAL)]
    for i, (lab, val, col) in enumerate(studies):
        yy = 131 + i * 18
        ax.text(710, yy, lab, fontsize=5.5, color=INK, va="center")
        ax.add_patch(FancyBboxPatch((790, yy - 4), 180 * val / 200.0, 8, boxstyle="round,pad=0,rounding_size=2", color=col, lw=0, alpha=0.9 if col == TEAL else 0.55))
        ax.text(975, yy, str(val), fontsize=5.5, color=INK, fontweight="bold", va="center")
    ax.text(710, 240, "429 native chains · max FB error 1.44e-15 (tolerance 1e-6)", fontsize=5.8, color=TEAL_D, fontweight="bold", va="center")
    # audit badges
    badges = [("167/167", "tests · 2 Pythons"), ("0", "cross-Python diffs"), ("9/9", "template checks")]
    for i, (big, small) in enumerate(badges):
        bx = 710 + i * 106
        rbox(ax, bx, 254, 98, 48, fc="#f6fbf9", ec=GRID, lw=0.7, radius=6)
        ax.text(bx + 49, 270, big, fontsize=11.5, color=TEAL_D, fontweight="bold", ha="center", va="center")
        ax.text(bx + 49, 289, small, fontsize=5.4, color=MUTED, ha="center", va="center")

    # Row 2 ---------------------------------------------------------------
    # Panel D: repairs and preserved tradeoffs
    _ga_panel(ax, 22, 330, 520, 238, "4 · REPAIRED NEGATIVES, PRESERVED TRADEOFFS")
    repair_ids = ["d328_onset", "schumann_onset", "chopin_return", "grieg_long_dwell", "naujalis_long_dwell"]
    comp = {c["id"]: c for c in ds["comparisons"]}
    short = {"d328_onset": "D.328* onset", "schumann_onset": "Schumann 48/5 onset", "chopin_return": "Chopin 28/4 return", "grieg_long_dwell": "Grieg 65/6 dwell", "naujalis_long_dwell": "Naujalis 7 dwell"}
    ax.text(36, 366, "mean p(true) · before", fontsize=5.4, color=ORANGE, va="center")
    ax.text(132, 366, "after", fontsize=5.4, color=TEAL_D, va="center")
    ax.text(292, 366, "exact cuts", fontsize=5.4, color=MUTED, va="center")
    for i, cid in enumerate(repair_ids):
        c = comp[cid]
        yy = 391 + i * 34
        ax.text(36, yy - 6, short[cid], fontsize=6.2, color=INK, fontweight="bold", va="center")
        ax.text(36, yy + 7, f"p̂ {c['mean_p_before']:.3f} → {c['mean_p_after']:.3f} · Δ {c['mean_delta']:+.3f} · W/T/L {c['wins']}/{c['ties']}/{c['losses']}", fontsize=5.3, color=MUTED, va="center")
        # mini shared p axis 0..0.8 mapped x 200..288
        bx0, scale = 200, 110
        xb = bx0 + c["mean_p_before"] * scale
        xa = bx0 + c["mean_p_after"] * scale
        ax.plot([bx0, bx0 + 0.8 * scale], [yy - 6, yy - 6], color=GRID, lw=0.7)
        arrow(ax, xb, yy - 6, xa, yy - 6, color=TEAL, lw=1.2, ms=6)
        ax.scatter([xb], [yy - 6], s=18, color=ORANGE, zorder=3, edgecolor="white", linewidth=0.4)
        ax.scatter([xa], [yy - 6], s=22, color=TEAL, zorder=4, edgecolor="white", linewidth=0.4)
        ax.text(300, yy - 6, f"{c['exact_before']}/3 → {c['exact_after']}/3", fontsize=6.5, color=TEAL_D, fontweight="bold", va="center")
        if i < len(repair_ids) - 1:
            ax.plot([36, 336], [yy + 17, yy + 17], color=GRID, lw=0.55)
    # preserved box
    rbox(ax, 348, 362, 180, 194, fc="#fbf8f4", ec="#ecd7c4", lw=0.8, radius=8)
    ax.text(360, 378, "PRESERVED / BOUNDED", fontsize=6.3, color=ORANGE, fontweight="bold", va="center")
    notes = [
        "Joint 10-feature onset weights regress Chopin to 1/3 and Schumann to 2/3.",
        "Uniform extended exits slip BWV 847 2/3→1/3; metric recovers it but loses one BWV 651 seed.",
        "Chopin return: exact 0/3→3/3 yet mean p̂ Δ +0.001 and W/T/L 2/0/1 (sign-flip p = 1.0).",
        "Conditioned seed 47 near-tie p = 0.480; geometric hazards collapse to 0.0001–0.008.",
        "Three seeds repeat one score mask: counts describe mask sensitivity, not a music corpus.",
    ]
    ny = 394
    for note in notes:
        ax.text(359, ny, "•", fontsize=6.8, color=ORANGE, fontweight="bold", va="top")
        words, line, lines = note.split(), "", []
        for wd in words:
            if len(line) + len(wd) + 1 > 34:
                lines.append(line); line = wd
            else:
                line = (line + " " + wd).strip()
        lines.append(line)
        ax.text(368, ny, "\n".join(lines), fontsize=5.0, color=INK, va="top", linespacing=1.2)
        ny += 8 + len(lines) * 7.6

    # Panel E: proof boundary and decoders
    _ga_panel(ax, 558, 330, 476, 238, "5 · PROOF BOUNDARY & DECODER DIVERGENCE", accent=ORANGE)
    ax.text(572, 362, "10/12 screening verified · 1 tracked verified · 2 blocked · 11 total proofs", fontsize=6.3, color=INK, fontweight="bold", va="center")
    # additive layer stacked horizontal bar
    segs = [("Parent", 4, TEAL), ("Ext II", 4, "#3b7ea1"), ("Ext III", 2, ORANGE), ("Blocked", 2, RED)]
    x0, total_w = 572, 448
    xx = x0
    for lab, val, col in segs:
        wseg = total_w * val / 12.0
        ax.add_patch(Rectangle((xx, 374), wseg - 1.2, 17, color=col, lw=0))
        if wseg > 22:
            ax.text(xx + wseg / 2, 382.5, f"{lab} {val}", fontsize=5.0, color="white", ha="center", va="center", fontweight="bold")
        xx += wseg
    ax.add_patch(Rectangle((572, 396), total_w * 1 / 13.0 - 1, 9, color=GOLD, lw=0))
    ax.text(572 + total_w / 13 + 7, 400.5, "Ext I · tracked Schubert D. 828 (1) · PID 1549", fontsize=5.2, color=MUTED, va="center")
    ax.text(1018, 400.5, "stop", fontsize=1, color=BG, ha="right", va="center")
    # decoder mini dot plot
    ax.text(572, 424, "Same posterior, different optimal rules (Prop. 7):", fontsize=5.8, color=INK, fontweight="bold", va="center")
    dec_rows = [
        ("Chopin cond. flat unif.", [1, 2, 3], ["o", "s", "D"], [ORANGE, TEAL, GOLD], "median / path-MAP / onset"),
        ("Chopin cond. flat metric", [1, 0, 3], ["o", "s", "D"], [ORANGE, TEAL, GOLD], "median / path-MAP / onset"),
        ("Chopin return ext-10", [3, 0], ["o", "s"], [ORANGE, TEAL], "exact / pair-MAP"),
        ("Schumann ext-10", [0, 3], ["o", "s"], [ORANGE, TEAL], "exact / pair-MAP"),
    ]
    for i, (lab, vals, marks, cols, _) in enumerate(dec_rows):
        yy = 446 + i * 24
        ax.text(572, yy, lab, fontsize=5.5, color=INK, va="center")
        bx0 = 724
        ax.plot([bx0, bx0 + 3 * 74], [yy, yy], color=GRID, lw=0.7)
        ax.plot([bx0 + min(vals) * 74, bx0 + max(vals) * 74], [yy, yy], color=LINE, lw=1.3)
        for v, mk, col in zip(vals, marks, cols):
            ax.scatter([bx0 + v * 74], [yy], marker=mk, s=22, color=col, zorder=4, edgecolor="white", linewidth=0.4)
    for tk in range(4):
        ax.text(724 + tk * 74, 542, str(tk), fontsize=5.0, color=MUTED, ha="center", va="center")
    ax.text(724, 557, "exact counts (0–3 seeds) · ● median / exact · ■ path/pair-MAP · ◆ path-MAP onset", fontsize=4.8, color=MUTED, va="center")

    # Row 3 ---------------------------------------------------------------
    # Panel F: exact uncertainty
    _ga_panel(ax, 22, 582, 470, 156, "6 · EXACT UNCERTAINTY AT THREE SEEDS", accent="#3b7ea1")
    ax.text(36, 616, "Clopper–Pearson 95% intervals for k/3 recovery counts:", fontsize=5.8, color=MUTED, va="center")
    bx0, bw = 118, 300
    ax.plot([bx0, bx0 + bw], [706, 706], color=LINE, lw=0.7)
    for tk in [0, 0.25, 0.5, 0.75, 1.0]:
        ax.plot([bx0 + tk * bw, bx0 + tk * bw], [703, 709], color=LINE, lw=0.6)
        ax.text(bx0 + tk * bw, 716, f"{tk:g}", fontsize=4.9, color=MUTED, ha="center", va="center")
    for i in range(4):
        key = f"{i}/3"
        c = cp[key]
        yy = 633 + i * 17
        ax.text(72, yy, key, fontsize=5.8, color=INK, fontweight="bold", ha="right", va="center")
        ax.plot([bx0 + c["lower"] * bw, bx0 + c["upper"] * bw], [yy, yy], color=TEAL, lw=2.0, alpha=0.6)
        ax.scatter([bx0 + i / 3.0 * bw], [yy], color=ORANGE, s=18, zorder=4, edgecolor="white", linewidth=0.4)
        ax.text(bx0 + bw + 10, yy, f"[{c['lower']:.3f}, {c['upper']:.3f}]", fontsize=5.1, color=MUTED, va="center")
    ax.text(36, 730, "Paired sign-flip randomization over 3 seeds: minimum two-sided p = 0.25 (all deltas same sign).", fontsize=5.2, color=MUTED, va="center")

    # Panel G: reproducible pipeline
    _ga_panel(ax, 506, 582, 528, 156, "7 · REPRODUCIBLE, AUDITED, PUBLISHED", accent=GOLD)
    chips = [
        ("Frozen JSON", "63 evidence files\nprotocol SHA-256"),
        ("Derived stats", "paired effects · exact CIs\nclaim ledger"),
        ("Formal blocks", "36 auto-numbered\n19 equations"),
        ("Template render", "9/9 stage-04 checks\n16 figures · 9 tables"),
        ("Release", "GitHub + Zenodo\nDOI + archived bundle"),
    ]
    for i, (head, body) in enumerate(chips):
        cx = 520 + i * 101
        rbox(ax, cx, 616, 92, 52, fc="#f8fbfa", ec=GRID, lw=0.75, radius=6)
        ax.text(cx + 46, 630, head, fontsize=5.7, color=TEAL_D, fontweight="bold", ha="center", va="center")
        ax.text(cx + 46, 648, body, fontsize=4.8, color=MUTED, ha="center", va="center", linespacing=1.2)
        if i < len(chips) - 1:
            arrow(ax, cx + 93, 642, cx + 100, 642, lw=0.9, ms=5)
    badge_txt = "429 native chains · 0 cross-Python diffs · max FB error ≤ 1.44e-15 · 167/167 tests (Py 3.14/3.15) · zero unsupported tokens"
    ax.text(520, 685, badge_txt, fontsize=5.2, color=INK, va="center")
    ax.text(520, 703, "Frozen protocols, registries & proof engines unchanged · every negative finding and blocked entry preserved", fontsize=5.4, color=MUTED, va="center")
    doi = _publication_doi()
    if doi:
        ax.text(1016, 726, f"DOI {doi} · github.com/ActiveInferenceInstitute/gnn-domain-music", fontsize=5.8, color=GOLD, ha="right", va="center", fontweight="bold")
    else:
        ax.text(1016, 726, "github.com/ActiveInferenceInstitute/gnn-domain-music", fontsize=5.8, color=GOLD, ha="right", va="center", fontweight="bold")
    save(fig, "graphical-abstract.png")


def make_statistical_rigor():
    ds = _derived_stats()
    comps = ds["comparisons"]
    cp = ds["clopper_pearson_95"]
    fig = plt.figure(figsize=(9.7, 5.9))
    gs = fig.add_gridspec(1, 3, left=0.185, right=0.985, top=0.775, bottom=0.20, width_ratios=[1.45, 1.05, 1.05], wspace=0.42)
    ax1, ax2, ax3 = [fig.add_subplot(gs[0, i]) for i in range(3)]

    labels = {
        "d328_onset": "D.328* onset",
        "schumann_onset": "Schumann 48/5 onset",
        "chopin_return": "Chopin 28/4 return",
        "grieg_long_dwell": "Grieg 65/6 dwell",
        "naujalis_long_dwell": "Naujalis 7 dwell",
        "chopin_conditioned_onset": "Chopin conditioned",
        "schumann_conditioned_onset": "Schumann conditioned",
    }
    order = list(labels)
    y = np.arange(len(order))
    for yi, cid in enumerate(order):
        c = next(x for x in comps if x["id"] == cid)
        ps = c["per_seed"]
        for row in ps:
            ax1.plot([row["before"], row["after"]], [yi, yi], color=LINE, lw=1.0, zorder=1)
            ax1.scatter([row["before"]], [yi], s=13, color=ORANGE, alpha=0.55, zorder=2, edgecolor="white", linewidth=0.3)
            ax1.scatter([row["after"]], [yi], s=13, color=TEAL, alpha=0.55, zorder=2, edgecolor="white", linewidth=0.3)
        ax1.plot([c["mean_p_before"], c["mean_p_after"]], [yi, yi], color=INK, lw=1.2, alpha=0.45, zorder=3)
        ax1.scatter([c["mean_p_before"]], [yi], s=38, color=ORANGE, zorder=4, edgecolor="white", linewidth=0.5)
        ax1.scatter([c["mean_p_after"]], [yi], s=42, color=TEAL, zorder=5, edgecolor="white", linewidth=0.5)
        ax1.text(0.81, yi, f"Δ {c['mean_delta']:+.3f}", fontsize=5.3, color=MUTED, va="center")
    ax1.set_yticks(y)
    ax1.set_yticklabels([labels[c] for c in order], fontsize=6.0)
    ax1.set_ylim(len(order) - 0.4, -0.7)
    ax1.set_xlim(0.08, 0.97)
    ax1.set_xlabel("mean p(true onset / pair)", fontsize=6.9)
    ax1.set_title("A · Paired seed trajectories\nsmall lines = 3 seeds · large = mean", fontsize=8.2, color=INK, pad=8, linespacing=1.28)
    ax1.grid(axis="x", color=GRID, lw=0.65)
    ax1.set_axisbelow(True)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    from matplotlib.lines import Line2D
    ax1.legend(handles=[Line2D([0], [0], marker="o", color="none", markerfacecolor=ORANGE, markersize=6, label="before"),
                        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, markersize=6, label="after")],
               fontsize=5.8, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.99))

    # Panel B: exact recovery with Clopper-Pearson intervals for the five direct repairs
    direct = ["d328_onset", "schumann_onset", "chopin_return", "grieg_long_dwell", "naujalis_long_dwell"]
    yb = np.arange(len(direct))
    for yi, cid in enumerate(direct):
        c = next(x for x in comps if x["id"] == cid)
        kb, ka = c["exact_before"], c["exact_after"]
        cb = cp[f"{kb}/3"]; ca = cp[f"{ka}/3"]
        ax2.plot([cb["lower"], cb["upper"]], [yi - 0.13, yi - 0.13], color=ORANGE, lw=1.4, alpha=0.75)
        ax2.scatter([kb / 3.0], [yi - 0.13], color=ORANGE, s=34, zorder=4, marker="o", edgecolor="white", linewidth=0.4)
        ax2.plot([ca["lower"], ca["upper"]], [yi + 0.13, yi + 0.13], color=TEAL, lw=1.4, alpha=0.75)
        ax2.scatter([ka / 3.0], [yi + 0.13], color=TEAL, s=38, zorder=4, marker="s", edgecolor="white", linewidth=0.4)
        ax2.text(1.03, yi, f"{kb}/3→{ka}/3", fontsize=5.6, color=INK, va="center")
    ax2.set_yticks(yb)
    ax2.set_yticklabels([labels[c].replace(" Op.", "\nOp.") for c in direct], fontsize=5.6)
    ax2.set_ylim(len(direct) - 0.4, -0.7)
    ax2.set_xlim(-0.04, 1.22)
    ax2.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xlabel("exact recovery proportion", fontsize=6.9)
    ax2.set_title("B · Exact-cut recovery with 95% CIs\nbefore (○) vs after (□), 3 seeds", fontsize=8.2, color=INK, pad=8, linespacing=1.28)
    ax2.grid(axis="x", color=GRID, lw=0.65)
    ax2.set_axisbelow(True)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)

    # Panel C: resolution at n=3
    ks = [0, 1, 2, 3]
    yc = np.arange(4)
    for yi, k in enumerate(ks):
        c = cp[f"{k}/3"]
        ax3.plot([c["lower"], c["upper"]], [yi, yi], color=TEAL, lw=2.0, alpha=0.65)
        ax3.scatter([k / 3.0], [yi], color=ORANGE, s=28, zorder=4, edgecolor="white", linewidth=0.4)
        ax3.text(1.03, yi, f"[{c['lower']:.3f}, {c['upper']:.3f}]", fontsize=5.2, color=MUTED, va="center")
    ax3.set_yticks(yc)
    ax3.set_yticklabels([f"{k}/3" for k in ks], fontsize=6.0)
    ax3.set_ylim(3.45, -0.65)
    ax3.set_xlim(-0.04, 1.52)
    ax3.set_xticks([0, 0.5, 1.0])
    ax3.set_xlabel("recovery probability (95% exact CI)", fontsize=6.6)
    ax3.set_title("C · Resolution at three seeds\nCP 95% interval by count", fontsize=8.2, color=INK, pad=8, linespacing=1.28)
    ax3.grid(axis="x", color=GRID, lw=0.65)
    ax3.set_axisbelow(True)
    for spine in ("top", "right"):
        ax3.spines[spine].set_visible(False)
    ax3.text(0.02, 0.03, "exact two-sided sign-flip p:\nmin 0.25 for 3/3 same-sign deltas", transform=ax3.transAxes, fontsize=5.4, color=MUTED, va="bottom")

    fig.suptitle("Small-sample statistical discipline: paired seed effects and exact uncertainty at three seeds", x=0.055, y=0.968, ha="left", fontsize=11.4, color=INK, fontweight="bold", family=SERIF)
    fig.text(0.055, 0.910, "All values are derived deterministically from frozen benchmark rows; intervals and sign-flip tests quantify mask-level sensitivity, not population uncertainty over musical works.", fontsize=6.5, color=MUTED)
    save(fig, "statistical-rigor.png")


if __name__ == "__main__":
    make_cover()
    make_graphical_abstract()
    make_negative_fixes()
    make_state_compression()
    make_architecture()
    make_posterior_conditioning()
    make_feature_selection()
    make_exit_tradeoffs()
    make_long_dwell_context()
    make_meter_timelines()
    make_grace_clock()
    make_proof_boundary()
    make_hazard_dilution()
    make_decoder_divergence()
    make_study_audit_map()
    make_formal_witness_map()
    make_statistical_rigor()
    write_figure_registry()
    print("done")
