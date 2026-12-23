"""Generate publication-quality figures for the improved continuation manuscript."""

from __future__ import annotations

import json
import os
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
def make_cover():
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
    ax.text(798, 324, "150/150 tests", fontsize=12.5, color=TEAL, fontweight="bold", va="center")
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
def make_graphical_abstract():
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
    ax.text(808, 322, "150/150 tests", fontsize=8.2, color=INK, va="center")
    ax.text(808, 344, "max FB error ≤ 1.44e-15", fontsize=7.6, color=TEAL_D, fontweight="bold", va="center")

    for x1, x2 in ((256, 276), (520, 540), (772, 792)):
        arrow(ax, x1, 236, x2, 236, lw=2.4, ms=12)

    rbox(ax, 38, 386, 980, 142, radius=12)
    ax.text(56, 410, "WHAT CHANGED", fontsize=8.8, color=TEAL, fontweight="bold", va="center")

    bullets = [
        "Flat telescoping hazards remove exponential survival bias; run-length states compress 660/564 per-pulse states to 5 (132× / 112.8×) with exact onset posteriors.",
        "Nested training-only selection discovers atk8: Schumann Op. 48/5 rises 1/3 → 3/3; external context lifts long-dwell Grieg and Naujalis alias ties 0/3 → 3/3 (p ≈ 0.498 → 0.737).",
        "Extended multi-scale exit cues restore Chopin Op. 28/4 return 0/3 → 3/3; onset-conditioned paths restore path-MAP onset 0/3 → 3/3 on Chopin and Schumann.",
        "Negative boundary retained: joint ten-feature weights regress Chopin 1/3 and Schumann 2/3; uniform extended exit cues slip BWV 847 to 1/3; 8/12 proofs remain blocked.",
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
        ("Chopin Op. 28/4 4-cut", "old path prior 0/3", 0, "conditioned sparse 3/3", 3),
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
    ]
    yy = 190
    for text in negs:
        ax.text(826, yy, "•", fontsize=10, color=ORANGE, fontweight="bold", va="top")
        ax.text(838, yy, text, fontsize=7.3, color=INK, va="top", linespacing=1.25)
        yy += 42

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
    ax.text(42, 574, "Six follow-up studies · 429 fresh native RxInfer chains · 8 stacked layers · 150/150 coupled_midi tests", fontsize=7.9, color=TEAL_D, fontweight="bold", va="center")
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
def make_meter_timelines():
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
    fig = plt.figure(figsize=(9.0, 5.7))
    ax = fig.add_axes([0.04, 0.32, 0.92, 0.52])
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
    axb = fig.add_axes([0.08, 0.12, 0.84, 0.14])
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
    print("done")
