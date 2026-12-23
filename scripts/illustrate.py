"""Generate the graphical abstract, evidence plates, in-text figures and registry.

Every plotted value is read from the committed evidence JSON at generation time.
The script is deterministic and offline: it writes RGB PNGs with white
backgrounds, plate Markdown, the figure registry and the manuscript config.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs/manuscript"
FIG = PAPER / "figures"
SPEC = json.loads((ROOT / "scripts/edition.json").read_text())
EDITION = json.loads((ROOT / "publication.json").read_text())
PILOT = json.loads((ROOT / "evidence/pilot.json").read_text())
ROBUST = json.loads((ROOT / "evidence/robustness.json").read_text())
MODEL = json.loads((ROOT / "evidence/model-study.json").read_text())
EXT = json.loads((ROOT / "evidence/extension.json").read_text())
DOMAIN = json.loads((ROOT / "evidence/domain-check.json").read_text())
GEN = json.loads((ROOT / "evidence/generative.json").read_text())
MARKET = json.loads((ROOT / "evidence/report-market.json").read_text())
ACQ = json.loads((ROOT / "evidence/acquisition.json").read_text())
PRIMARY = json.loads((ROOT / "evidence/primary.json").read_text())
SECOND = json.loads((ROOT / "evidence/second.json").read_text())
VALID = json.loads((ROOT / "evidence/validation-summary.json").read_text())
PUBLIC = json.loads((ROOT / "evidence/public-summary.json").read_text())
EXPLOIT_P = json.loads((ROOT / "exploratory/primary.json").read_text())
EXPLOIT_S = json.loads((ROOT / "exploratory/second.json").read_text())

INK = "#0D2542"
MUTED = "#465D70"
RULE = "#CCD7DE"
PAPERWHITE = "#FFFFFF"
BERRY = SPEC["color"]
BERRY_LIGHT = SPEC["light"]
TEAL = "#006E69"
SLATE = "#3B5B77"
SLATE_LIGHT = "#8FA6BA"
ORANGE = "#AE4B16"
GOLD = "#9A6B00"

EXPECTED = [
    "panel-1.png",
    "panel-2.png",
    "panel-3.png",
    "panel-4.png",
    "panel-5.png",
    "panel-6.png",
    "panel-7.png",
    "paired.png",
    "design-flow.png",
    "sensitivity.png",
    "replication.png",
]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def fmt(v: float, digits: int = 4) -> str:
    return f"{v:.{digits}g}".replace("-", "−")


def dec(v: float, digits: int = 3, signed: bool = False) -> str:
    text = f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"
    return text.replace("-", "−")


def plus(v: float, digits: int = 3) -> str:
    return ("+" if v >= 0 else "−") + f"{abs(v):.{digits}g}"


def save_mpl(fig, path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from PIL import Image

    FigureCanvasAgg(fig)
    fig.canvas.draw()
    im = Image.frombytes(
        "RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()
    ).convert("RGB")
    im.save(path)


def style_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": RULE,
            "axes.linewidth": 0.8,
            "font.size": 11,
            "axes.titlesize": 12,
            "figure.facecolor": PAPERWHITE,
            "axes.facecolor": PAPERWHITE,
            "savefig.facecolor": PAPERWHITE,
        }
    )
    return plt


def plate_frame(plt, num: int, kicker: str, title: str, subtitle: str, interpretation: str):
    from matplotlib.lines import Line2D
    import textwrap

    fig = plt.figure(figsize=(9.2, 6.75), dpi=210)
    fig.patch.set_facecolor(PAPERWHITE)
    fig.add_artist(
        Line2D([0.035, 0.965], [0.955, 0.955], color=BERRY, lw=3.2, transform=fig.transFigure)
    )
    fig.text(0.04, 0.910, kicker.upper(), color=BERRY, weight="bold", fontsize=11.5)
    fig.text(
        0.96,
        0.910,
        f"{num:02d} / 04",
        ha="right",
        color=INK,
        fontsize=11.5,
        family="DejaVu Sans Mono",
    )
    fig.text(0.04, 0.832, title, color=INK, weight="bold", fontsize=21)
    fig.text(0.04, 0.787, subtitle, color=BERRY, fontsize=12.5)
    fig.add_artist(
        Line2D([0.04, 0.96], [0.178, 0.178], color=RULE, lw=1.0, transform=fig.transFigure)
    )
    fig.text(0.04, 0.150, "WHAT THIS SHOWS", color=BERRY, weight="bold", fontsize=10.5)
    lines = textwrap.wrap(interpretation, width=88)
    if len(lines) > 3:
        raise ValueError(f"Plate interpretation too long: {interpretation}")
    for i, line in enumerate(lines):
        fig.text(0.04, 0.112 - i * 0.031, line, color=INK, fontsize=11.5)
    return fig


def plate_context(panel_index: int):
    p = PILOT["panels"][panel_index - 1]
    kicker = "Musical coordination  /  Original control"
    title = p["title"]
    interpretation = SPEC["interpretation"][panel_index - 1]
    return p, kicker, title, interpretation


# ---------------------------------------------------------------------------
# Frontmatter plates (panels 1-4)
# ---------------------------------------------------------------------------

def plate_1_and_2(which: int):
    plt = style_mpl()
    p, kicker, title, interpretation = plate_context(which)
    size = "Duet" if which == 1 else "Quartet"
    voices = 2 if size == "Duet" else 4
    summary = PILOT["summary_by_size"][size]
    episodes = [e for e in PILOT["episodes"] if e["voices"] == voices]
    filters = ["fixed", "symmetric", "switching"]
    labels = ["Fixed", "Symmetric", "Switching"]
    medians = [summary["median_performance_error_by_filter_ms"][k] for k in filters]
    colors = [SLATE, TEAL, BERRY]
    fig = plate_frame(
        plt,
        which,
        kicker,
        title,
        f"Median absolute next-onset error (ms) · lower is better · n = {len(episodes)} paired {size.lower()} performances",
        interpretation,
    )
    diff = summary["median_paired_switching_minus_symmetric_ms"]
    lo, hi = summary["paired_switching_minus_symmetric_range_ms"]
    count = summary["forecast_count_per_policy_performance"]
    fig.text(
        0.04,
        0.705,
        f"n = {len(episodes)} performances × {count} directed forecasts per filter",
        fontsize=10.0,
        color=MUTED,
    )
    signed = lambda v: f"{v:+.3f}".replace("-", "−")
    fig.text(
        0.04,
        0.676,
        f"Switching − symmetric median = {signed(diff)} ms (seed range {signed(lo)} to {signed(hi)} ms)",
        fontsize=10.0,
        color=MUTED,
    )
    fig.text(
        0.04,
        0.648,
        "Bars and diamonds: group medians · dots: individual performance medians",
        fontsize=9.5,
        color=MUTED,
    )
    ax = fig.add_axes([0.135, 0.275, 0.755, 0.355])
    y = list(range(len(filters)))
    for i, (key, label, value, color) in enumerate(zip(filters, labels, medians, colors)):
        vals = [e["scores"][key]["median_absolute_error_ms"] for e in episodes]
        ax.barh(
            i,
            value,
            height=0.50,
            color=color,
            alpha=0.20,
            edgecolor=color,
            linewidth=1.6,
        )
        jitter = [(j - (len(vals) - 1) / 2) * 0.062 for j in range(len(vals))]
        ax.scatter(
            vals,
            [i + dy for dy in jitter],
            s=22,
            facecolor=PAPERWHITE,
            edgecolor=color,
            linewidth=1.1,
            zorder=4,
        )
        ax.plot([value, value], [i - 0.33, i + 0.33], color=color, lw=3.2, zorder=5)
        ax.scatter([value], [i], marker="D", s=70, color=color, edgecolor=PAPERWHITE, linewidth=1.2, zorder=6)
        ax.text(
            6.65,
            i,
            f"{value:.3f} ms",
            va="center",
            ha="right",
            color=color,
            fontsize=13,
            weight="bold",
        )
    ax.set_yticks(y, labels, fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, 6.85)
    ax.set_xticks([0, 2, 4, 6])
    ax.tick_params(axis="x", labelsize=11)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_xlabel("Median absolute next-onset error (ms)", fontsize=11.5, labelpad=8)
    ax.grid(axis="x", color="#DCE5EA", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    out = FIG / f"panel-{which}.png"
    save_mpl(fig, out)
    plt.close(fig)

    quote = lambda s: s.replace('"', "'")
    caption = (
        f"{size} next-onset error in milliseconds for the fixed, symmetric and switching filters. "
        f"Bars mark the median of {len(episodes)} paired {size.lower()} performance medians, dots show the individual "
        f"performance medians, and direct labels give the group medians; the switching-minus-symmetric paired median is "
        f"{dec(diff, 3, True)} ms (seed range {dec(lo, 3, True)} to {dec(hi, 3, True)} ms) over {count} directed forecasts per performance."
    )
    alt = (
        f"Horizontal bar chart of {size.lower()} median absolute next-onset error in milliseconds: "
        f"Fixed {dec(medians[0], 3)}, Symmetric {dec(medians[1], 3)}, Switching {dec(medians[2], 3)}, with {len(episodes)} individual "
        f"performance medians overlaid; switching minus symmetric paired median is {dec(diff, 3, True)} ms "
        f"(seed range {dec(lo, 3, True)} to {dec(hi, 3, True)} ms) across {count} directed forecasts per performance."
    )
    md = f'# {title}\n\n![{quote(caption)}](figures/panel-{which}.png){{#fig:panel{which} width=100% fig-alt="{quote(alt)}"}}\n'
    (PAPER / f"00{chr(96 + which)}_plate.md").write_text(md, encoding="utf-8")


def plate_3():
    plt = style_mpl()
    p, kicker, title, interpretation = plate_context(3)
    fig = plate_frame(
        plt,
        3,
        kicker,
        title,
        "Mean probability on the simulated leader · cues visible vs masked · n = 10 paired per size",
        interpretation,
    )
    ax = fig.add_axes([0.115, 0.285, 0.80, 0.43])
    sizes = [("Duet", 2), ("Quartet", 4)]
    summary = PILOT["summary_by_size"]
    for i, (name, voices) in enumerate(sizes):
        eps = [e for e in PILOT["episodes"] if e["voices"] == voices]
        masks = [e["masked_scores"]["switching"]["mean_true_role_probability"] for e in eps]
        vis = [e["scores"]["switching"]["mean_true_role_probability"] for e in eps]
        yc = 1.0 - i
        for j, (m, v) in enumerate(zip(masks, vis)):
            yoff = yc + (j - (len(masks) - 1) / 2) * (0.50 / max(1, len(masks) - 1))
            ax.plot([m, v], [yoff, yoff], color=SLATE_LIGHT, lw=1.0, alpha=0.85, zorder=1)
            ax.scatter([m], [yoff], marker="s", s=22, facecolor=PAPERWHITE, edgecolor=INK, linewidth=0.9, zorder=2)
            ax.scatter([v], [yoff], marker="o", s=26, color=BERRY, zorder=3)
        mm = summary[name]["mean_true_role_probability_masked"]
        mv = summary[name]["mean_true_role_probability_with_cues"]
        ax.scatter([mm], [yc], marker="s", s=120, facecolor=PAPERWHITE, edgecolor=INK, linewidth=2.2, zorder=5)
        ax.scatter([mv], [yc], marker="o", s=140, color=BERRY, edgecolor=PAPERWHITE, linewidth=1.2, zorder=5)
        ax.plot([mm, mv], [yc, yc], color=INK, lw=2.0, zorder=4)
        ax.text(
            mm - 0.022, yc + 0.06, f"{mm:.3f}", ha="right", va="center", fontsize=12.5, weight="bold",
            color=INK, bbox=dict(facecolor=PAPERWHITE, edgecolor="none", pad=1.2), zorder=6,
        )
        ax.text(
            mv + 0.022, yc + 0.06, f"{mv:.3f}", ha="left", va="center", fontsize=12.5, weight="bold",
            color=BERRY, bbox=dict(facecolor=PAPERWHITE, edgecolor="none", pad=1.2), zorder=6,
        )
        gains = ROBUST["outputs"]["by_size"][str(voices)]["role_probability_gains"]
        total = ROBUST["outputs"]["by_size"][str(voices)]["performance_count"]
        ax.text(
            0.02,
            yc + 0.345,
            f"Cues raised leader probability in {gains}/{total} {name.lower()} performances",
            fontsize=10.2,
            color=MUTED,
            va="center",
            ha="left",
        )
    ax.set_yticks([1.0, 0.0], ["Duet", "Quartet"], fontsize=13)
    ax.set_ylim(-0.48, 1.68)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_xlabel("Mean probability assigned to simulated leader", fontsize=11.5, labelpad=8)
    ax.grid(axis="x", color="#DCE5EA", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=PAPERWHITE, markeredgecolor=INK, markersize=9, label="Cues masked"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BERRY, markeredgecolor=BERRY, markersize=10, label="Cues visible"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.15), ncol=2, frameon=False, fontsize=10.5)
    save_mpl(fig, FIG / "panel-3.png")
    plt.close(fig)

    dm = summary["Duet"]["mean_true_role_probability_masked"]
    dv = summary["Duet"]["mean_true_role_probability_with_cues"]
    qm = summary["Quartet"]["mean_true_role_probability_masked"]
    qv = summary["Quartet"]["mean_true_role_probability_with_cues"]
    n_duet = len([e for e in PILOT["episodes"] if e["voices"] == 2])
    n_quartet = len([e for e in PILOT["episodes"] if e["voices"] == 4])
    duet_gain = ROBUST["outputs"]["by_size"]["2"]["role_probability_gains"]
    quartet_gain = ROBUST["outputs"]["by_size"]["4"]["role_probability_gains"]
    caption = (
        f"Mean probability assigned to the simulated leader by the switching filter with cues visible or masked, "
        f"across {n_duet} paired duet and {n_quartet} paired quartet performances. Lines join each performance's matched conditions "
        f"and large markers show group means. Cue visibility increased the assigned probability in {duet_gain} of {n_duet} duet and "
        f"{quartet_gain} of {n_quartet} quartet performances."
    )
    alt = (
        f"Paired slope plot of mean probability assigned to the simulated leader with cues visible versus masked. "
        f"Duet means are {dm:.3f} masked and {dv:.3f} visible; quartet means are {qm:.3f} masked and {qv:.3f} visible; "
        f"{n_duet} individual paired duet and {n_quartet} quartet performance points are shown; role probability increased in "
        f"{duet_gain} of {n_duet} duet and {quartet_gain} of {n_quartet} quartet performances."
    )
    (PAPER / "00c_plate.md").write_text(
        f'# {title}\n\n![{caption}](figures/panel-3.png){{#fig:panel3 width=100% fig-alt="{alt}"}}\n',
        encoding="utf-8",
    )


def plate_4():
    plt = style_mpl()
    p, kicker, title, interpretation = plate_context(4)
    labels = p["labels"]
    beats = [int(re.search(r"(\d+)", lab).group(1)) for lab in labels]
    mean_vals = p["values"]
    diffs = []
    for e in PILOT["episodes"]:
        if e["voices"] != 4:
            continue
        a = e["recovery"]["phase_spread_ms"]
        b = e["no_impulse_recovery"]["phase_spread_ms"]
        diffs.append([a[beat - 1] - b[beat - 1] for beat in beats])
    se = []
    for j in range(len(beats)):
        column = [row[j] for row in diffs]
        se.append(statistics.stdev(column) / math.sqrt(len(column)) if len(column) > 1 else 0.0)
    fig = plate_frame(
        plt,
        4,
        kicker,
        title,
        f"Mean paired increase in within-beat spread (ms) · n = {len(diffs)} paired quartet performances",
        interpretation,
    )
    ax = fig.add_axes([0.105, 0.285, 0.82, 0.445])
    for row in diffs:
        ax.plot(beats, row, color=SLATE_LIGHT, lw=0.9, alpha=0.7, zorder=1)
    ax.errorbar(beats, mean_vals, yerr=se, color=BERRY, lw=2.6, marker="o", markersize=6, capsize=3, zorder=4, label="Mean ± 1 SE")
    ax.axhline(0, color=INK, lw=0.9)
    impulse_beat = PILOT["design"]["impulse_beat"]
    ax.axvline(impulse_beat, color=BERRY, ls="--", lw=1.1, alpha=0.65)
    peak_i = max(range(len(beats)), key=lambda j: mean_vals[j])
    ax.annotate(
        f"Beat {beats[peak_i]}: +{mean_vals[peak_i]:.1f} ms mean",
        xy=(beats[peak_i], mean_vals[peak_i]),
        xytext=(beats[peak_i] + 0.42, mean_vals[peak_i] + 7.0),
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.9),
        fontsize=10.5,
        color=INK,
        weight="bold",
    )
    ax.annotate(
        f"Beat {beats[-1]}: {mean_vals[-1]:.1f} ms",
        xy=(beats[-1], mean_vals[-1]),
        xytext=(beats[-1] - 1.35, mean_vals[-1] + 13),
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.9),
        fontsize=10.5,
        color=INK,
    )
    rec = PILOT["summary_by_size"]["Quartet"]["recovery_beats"]
    ax.text(
        0.59,
        0.965,
        f"Impulse: +{PILOT['design']['impulse_ms']:.0f} ms on one voice at beat {impulse_beat}\n"
        f"Recovery criterion: {PILOT['design']['recovery_run']} consecutive beats ≤ {PILOT['design']['recovery_limit_ms']:.0f} ms\n"
        f"Median recovery latency: {statistics.median(rec):.0f} beats (range {min(rec):.0f}–{max(rec):.0f})",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.7,
        color=MUTED,
        linespacing=1.35,
    )
    ax.set_xticks(beats, [f"Beat {b}" for b in beats], fontsize=10.5)
    ax.set_ylabel("Spread increase vs no-impulse (ms)", fontsize=11.5, labelpad=8)
    ax.set_ylim(-3, 74)
    ax.grid(axis="y", color="#DCE5EA", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=10)
    save_mpl(fig, FIG / "panel-4.png")
    plt.close(fig)

    vals_txt = ", ".join(f"Beat {b} {v:.1f}" for b, v in zip(beats, mean_vals))
    rec = PILOT["summary_by_size"]["Quartet"]["recovery_beats"]
    caption = (
        f"Mean paired increase in quartet within-beat spread in milliseconds at beats {beats[0]} to {beats[-1]} after an impulse at beat {impulse_beat}. "
        f"Bold line and markers show the mean across {len(diffs)} paired quartet performances, thin lines show individual paired performances, "
        f"and whiskers show ±1 standard error; recovery uses {PILOT['design']['recovery_run']} consecutive beats at or below "
        f"{PILOT['design']['recovery_limit_ms']:.0f} ms and had median latency {statistics.median(rec):.0f} beats "
        f"(range {min(rec):.0f} to {max(rec):.0f})."
    )
    alt = (
        f"Line chart of quartet spread increase in milliseconds from beat {beats[0]} to beat {beats[-1]}: "
        f"mean values {vals_txt}, with {len(diffs)} individual paired performance trajectories and ±1 standard error whiskers."
    )
    (PAPER / "00d_plate.md").write_text(
        f'# {title}\n\n![{caption}](figures/panel-4.png){{#fig:panel4 width=100% fig-alt="{alt}"}}\n',
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# In-text panels 5-7
# ---------------------------------------------------------------------------

def panel_5():
    plt = style_mpl()
    fig, ax = plt.subplots(figsize=(9.0, 4.95), dpi=210)
    fig.patch.set_facecolor(PAPERWHITE)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.72, bottom=0.23)
    by_size = ROBUST["outputs"]["by_size"]
    matched = ROBUST["inputs"]["matched_performances"]
    names = [("2", "Duet", 1.0), ("4", "Quartet", 0.0)]
    for key, name, ycenter in names:
        seeds = sorted(matched[key], key=lambda s: int(s))
        vals_m = [matched[key][s]["masked_minus_symmetric_error_ms"] for s in seeds]
        vals_v = [matched[key][s]["visible_minus_symmetric_error_ms"] for s in seeds]
        for j, (m, v) in enumerate(zip(vals_m, vals_v)):
            yoff = ycenter + (j - (len(seeds) - 1) / 2) * (0.58 / max(1, len(seeds) - 1))
            ax.plot([m, v], [yoff, yoff], color=SLATE_LIGHT, lw=0.9, alpha=0.8, zorder=1)
            ax.scatter([m], [yoff], marker="s", s=22, facecolor=PAPERWHITE, edgecolor=INK, linewidth=0.9, zorder=2)
            ax.scatter([v], [yoff], marker="o", s=26, color=BERRY, zorder=3)
        med_m = by_size[key]["masked_minus_symmetric_error_median_ms"]
        med_v = by_size[key]["visible_minus_symmetric_error_median_ms"]
        ax.scatter([med_m], [ycenter], marker="s", s=135, facecolor=PAPERWHITE, edgecolor=INK, linewidth=2.2, zorder=5)
        ax.scatter([med_v], [ycenter], marker="o", s=150, color=BERRY, edgecolor=PAPERWHITE, linewidth=1.2, zorder=5)
        ax.plot([med_m, med_v], [ycenter, ycenter], color=INK, lw=2.2, zorder=4)
        ax.text(
            med_m - 0.012, ycenter + 0.075, dec(med_m, 3, True), ha="right", va="center", fontsize=11.5,
            weight="bold", bbox=dict(facecolor=PAPERWHITE, edgecolor="none", pad=1.0), zorder=6,
        )
        ax.text(
            med_v + 0.012, ycenter + 0.075, dec(med_v, 3, True), ha="left", va="center", fontsize=11.5,
            weight="bold", color=BERRY, bbox=dict(facecolor=PAPERWHITE, edgecolor="none", pad=1.0), zorder=6,
        )
    ax.axvline(0, color=INK, lw=1.0)
    ax.set_yticks([1.0, 0.0], ["Duet", "Quartet"], fontsize=12.5)
    ax.set_ylim(-0.55, 1.45)
    ax.set_xlim(-0.60, 0.42)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_xlabel("Switching − symmetric onset error (ms, lower favors switching)", fontsize=11.5, labelpad=8)
    fig.text(0.04, 0.94, "Cue sensitivity of timing error · matched performances", fontsize=15, weight="bold", color=INK)
    fig.text(
        0.04,
        0.895,
        "n = 10 paired duet and 10 paired quartet performances; lines join visible and masked conditions; markers show medians",
        fontsize=9.8,
        color=MUTED,
    )
    ax.grid(axis="x", color="#DCE5EA", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=PAPERWHITE, markeredgecolor=INK, markersize=9, label="Cues masked"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BERRY, markeredgecolor=BERRY, markersize=10, label="Cues visible"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False, fontsize=9.8)
    d2, d4 = by_size["2"], by_size["4"]
    fig.text(
        0.10,
        0.045,
        f"Timing improved with cues: duet {d2['timing_error_improvements']}/{d2['performance_count']}, "
        f"quartet {d4['timing_error_improvements']}/{d4['performance_count']} · "
        f"role probability higher: {d2['role_probability_gains']}/{d2['performance_count']} and "
        f"{d4['role_probability_gains']}/{d4['performance_count']} · n = 10 paired per size",
        fontsize=9.4,
        color=MUTED,
    )
    save_mpl(fig, FIG / "panel-5.png")
    plt.close(fig)


def panel_6():
    plt = style_mpl()
    fig, ax = plt.subplots(figsize=(9.0, 4.70), dpi=210)
    fig.patch.set_facecolor(PAPERWHITE)
    fig.subplots_adjust(left=0.14, right=0.63, top=0.76, bottom=0.22)
    rows = sorted([s for s in EXT["series"] if s["voices"] == 4], key=lambda s: s["offset_ms"])
    labels = [f"{int(r['offset_ms']):+d} ms" for r in rows]
    values = [r["mean_delta"]["mae_ms"] for r in rows]
    intervals = [r["paired_bootstrap_95"]["mae_ms"] for r in rows]
    better = [r["timing_better_count"] for r in rows]
    role_better = [r["role_better_count"] for r in rows]
    n_each = len(EXT["series"][0]["rows"])
    y = list(range(len(rows)))
    for i, (label, val, ci, win, rwin) in enumerate(zip(labels, values, intervals, better, role_better)):
        lo, hi = ci
        color = BERRY if val > 0 else TEAL
        ax.errorbar([val], [i], xerr=[[val - lo], [hi - val]], fmt="o", color=color, ecolor=color, capsize=4, lw=2.2, ms=7)
        ax.scatter([val], [i], s=85, facecolor=color, edgecolor=PAPERWHITE, linewidth=1.2, zorder=4)
        signed = lambda v: f"{v:+.3f}".replace("-", "−")
        ax.text(
            1.03,
            i,
            f"{signed(val)} ms [{signed(lo)}, {signed(hi)}]\nTiming better {win}/{n_each} · role better {rwin}/{n_each}",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=9.4,
            color=INK,
            linespacing=1.35,
        )
    ax.axvline(0, color=INK, lw=1.0)
    ax.set_yticks(y, labels, fontsize=11.5)
    ax.set_ylim(-0.65, len(rows) - 0.35)
    ax.set_xlim(-0.42, 1.38)
    ax.set_xlabel("Mean visible-minus-masked absolute onset error (ms)", fontsize=11.5, labelpad=8)
    ax.set_title(
        "Quartet onset error under cue visibility",
        loc="left",
        fontsize=14.5,
        weight="bold",
        color=INK,
        pad=28,
    )
    ax.text(
        0.0,
        1.035,
        "Phase target relative to followers; positive = higher error with cues; whiskers: 95% paired bootstrap intervals",
        transform=ax.transAxes,
        fontsize=9.8,
        color=MUTED,
        va="bottom",
    )
    ax.grid(axis="x", color="#DCE5EA", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.text(
        0.14,
        0.055,
        f"n = {n_each} paired synthetic quartets per phase; roles scored by Brier loss, timing by mean absolute onset error",
        fontsize=9.6,
        color=MUTED,
    )
    save_mpl(fig, FIG / "panel-6.png")
    plt.close(fig)


def panel_7():
    plt = style_mpl()
    held = GEN["phases"]["heldout"]
    n = held["n"]
    arms = ["fixed_playback", "delivery_control", "emission_control"]
    arm_labels = ["Fixed playback", "Receipt-dated control", "Emission-dated control"]
    colors = [SLATE, TEAL, BERRY]
    spread = [held["scores"][a] for a in arms]
    recovery = [held["recovery"][a] for a in arms]
    contrast = held["contrast"]
    fig = plt.figure(figsize=(9.0, 5.4), dpi=210)
    fig.patch.set_facecolor(PAPERWHITE)
    fig.subplots_adjust(left=0.17, right=0.96, top=0.72, bottom=0.27, wspace=0.32)
    ax1 = fig.add_axes([0.20, 0.27, 0.31, 0.45])
    ax2 = fig.add_axes([0.575, 0.27, 0.345, 0.45])
    for ax, data, title, unit in (
        (ax1, spread, "A · Mean within-beat spread", "Milliseconds (lower is better)"),
        (ax2, recovery, "B · Recovery latency", "Beats after impulse (lower is better)"),
    ):
        y = list(range(len(arms)))
        for i, (a, lab, col, stat) in enumerate(zip(arms, arm_labels, colors, data)):
            mean, se = stat["mean"], stat["se"]
            ax.barh(i, mean, height=0.46, color=col, alpha=0.20, edgecolor=col, linewidth=1.5)
            ax.errorbar([mean], [i], xerr=[1.96 * se], fmt="o", color=col, ecolor=col, capsize=4, lw=2.0, ms=6, zorder=4)
            pad = 0.045 * max(d["mean"] for d in data)
            ax.text(mean + 1.96 * se + pad, i, f"{mean:.3f}", va="center", ha="left", fontsize=11.5, weight="bold", color=INK)
        ax.set_yticks(y, arm_labels if ax is ax1 else ["", "", ""], fontsize=10.5)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=12.5, weight="bold", color=INK, pad=14)
        ax.set_xlabel(unit, fontsize=10.5, labelpad=6)
        ax.grid(axis="x", color="#DCE5EA", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        vals = [d["mean"] for d in data]
        maxv = max(v + 1.96 * d["se"] for v, d in zip(vals, data))
        ax.set_xlim(0, maxv * 1.30)
    fig.text(0.04, 0.935, "Held-out performance · lossy quartet", fontsize=17, weight="bold", color=INK)
    fig.text(
        0.04,
        0.878,
        f"n = {n} matched synthetic worlds; bars: means; whiskers: ±1.96 SE; paired contrast emission minus receipt",
        fontsize=10.5,
        color=MUTED,
    )
    mean_txt = format(contrast["mean"], ".5f").replace("-", "−")
    fig.text(
        0.575,
        0.045,
        f"Spread: {mean_txt} ms (SE {contrast['se']:.5f})\n"
        f"{contrast['favorable']} favorable · {contrast['adverse']} adverse · {contrast['ties']} ties\n"
        "No censored recoveries in either arm",
        fontsize=10.0,
        color=INK,
        linespacing=1.45,
    )
    save_mpl(fig, FIG / "panel-7.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Paired comparison, sensitivity grids and replication summary
# ---------------------------------------------------------------------------

def paired():
    plt = style_mpl()
    fig = plt.figure(figsize=(9.0, 6.3), dpi=210)
    fig.patch.set_facecolor(PAPERWHITE)
    panels = [
        ("primary", PRIMARY, "A  Study I · tempo forecasting", "next-beat period error avoided (ms)"),
        ("second", SECOND, "B  Study II · harmonic inference", "wrong-key chord fraction avoided"),
    ]
    for i, (key, initial, title, unit) in enumerate(panels):
        ax = fig.add_axes([0.225, 0.565 - i * 0.425, 0.555, 0.245])
        spec = json.loads((ROOT / "studies" / key / "design.json").read_text())
        direction = 1 if spec["direction"] == "max" else -1
        rows = []
        for setting in ("mechanism", "stress"):
            s0 = initial["phases"][setting]["summary"]
            rows.append((setting, "initial", 128, direction * s0["delta"], s0["se"]))
            s1 = VALID[key]["phases"][setting]
            rows.append((setting, "validation", 512, s1["gain"][0], s1["gain"][1]))
        values = [r[3] for r in rows]
        ses = [r[4] for r in rows]
        bound = max(abs(v) + 2.0 * se for v, se in zip(values, ses)) or 1
        ax.axvline(0, color=INK, lw=1.0)
        ax.set_xlim(-0.22 * bound, 1.46 * bound)
        ax.set_ylim(3.55, -0.55)
        ax.set_yticks(
            range(4),
            [
                "Mechanism · initial 128",
                "Mechanism · validation 512",
                "Stress · initial 128",
                "Stress · validation 512",
            ],
            fontsize=10.0,
        )
        ax.set_title(title, loc="left", fontsize=12.5, color=INK, weight="bold", pad=10)
        ax.tick_params(axis="both", length=0, labelsize=10.0, labelcolor=INK, pad=6)
        ax.ticklabel_format(style="plain", axis="x", useOffset=False)
        ax.locator_params(axis="x", nbins=5)
        for j, (setting, source, n, value, se) in enumerate(rows):
            color = SLATE if setting == "mechanism" else BERRY
            if source == "initial":
                ax.errorbar(
                    value, j, xerr=1.96 * se, color=color, fmt="s", mfc=PAPERWHITE,
                    mec=color, ecolor=color, capsize=4, lw=2.0, ms=6.5, zorder=4,
                )
            else:
                ax.errorbar(
                    value, j, xerr=1.96 * se, color=color, fmt="o", mfc=color,
                    mec=color, ecolor=color, capsize=4, lw=2.0, ms=7, zorder=4,
                )
            txt = format(value, "+.3g") if abs(value) >= 0.001 else format(value, "+.2g")
            ax.text(
                1.14 * bound,
                j,
                txt,
                color=color,
                va="center",
                ha="left",
                fontsize=10.0,
                weight="bold",
                clip_on=False,
            )
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.5, color="#D4E0E5")
        ax.set_xlabel(unit, fontsize=10.5, labelpad=5)
    fig.text(0.035, 0.962, "Paired gains · positive favors the proposed rule", fontsize=14.5, weight="bold", color=INK)
    fig.text(
        0.035,
        0.925,
        "Squares: initial studies (128 worlds) · circles: independent validation (512 fresh labels) · whiskers: ±1.96 paired SE",
        fontsize=9.8,
        color=MUTED,
    )
    fig.text(
        0.035,
        0.025,
        "Mechanism and stress reuse labels within each sample (rows paired, not independent); Study I and Study II use different labels.",
        fontsize=9.3,
        color=MUTED,
    )
    save_mpl(fig, FIG / "paired.png")
    plt.close(fig)


def sensitivity():
    plt = style_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 5.2), dpi=210)
    fig.patch.set_facecolor(PAPERWHITE)
    fig.subplots_adjust(left=0.085, right=0.94, top=0.76, bottom=0.22, wspace=0.34)
    datasets = [
        (axes[0], EXPLOIT_P, "A · Period error avoided", "Cue loss", "Late delay (beats)", "Next-beat period error avoided (ms)", "ms"),
        (axes[1], EXPLOIT_S, "B · Tonal error avoided", "Note error", "Retention", "Wrong-key chord fraction avoided", "fraction"),
    ]
    for ax, data, title, xlabel, legend_title, ylabel, unit in datasets:
        levels = data["levels"]
        x = list(range(len(levels)))
        colors_ctx = [BERRY, SLATE]
        markers = ["o", "s"]
        linestyles = ["-", "--"]
        for j, ctx in enumerate(data["contexts"]):
            cells = [c for c in data["cells"] if c["context"] == ctx]
            cells = sorted(cells, key=lambda c: levels.index(c["value"]))
            gains = [c["gain"][0] for c in cells]
            ses = [c["gain"][1] for c in cells]
            ax.errorbar(
                x,
                gains,
                yerr=ses,
                color=colors_ctx[j],
                marker=markers[j],
                linestyle=linestyles[j],
                lw=2.0,
                ms=6.5,
                capsize=3.5,
                label=f"{ctx:g}",
                zorder=3,
            )
            ax.text(
                x[-1] + 0.12,
                gains[-1],
                f"{gains[-1]:.4f}",
                va="center",
                ha="left",
                fontsize=9.3,
                color=colors_ctx[j],
                weight="bold",
            )
        ax.axhline(0, color=INK, lw=0.9)
        ax.set_xticks(x, [f"{v:g}" for v in levels], fontsize=10)
        ax.set_xlim(-0.22, len(levels) - 0.16)
        ax.set_xlabel(xlabel, fontsize=11, labelpad=6)
        ax.set_ylabel(ylabel, fontsize=10.5, labelpad=6)
        ax.set_title(title, loc="left", fontsize=12.5, weight="bold", color=INK, pad=18)
        ax.grid(axis="y", color="#DCE5EA", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if "Period" in title:
            ax.legend(
                title=legend_title,
                loc="center right",
                bbox_to_anchor=(0.985, 0.28),
                frameon=True,
                facecolor=PAPERWHITE,
                edgecolor=RULE,
                fontsize=8.8,
                title_fontsize=8.8,
            )
        else:
            ax.legend(
                title=legend_title,
                loc="lower right",
                frameon=True,
                facecolor=PAPERWHITE,
                edgecolor=RULE,
                fontsize=8.8,
                title_fontsize=8.8,
            )
        last_cells = {c["context"]: c for c in data["cells"] if c["value"] == levels[-1]}
        ctx0, ctx1 = data["contexts"]
        d0 = last_cells[ctx0]["within_context"]["delta"]
        d1 = last_cells[ctx1]["within_context"]["delta"]
        inter = data["interaction"]
        name = "delay" if "Period" in title else "retention"
        show = lambda v, fmt: format(v, fmt).replace("-", "−")
        lines = [
            f"n = {data['n']} shared public labels per cell",
            f"Endpoint change ({levels[0]:g} → {levels[-1]:g}):",
            f"  {name} {ctx0:g}: {show(d0[0], '.5g')} (SE {show(d0[1], '.4g')})",
            f"  {name} {ctx1:g}: {show(d1[0], '.5g')} (SE {show(d1[1], '.4g')})",
            f"Interaction: {show(inter[0], '.5g')} (SE {show(inter[1], '.4g')}) {unit}",
        ]
        ymin, ymax = ax.get_ylim()
        span = ymax - ymin
        ax.set_ylim(ymin - span * 0.02, ymax + span * 0.62)
        ax.text(
            0.02,
            0.985,
            "\n".join(lines),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.4,
            color=MUTED,
            linespacing=1.30,
            bbox=dict(facecolor=PAPERWHITE, edgecolor="none", alpha=0.92, pad=1.5),
        )
    fig.text(0.04, 0.955, "Exploratory two-factor sensitivity grids", fontsize=15, weight="bold", color=INK)
    fig.text(
        0.04,
        0.915,
        "Chosen after registered outcomes and reusing the 512 public labels · paired cell gains ±1 SE · positive favors the proposed rule",
        fontsize=9.4,
        color=MUTED,
    )
    fig.text(
        0.04,
        0.04,
        "Lines join evaluated settings only as a visual guide, not an interpolation law; no multiplicity correction and no independent replication.",
        fontsize=9.0,
        color=MUTED,
    )
    save_mpl(fig, FIG / "sensitivity.png")
    plt.close(fig)


def replication():
    plt = style_mpl()
    fig = plt.figure(figsize=(9.0, 6.3), dpi=210)
    fig.patch.set_facecolor(PAPERWHITE)
    n_labels = PUBLIC["studies"]["primary"]["phases"]["stress"]["n"]
    fig.text(
        0.04,
        0.955,
        f"Preregistered prospective replication · {n_labels} paired labels per study",
        fontsize=15,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.918,
        "Points: paired gains, whiskers ±1.96 paired SE; restored reuses stress labels; primary estimate is stress gain",
        fontsize=9.5,
        color=MUTED,
    )
    specs = [
        ("A · Study I · tempo forecasting", "Next-beat period error avoided (ms)", "primary", 0.62),
        ("B · Study II · harmonic inference", "Wrong-key chord fraction avoided", "second", 0.17),
    ]
    for title, unit, key, bottom in specs:
        study = PUBLIC["studies"][key]
        ax = fig.add_axes([0.15, bottom, 0.38, 0.195])
        phases = ["mechanism", "stress", "restored"]
        labels = ["Mechanism", "Stress (primary)", "Restored"]
        colors = [SLATE, BERRY, TEAL]
        for i, (phase, label, color) in enumerate(zip(phases, labels, colors)):
            item = study["phases"][phase]
            mean, se = item["gain"]
            ax.axhline(i, color="#E6EDF1", lw=7, zorder=0)
            ax.errorbar([mean], [i], xerr=1.96 * se, fmt="o", color=color, ecolor=color, capsize=4, lw=2.2, ms=7, zorder=3)
            pwin = item["priors"]["0.5"]["predictive"][0]
            extra = f" · P(win) {pwin:.3f}" if phase == "stress" else ""
            ax.text(
                1.035,
                i,
                f"{mean:.4g} (SE {se:.4g}) · {item['wins']} W / {item['ties']} T / {item['losses']} L{extra}",
                transform=ax.get_yaxis_transform(),
                va="center",
                ha="left",
                fontsize=9.0,
                color=INK,
            )
        ax.axvline(0, color=INK, lw=1.0)
        ax.set_yticks(range(len(phases)), labels, fontsize=10.5)
        ax.set_ylim(2.55, -0.55)
        vals = [study["phases"][p]["gain"][0] for p in phases]
        ses = [study["phases"][p]["gain"][1] for p in phases]
        low = min(v - 1.96 * se for v, se in zip(vals, ses))
        high = max(v + 1.96 * se for v, se in zip(vals, ses))
        ax.set_xlim(min(-0.06 * high, low * 1.35), high * 1.28)
        ax.set_title(title, loc="left", fontsize=12.0, weight="bold", color=INK, pad=10)
        ax.set_xlabel(unit, fontsize=10.0, labelpad=5)
        ax.tick_params(axis="both", length=0, labelsize=9.8)
        ax.grid(axis="x", color="#DCE5EA", lw=0.7)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        shift = study["shift"]
        rest = study["restoration"]
        fig.text(
            0.15,
            bottom - 0.10,
            f"Stress − mechanism: {format(shift[0], '+.4g').replace('-', '−')} (SE {shift[1]:.3g}) · Restoration − stress: {format(rest[0], '+.4g').replace('-', '−')} (SE {rest[1]:.3g}) · changed ties: {study['phases']['stress']['changed_ties']}",
            fontsize=8.8,
            color=MUTED,
        )
    save_mpl(fig, FIG / "replication.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Graphical abstract and design-flow schematic (PIL)
# ---------------------------------------------------------------------------

def _font(size, bold=False, mono=False):
    from PIL import ImageFont

    import matplotlib

    base = Path(matplotlib.get_data_path()) / "fonts/ttf"
    name = "DejaVuSansMono.ttf" if mono else ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    return ImageFont.truetype(str(base / name), size)


def _text(draw, xy, s, size, color=INK, bold=False, mono=False, anchor="la", width=None):
    while True:
        font = _font(size, bold, mono)
        if width is None or draw.textlength(s, font=font) <= width:
            break
        if size <= 10:
            raise ValueError(f"Text does not fit: {s}")
        size -= 1
    draw.text(xy, s, font=font, fill=color, anchor=anchor)


def _wrap(draw, s, size, width, bold=False, mono=False):
    font = _font(size, bold, mono)
    words = s.split()
    lines, current = [], ""
    for word in words:
        trial = (current + " " + word).strip()
        if draw.textlength(trial, font=font) <= width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _paragraph(draw, xy, s, size, width, color=INK, bold=False, line_gap=1.28):
    x, y = xy
    lines = _wrap(draw, s, size, width, bold=bold)
    for line in lines:
        _text(draw, (x, y), line, size, color, bold=bold, width=width)
        y += int(size * line_gap)
    return y


def _rounded(draw, box, radius, fill=None, outline=None, width=3):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _arrow(draw, start, end, color, width=5, head=14):
    import math as _m

    draw.line((start[0], start[1], end[0], end[1]), fill=color, width=width)
    ang = _m.atan2(end[1] - start[1], end[0] - start[0])
    p1 = (end[0] - head * _m.cos(ang - _m.pi / 6), end[1] - head * _m.sin(ang - _m.pi / 6))
    p2 = (end[0] - head * _m.cos(ang + _m.pi / 6), end[1] - head * _m.sin(ang + _m.pi / 6))
    draw.polygon([end, p1, p2], fill=color)


def _errorbar(draw, x0, x1, y, color, width=5, cap=8):
    draw.line((x0, y, x1, y), fill=color, width=width)
    if cap:
        draw.line((x0, y - cap, x0, y + cap), fill=color, width=width)
        draw.line((x1, y - cap, x1, y + cap), fill=color, width=width)


def design_flow():
    from PIL import Image, ImageDraw

    W, H = 1920, 1080
    im = Image.new("RGB", (W, H), PAPERWHITE)
    d = ImageDraw.Draw(im)
    d.rectangle((64, 46, 1856, 50), fill=BERRY)
    _text(d, (64, 78), "GNN  /  " + SPEC["series"].upper(), 27, BERRY, mono=True)
    _text(d, (1856, 78), "PAPER " + SPEC["id"] + "  ·  " + EDITION["version"], 27, INK, mono=True, anchor="ra")
    _text(d, (64, 128), "Design and evidence flow", 48, INK, bold=True)
    _text(d, (64, 188), "Four synthetic evidence layers plus a closed-loop comparison; no human performance data", 23, MUTED)

    n_seeds = len(PILOT["design"]["seeds"])
    n_voices = len(PILOT["design"]["voices"])
    n_perf = len(PILOT["episodes"])
    duet_fc = PILOT["summary_by_size"]["Duet"]["forecast_count_per_policy_performance"]
    quartet_fc = PILOT["summary_by_size"]["Quartet"]["forecast_count_per_policy_performance"]
    duet = PILOT["summary_by_size"]["Duet"]
    quartet = PILOT["summary_by_size"]["Quartet"]
    dev_n = PRIMARY["phases"]["development"]["summary"]["n"]
    mech_n = PRIMARY["phases"]["mechanism"]["summary"]["n"]
    stress_n = PRIMARY["phases"]["stress"]["summary"]["n"]
    val_n = VALID["primary"]["phases"]["mechanism"]["n"]
    pub_n = PUBLIC["studies"]["primary"]["phases"]["stress"]["n"]
    vi_m = VALID["primary"]["phases"]["mechanism"]["gain"][0]
    vi_s = VALID["primary"]["phases"]["stress"]["gain"][0]
    vii_m = VALID["second"]["phases"]["mechanism"]["gain"][0]
    vii_s = VALID["second"]["phases"]["stress"]["gain"][0]
    pi = PUBLIC["studies"]["primary"]["phases"]["stress"]["gain"]
    pii = PUBLIC["studies"]["second"]["phases"]["stress"]["gain"]
    held = GEN["phases"]["heldout"]
    gen_dev = GEN["phases"]["development"]["n"]
    gen_held = held["n"]
    gen_beats = GEN["spec"]["parameters"]["beats"]
    fixed_sp = held["scores"]["fixed_playback"]["mean"]
    del_sp = held["scores"]["delivery_control"]["mean"]
    em_sp = held["scores"]["emission_control"]["mean"]
    del_rec = held["recovery"]["delivery_control"]["mean"]
    em_rec = held["recovery"]["emission_control"]["mean"]

    cols = [
        (
            64, SLATE, "Original development control",
            [
                "Question: do switching filters and role cues improve forecasts?",
                f"{n_perf} matched performances: {n_seeds} seeds × {n_voices} ensemble sizes",
                f"{duet_fc} duet and {quartet_fc} quartet directed forecasts each",
                f"Leader probability with vs without cues: {dec(duet['mean_true_role_probability_with_cues'], 3)} vs {dec(duet['mean_true_role_probability_masked'], 3)} (duet); "
                f"{dec(quartet['mean_true_role_probability_with_cues'], 3)} vs {dec(quartet['mean_true_role_probability_masked'], 3)} (quartet)",
                f"Switching − symmetric: {dec(duet['median_paired_switching_minus_symmetric_ms'], 3, True)} ms (duet), "
                f"{dec(quartet['median_paired_switching_minus_symmetric_ms'], 3, True)} ms (quartet)",
            ],
        ),
        (
            520, INK, "Initial paired studies",
            [
                "Study I: delivery vs emission recency; next-beat period error (ms)",
                "Study II: cumulative vs adaptive key; wrong-key chord fraction",
                f"{dev_n} development, {mech_n} mechanism, {stress_n} stress worlds",
                "One paired difference per world; labels reused across settings",
            ],
        ),
        (
            976, TEAL, "Independent validation",
            [
                "Second generator and evaluator implementation",
                f"{val_n} fresh labels per study",
                "Mechanism and stress settings",
                f"Same directions: {dec(vi_m, 4)} / {dec(vi_s, 4)} ms; {dec(vii_m, 4)} / {dec(vii_s, 4)}",
            ],
        ),
        (
            1432, BERRY, "Preregistered replication",
            [
                "Protocol and scoring rules committed before labels",
                f"{pub_n} fresh labels per study",
                "Mechanism / stress / restored (one factor)",
                f"Stress gains: Study I {dec(pi[0], 4)} ms (SE {dec(pi[1], 5)}); Study II {dec(pii[0], 4)} (SE {dec(pii[1], 6)})",
            ],
        ),
    ]
    y0, y1 = 236, 672
    width = 424
    for idx, (x, color, head, items) in enumerate(cols):
        _rounded(d, (x, y0, x + width, y1), 22, fill=PAPERWHITE, outline=color, width=5 if idx == 3 else 3)
        d.rounded_rectangle((x, y0, x + width, y0 + 58), radius=20, fill=color)
        d.rectangle((x, y0 + 38, x + width, y0 + 58), fill=color)
        _text(d, (x + 20, y0 + 12), head, 24, PAPERWHITE, bold=True, width=width - 40)
        cy = y0 + 80
        for item in items:
            cy = _paragraph(d, (x + 20, cy), item, 20, width - 40, color=INK, line_gap=1.28) + 10
        if cy > y1 - 8:
            raise ValueError(f"Design-flow column overflows: {head} ({cy} > {y1})")
        if idx < 3:
            _arrow(d, (x + width + 6, (y0 + y1) // 2), (x + width + 28, (y0 + y1) // 2), color, width=5)
    by0, by1 = 716, 966
    _rounded(d, (64, by0, 940, by1), 20, fill=PAPERWHITE, outline=SLATE, width=3)
    _text(d, (88, by0 + 18), "Closed-loop generative validation", 26, SLATE, bold=True)
    _paragraph(
        d,
        (88, by0 + 62),
        f"{gen_beats} beats; fixed playback versus receipt-dated and emission-dated control; {gen_dev} development and {gen_held} held-out worlds. "
        f"Held-out spread {dec(fixed_sp, 3)} (fixed) vs {dec(del_sp, 3)} / {dec(em_sp, 3)} ms (receipt / emission); "
        f"recovery latency {dec(del_rec, 2)} / {dec(em_rec, 2)} beats. Small spread change; no point-forecast or recovery gain.",
        20,
        820,
        color=INK,
        line_gap=1.30,
    )
    _rounded(d, (1000, by0, 1856, by1), 20, fill=PAPERWHITE, outline=ORANGE, width=3)
    _text(d, (1024, by0 + 18), "Exploratory sensitivity (post hoc)", 26, ORANGE, bold=True)
    _paragraph(
        d,
        (1024, by0 + 62),
        f"Chosen after registered outcomes; reuses the {pub_n} public labels. Grids: cue loss × late delay, note error × retention; "
        "omission counts and recovery trade-off. Descriptive only; no independent replication and no multiplicity correction.",
        20,
        808,
        color=INK,
        line_gap=1.30,
    )
    _arrow(d, (276, y1 + 6), (276, by0 - 6), SLATE, width=4)
    _arrow(d, (1644, y1 + 6), (1644, by0 - 6), BERRY, width=4)
    _text(
        d,
        (64, 1018),
        "All simulations are synthetic; evidence files and generator commands are mapped in the Reproducibility chapter.",
        21,
        MUTED,
    )
    im.save(FIG / "design-flow.png")


def cover():
    from PIL import Image, ImageDraw

    W, H = 1920, 1230
    im = Image.new("RGB", (W, H), PAPERWHITE)
    d = ImageDraw.Draw(im)
    d.rectangle((64, 46, 1856, 51), fill=BERRY)
    _text(d, (64, 82), "GNN  /  " + SPEC["series"].upper(), 27, BERRY, mono=True)
    _text(d, (1856, 82), "PAPER " + SPEC["id"] + "  ·  " + EDITION["version"], 27, INK, mono=True, anchor="ra")
    _text(d, (64, 142), "Should a late cue be dated", 54, INK, bold=True)
    _text(d, (64, 210), "at emission or at arrival?", 54, INK, bold=True)
    _text(
        d,
        (64, 292),
        "Two preregistered synthetic studies on timing and tonal inference in changing ensembles",
        25,
        MUTED,
    )
    cx0, cy0, cx1, cy1 = 64, 350, 790, 1010
    _rounded(d, (cx0, cy0, cx1, cy1), 24, fill=PAPERWHITE, outline=BERRY, width=3)
    _text(d, (cx0 + 28, cy0 + 22), "The mechanism", 30, BERRY, bold=True)
    _text(d, (cx0 + 28, cy0 + 68), "Cue age: weight delivered reports by elapsed beats", 21, INK)
    tick_xs = [cx0 + 150 + k * 90 for k in range(7)]
    y_emit, y_deliv = cy0 + 162, cy0 + 264
    _text(d, (cx0 + 28, y_emit), "emission", 18, MUTED, anchor="lm")
    _text(d, (cx0 + 28, y_deliv), "delivery", 18, MUTED, anchor="lm")
    for k, x in enumerate(tick_xs):
        d.line((x, y_emit - 14, x, y_emit + 14), fill=SLATE_LIGHT, width=2)
        d.line((x, y_deliv - 14, x, y_deliv + 14), fill=SLATE_LIGHT, width=2)
        _text(d, (x, y_emit - 44), str(k + 1), 16, MUTED, mono=True, anchor="ma")
    ex = tick_xs[1]
    dx = tick_xs[4]
    mid_y = (y_emit + y_deliv) // 2
    d.ellipse((ex - 11, y_emit - 11, ex + 11, y_emit + 11), fill=BERRY)
    d.ellipse((dx - 11, y_deliv - 11, dx + 11, y_deliv + 11), fill=TEAL)
    d.line((ex, y_emit + 13, ex, mid_y), fill=SLATE_LIGHT, width=2)
    d.line((ex, mid_y, dx, mid_y), fill=SLATE_LIGHT, width=2)
    d.line((dx, mid_y, dx, y_deliv - 13), fill=SLATE_LIGHT, width=2)
    _text(d, ((ex + dx) // 2, mid_y - 28), "delay (beats)", 16, MUTED, anchor="ma")
    _text(d, (cx0 + 28, cy0 + 318), "emission recency: λ^(t − s)", 20, BERRY, bold=True)
    _text(d, (cx0 + 384, cy0 + 318), "delivery recency: λ^(t − d)", 20, SLATE, bold=True)
    d.line((cx0 + 28, cy0 + 358, cx1 - 28, cy0 + 358), fill=RULE, width=2)
    _text(d, (cx0 + 28, cy0 + 376), "Memory: discount older chord evidence", 21, INK)
    _text(d, (cx0 + 28, cy0 + 412), "cumulative (λ = 1) keeps old-key mass", 19, MUTED)
    _text(d, (cx0 + 28, cy0 + 442), "adaptive (λ < 1) lets the new key catch up", 19, MUTED)
    ax0, ay0, aw, ah = cx0 + 28, cy0 + 500, 666, 132
    _text(d, (ax0, ay0 - 28), "cumulative key score", 16, SLATE, bold=True)
    _text(d, (ax0 + aw, ay0 - 28), "adaptive key score", 16, BERRY, bold=True, anchor="ra")
    d.rectangle((ax0, ay0, ax0 + aw, ay0 + ah), outline=RULE, width=2)
    d.line((ax0, ay0 + ah, ax0 + aw, ay0 + ah), fill=RULE, width=2)
    pts_old, pts_new = [], []
    for k in range(23):
        frac = k / 22
        x = ax0 + 12 + frac * (aw - 24)
        new_e = 0.08 + (0.86 / (1 + math.exp(-12 * (frac - 0.5))))
        old_c = 0.08 + 0.70 * math.exp(-frac * 1.1)
        pts_old.append((x, ay0 + ah - 12 - old_c * (ah - 24)))
        pts_new.append((x, ay0 + ah - 12 - new_e * (ah - 24)))
    xmod = ax0 + 12 + 0.5 * (aw - 24)
    d.line((xmod, ay0 + 8, xmod, ay0 + ah - 8), fill=SLATE_LIGHT, width=2)
    _text(d, (xmod + 8, ay0 + 6), "modulation", 15, MUTED)
    d.line(pts_old, fill=SLATE, width=4)
    d.line(pts_new, fill=BERRY, width=4)

    rx0, rx1 = 840, 1856
    stress_i = PUBLIC["studies"]["primary"]["phases"]["stress"]["gain"]
    stress_ii = PUBLIC["studies"]["second"]["phases"]["stress"]["gain"]
    _text(d, (rx0, 350), "Primary stress gains", 32, INK, bold=True)
    _text(d, (rx0, 396), f"{PUBLIC['studies']['primary']['phases']['stress']['n']} paired synthetic worlds per study · whiskers ±1.96 paired SE", 19, MUTED)
    sy = 500
    _text(d, (rx0, 448), "Study I · next-beat period error avoided (ms)", 22, BERRY, bold=True)
    rows = [
        ("Mechanism", PUBLIC["studies"]["primary"]["phases"]["mechanism"]["gain"], SLATE),
        ("Stress (primary)", stress_i, BERRY),
    ]
    scale_x0, scale_x1 = rx0 + 196, rx1 - 270
    max_i = 1.0
    for j, (label, gain, color) in enumerate(rows):
        y = sy + j * 90
        _text(d, (rx0, y - 14), label, 21, INK)
        xv = scale_x0 + (gain[0] / max_i) * (scale_x1 - scale_x0)
        d.line((scale_x0, y, scale_x1, y), fill=RULE, width=2)
        _errorbar(d, xv - 1.96 * gain[1] / max_i * (scale_x1 - scale_x0), xv + 1.96 * gain[1] / max_i * (scale_x1 - scale_x0), y, color, width=4, cap=8)
        d.ellipse((xv - 11, y - 11, xv + 11, y + 11), fill=color)
        _text(d, (rx1, y - 18), f"{gain[0]:.4f} ms", 25, color, bold=True, anchor="ra")
        _text(d, (rx1, y + 16), f"SE {gain[1]:.5f}", 18, MUTED, anchor="ra")
    d.line((scale_x0, sy - 28, scale_x0, sy + 90 + 22), fill=INK, width=1)
    _text(d, (scale_x0, sy + 90 + 30), "0", 16, MUTED, anchor="ma")
    sy2 = 742
    _text(d, (rx0, 684), "Study II · wrong-key chord fraction avoided", 22, BERRY, bold=True)
    rows2 = [
        ("Mechanism", PUBLIC["studies"]["second"]["phases"]["mechanism"]["gain"], SLATE),
        ("Stress (primary)", stress_ii, BERRY),
    ]
    scale_x0b, scale_x1b = rx0 + 196, rx1 - 270
    max_ii = 0.30
    for j, (label, gain, color) in enumerate(rows2):
        y = sy2 + j * 90
        _text(d, (rx0, y - 14), label, 21, INK)
        xv = scale_x0b + (gain[0] / max_ii) * (scale_x1b - scale_x0b)
        d.line((scale_x0b, y, scale_x1b, y), fill=RULE, width=2)
        _errorbar(d, xv - 1.96 * gain[1] / max_ii * (scale_x1b - scale_x0b), xv + 1.96 * gain[1] / max_ii * (scale_x1b - scale_x0b), y, color, width=4, cap=8)
        d.ellipse((xv - 11, y - 11, xv + 11, y + 11), fill=color)
        _text(d, (rx1, y - 18), f"{gain[0]:.4f}", 25, color, bold=True, anchor="ra")
        _text(d, (rx1, y + 16), f"SE {gain[1]:.4g}", 18, MUTED, anchor="ra")
    d.line((scale_x0b, sy2 - 28, scale_x0b, sy2 + 90 + 22), fill=INK, width=1)
    _text(d, (scale_x0b, sy2 + 90 + 30), "0", 16, MUTED, anchor="ma")
    cards_y0, cards_y1 = 1016, 1176
    pub_i = PUBLIC["studies"]["primary"]["phases"]["stress"]
    pub_ii = PUBLIC["studies"]["second"]["phases"]["stress"]
    val_i = VALID["primary"]["phases"]["stress"]["gain"]
    val_ii = VALID["second"]["phases"]["stress"]["gain"]
    cards = [
        (
            64, 596,
            f"{pub_i['gain'][0]:.4f} ms",
            f"Period error avoided · stress · SE {pub_i['gain'][1]:.5g}",
            f"{pub_i['wins']} wins · {pub_i['losses']} losses · {pub_i['ties']} ties",
            f"Preregistered replication · {pub_i['n']} paired worlds",
        ),
        (
            646, 1178,
            f"{pub_ii['gain'][0]:.4f}",
            "Wrong-key fraction avoided · stress",
            f"SE {pub_ii['gain'][1]:.4g} · {pub_ii['wins']} W / {pub_ii['ties']} T / {pub_ii['losses']} L",
            f"Preregistered replication · {pub_ii['n']} paired worlds",
        ),
        (
            1228, 1856,
            f"{val_i[0]:.4f} ms / {val_ii[0]:.4g}",
            "Independent validation stress gains",
            f"SE {val_i[1]:.5g} / {val_ii[1]:.4g}",
            f"{VALID['primary']['phases']['stress']['n']} fresh paired labels per study",
        ),
    ]
    for x0, x1, big, sub, sub2, sub3 in cards:
        _rounded(d, (x0, cards_y0, x1, cards_y1), 18, fill=PAPERWHITE, outline=RULE, width=2)
        _text(d, (x0 + 20, cards_y0 + 10), big, 40, BERRY, bold=True, width=x1 - x0 - 40)
        _text(d, (x0 + 20, cards_y0 + 66), sub, 19, INK, width=x1 - x0 - 40)
        _text(d, (x0 + 20, cards_y0 + 94), sub2, 18, INK, width=x1 - x0 - 40)
        _text(d, (x0 + 20, cards_y0 + 122), sub3, 17, MUTED, width=x1 - x0 - 40)
    _text(
        d,
        (64, 1200),
        "Synthetic simulations only · no human performance data · source: evidence/public-summary.json, evidence/validation-summary.json",
        17,
        MUTED,
    )
    im.save(FIG / "cover.png")


# ---------------------------------------------------------------------------
# Registry, config and main
# ---------------------------------------------------------------------------

FIGURE_RE = re.compile(
    r"!\[(?P<caption>[^\]]*)\]\(figures/(?P<file>[^)]+)\)\{#(?P<label>fig:[\w-]+)[^}]*fig-alt=\"(?P<alt>[^\"]*)\"\}"
)


def build_registry():
    records = {}
    for path in sorted(PAPER.glob("0*.md")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if "(figures/" not in line:
                continue
            match = FIGURE_RE.search(line)
            if not match:
                raise ValueError(f"Malformed figure line in {path.name}: {line[:160]}")
            filename = match.group("file")
            if filename in records:
                raise ValueError(f"Duplicate figure record for {filename}")
            records[filename] = {
                "filename": filename,
                "caption": match.group("caption"),
                "label": match.group("label"),
                "metadata": {"alt_text": match.group("alt")},
                "generated_by": "scripts/illustrate.py",
            }
    missing = [f for f in EXPECTED if f not in records]
    extra = sorted(set(records) - set(EXPECTED))
    if missing or extra:
        raise ValueError((missing, extra))
    ordered = [records[f] for f in EXPECTED]
    (FIG / "figure_registry.json").write_text(
        json.dumps(
            {
                "schema_version": "template-infrastructure-figure-registry-v1",
                "figures": ordered,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def write_config():
    config = {
        "paper": {
            "title": EDITION["title"],
            "cover": {
                "image": "docs/manuscript/figures/cover.png",
                "alt": EDITION["alt"],
            },
            "frontmatter": [
                "00a_plate.md",
                "00b_plate.md",
                "00c_plate.md",
                "00d_plate.md",
            ],
        },
        "authors": [
            {
                "name": "Daniel Ari Friedman",
                "affiliation": "Active Inference Institute",
                "email": "daniel@activeinference.institute",
                "orcid": "0000-0001-6232-9096",
            }
        ],
        "publication": {"release_status": "published", "doi": EDITION["doi"]},
        "metadata": {"language": "en"},
        "manuscript_dir": "docs/manuscript",
        "rendering": {
            "section_breaks": False,
            "figure_height_fraction": 0.59,
            "front_matter_figure_height_fraction": 0.64,
            "cover_height_fraction": 0.51,
            "include_date": False,
        },
        "render": {
            "formats": {
                "pdf": True,
                "html": True,
                "slides": False,
                "docx": False,
                "epub": False,
            }
        },
    }
    import yaml

    (PAPER / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True, width=1000),
        encoding="utf-8",
    )


def main():
    FIG.mkdir(exist_ok=True, parents=True)
    plate_1_and_2(1)
    plate_1_and_2(2)
    plate_3()
    plate_4()
    panel_5()
    panel_6()
    panel_7()
    paired()
    sensitivity()
    replication()
    design_flow()
    cover()
    write_config()
    build_registry()
    out = ROOT / "output/figures"
    out.mkdir(exist_ok=True, parents=True)
    for f in FIG.iterdir():
        if f.suffix in (".png", ".json"):
            shutil.copyfile(f, out / f.name)


if __name__ == "__main__":
    main()
