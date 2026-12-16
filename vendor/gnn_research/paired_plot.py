"""Two independently scaled, within-world comparison plots for a domain paper."""

import json
from pathlib import Path
from .runtime import project_root


def draw(root):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from PIL import Image

    fig = Figure(figsize=(9.2, 5.6), dpi=220, facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 1)
    fig.subplots_adjust(left=0.235, right=0.805, top=0.88, bottom=0.085, hspace=0.90)
    for i, (key, ax) in enumerate(zip(("primary", "second"), axes)):
        spec = json.loads((root / "studies" / key / "design.json").read_bytes())
        data = json.loads((root / "evidence" / (key + ".json")).read_bytes())
        summaries = [data["phases"][n]["summary"] for n in ("mechanism", "stress")]
        direction = 1 if spec["direction"] == "max" else -1
        values = [direction * s["delta"] for s in summaries]
        replication = json.loads((root / "evidence" / f"validation-{key}.json").read_bytes())
        held = [replication["phases"][n]["summary"]["gain"] for n in ("mechanism","stress")]
        values = [values[0],held[0][0],values[1],held[1][0]]
        summaries = [summaries[0],dict(se=held[0][1]),summaries[1],dict(se=held[1][1])]
        bound = max(abs(v) + 2 * r["se"] for v, r in zip(values, summaries)) or 1
        ax.axvline(0, color="#607789", lw=1)
        ax.set_xlim(-1.12 * bound, 1.12 * bound)
        ax.set_ylim(3.55, -0.55)
        ax.set_yticks(range(4), ["Mechanism · 128", "Replication · 512", "Stress · 128", "Replication · 512"])
        ax.tick_params(axis="both", length=0, labelsize=9.6, labelcolor="#243b50", pad=6)
        ax.ticklabel_format(style="plain", axis="x", useOffset=False)
        ax.locator_params(axis="x", nbins=5)
        ax.set_title(
            ("A   " if i == 0 else "B   ") + spec["name"],
            loc="left",
            fontsize=11.5,
            color="#142d48",
            fontweight="bold",
            pad=11,
        )
        for j, (v, r) in enumerate(zip(values, summaries)):
            c = ["#53677e", "#006958", "#53677e", "#9c451e"][j]
            ax.errorbar(v, j, xerr=1.96 * r["se"], color=c, fmt=("o" if j%2 else "s"), capsize=4, lw=2, ms=6)
            ax.text(
                1.16 * bound,
                j,
                "0" if v == 0 else format(v, "+.3g"),
                color=c,
                va="center",
                ha="left",
                fontsize=10,
                clip_on=False,
            )
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.5, color="#d4e0e5")
    path = root / "docs/manuscript/figures/paired.png"
    fig.savefig(path, facecolor="white")
    with Image.open(path) as im:
        im.convert("RGB").save(path)


if __name__ == "__main__":
    draw(project_root())
