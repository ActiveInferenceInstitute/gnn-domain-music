"""Render the registered historical figures and a release-specific sensitivity cover."""

import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vendor"), str(ROOT / "packages"), str(ROOT)]
from gnn_research import illustrate as panels


def cover(record):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, FuncFormatter
    from PIL import Image

    ink, teal, orange = "#102d42", "#006e69", "#ae4b16"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#bfced6",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 7), dpi=160)
    fig.subplots_adjust(left=0.095, right=0.96, top=0.71, bottom=0.245, wspace=0.32)
    fig.text(
        0.037,
        0.935,
        "GNN    /    " + record["category"].upper(),
        weight="bold",
        color=teal,
        size=13,
    )
    fig.text(0.957, 0.935, record["version"], ha="right", color=ink, size=13)
    fig.text(0.035, 0.835, record["heading"], size=24, weight="bold")
    if "studies" in record:
        for ax, key, short in zip(
            axes, ("primary", "second"), record["studies"], strict=True
        ):
            study = json.loads((ROOT / "exploratory" / (key + ".json")).read_bytes())
            ax.set_title(
                short, fontsize=16, loc="left", color=ink, weight="bold", pad=14
            )
            labels = study["levels"]
            for i, (value, color, marker) in enumerate(
                zip(study["contexts"], [teal, orange], ["o", "s"], strict=True)
            ):
                cells = [c for c in study["cells"] if c["context"] == value]
                assert [c["value"] for c in cells] == labels
                ax.errorbar(
                    [j + (-0.035 if i == 0 else 0.035) for j in range(len(cells))],
                    [c["gain"][0] for c in cells],
                    yerr=[c["gain"][1] for c in cells],
                    color=color,
                    marker=marker,
                    linestyle="-" if i == 0 else "--",
                    linewidth=2.2,
                    capsize=4,
                    markersize=7,
                    label=f"{value:g}",
                )
            ax.set_xticks(range(len(labels)), [f"{v:g}" for v in labels], fontsize=12)
            ax.set_xlabel(
                study["factor"].replace("_", " ").capitalize(), fontsize=13, labelpad=7
            )
            ax.set_ylabel("Gain", fontsize=13)
            ax.tick_params(axis="y", labelsize=12, length=0, pad=6)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3g}"))
            ax.grid(axis="y", color="#dbe4e8")
            ax.set_axisbelow(True)
            lo, hi = ax.get_ylim()
            if lo <= 0 <= hi:
                ax.axhline(0, color="#466177", lw=1)
            lg = ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.238),
                ncol=2,
                frameon=False,
                title=study["nuisance"].replace("_", " ").capitalize(),
                title_fontsize=12,
                fontsize=12,
            )
        note = "Exploratory comparisons    /    512 matched synthetic worlds per study    /    Bars show one standard error"
    else:
        data = json.loads((ROOT / "exploratory/margins.json").read_bytes())
        pairs = sorted(data.values(), key=lambda x: x["primary"]["study"])
        fig.subplots_adjust(
            left=0.136, right=0.965, top=0.715, bottom=0.20, wspace=0.41
        )
        for ax, key, title in zip(
            axes, ["primary", "second"], ["Study I", "Study II"], strict=True
        ):
            phase = record["phase"]
            vals = [d[key]["phases"][phase]["deletion"]["count"] for d in pairs]
            ax.set_title(title, loc="left", weight="bold", fontsize=15, pad=10)
            ax.barh(
                range(10),
                [v if v is not None else 512 for v in vals],
                color=[teal if v is not None else orange for v in vals],
                height=0.56,
            )
            for j, v in enumerate(vals):
                ax.text(
                    (v or 0) + 6 if v is not None else 513,
                    j,
                    str(v) if v is not None else "all",
                    va="center",
                    size=11,
                )
            ax.set_yticks(range(10), record["domains"], fontsize=11)
            ax.set_xticks([0, 128, 256, 384, 512])
            ax.set_xlim(0, 566)
            ax.tick_params(length=0, pad=5)
            ax.set_xlabel("Omitted pairs", fontsize=12)
            ax.grid(axis="x", color="#dbe4e8")
            ax.set_axisbelow(True)
            ax.invert_yaxis()
        note = "Smallest targeted omission that erases a lead    /    0 indicates a tie    /    all means every pair favors the same arm"
    fig.text(0.5, 0.025, note, size=12, ha="center", color="#455f70")
    fig.canvas.draw()
    im = Image.frombytes(
        "RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()
    ).convert("RGB")
    im.save(panels.FIG / "cover.png")
    plt.close(fig)


def main():
    import yaml

    record = json.loads((ROOT / "publication.json").read_bytes())
    panels.main()
    cover(record)
    shutil.copyfile(panels.FIG / "cover.png", ROOT / "output/figures/cover.png")
    p = panels.PAPER / "config.yaml"
    cfg = yaml.safe_load(p.read_text())
    cfg["publication"] = {"release_status": "published", "doi": record["doi"]}
    cfg["paper"]["cover"]["alt"] = record["alt"]
    assert cfg["paper"]["title"] == record["title"]
    p.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, width=1000))


if __name__ == "__main__":
    main()
