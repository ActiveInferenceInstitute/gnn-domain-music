"""Build the cover, registered study figures and reading order from one measurement record."""

import json
import math
import shutil
from pathlib import Path

import matplotlib
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "docs/manuscript"
P = json.loads((ROOT / "evidence/pilot.json").read_text())
SPEC = json.loads((ROOT / "scripts/edition.json").read_text())
ID = SPEC["id"]
FIG = PAPER / "figures"
FONTS = Path(matplotlib.get_data_path()) / "fonts/ttf"
INK, MUTED, RULE, PAPERWHITE = "#0D2542", "#465D70", "#CCD7DE", "#FFFFFF"
ACCENT, LIGHT = SPEC["color"], SPEC["color"]
BOLD = "DejaVuSans-Bold.ttf"
REGULAR = "DejaVuSans.ttf"
MONO = "DejaVuSansMono.ttf"


def face(size, name=REGULAR):
    return ImageFont.truetype(str(FONTS / name), size)


def text(d, xy, s, size, color=INK, name=REGULAR, anchor="lm", width=1300):
    while d.textlength(s, font=face(size, name)) > width and size > 18:
        size -= 1
    if d.textlength(s, font=face(size, name)) > width:
        raise ValueError(f"Text too long for figure: {s}")
    d.text(xy, s, font=face(size, name), fill=color, anchor=anchor)


def dot(d, x, y, r, c):
    d.ellipse((x - r, y - r, x + r, y + r), fill=c)


def cover():
    """Draw the topology of the experimental setup. Positions are schematic."""
    im = Image.new("RGB", (1800, 1190), PAPERWHITE)
    d = ImageDraw.Draw(im)
    dark, deep = INK, "#ABBCC6"

    def line(x, y, u, v, fill=deep, w=5):
        d.line((x, y, u, v), fill=fill, width=w)

    def point(x, y, r=23, c=LIGHT):
        dot(d, x, y, r + 8, PAPERWHITE)
        dot(d, x, y, r, c)

    def orbit(x, y, r, t):
        return x + r * math.cos(t), y + r * math.sin(t)

    for i in range(29):
        for j in range(14):
            dot(d, 88 + 58 * i, 172 + 58 * j, 2.5, "#DDE6EC")
    text(d, (84, 84), SPEC["series"].upper(), 32, dark, MONO)
    text(d, (1715, 84), "GNN   /   " + ID, 33, LIGHT, MONO, "rm")
    if ID in ("H", "B", "02", "08", "10", "03"):
        groups = {
            "H": [1, 2, 10],
            "B": [10, 10, 1],
            "02": [2, 3, 3],
            "03": [2, 6, 8],
            "08": [1, 1, 1],
            "10": [2, 4, 3, 3],
        }[ID]
        cols = [
            [
                (
                    260 + k * 1280 / (len(groups) - 1),
                    549 + (j - (n - 1) / 2) * min(212, 675 / max(1, n - 1)),
                )
                for j in range(n)
            ]
            for k, n in enumerate(groups)
        ]
        if ID == "08":
            cols = [
                [(x, 560 + (i - 1) * 275) for i in range(3)] for x in (335, 900, 1465)
            ]
            for i in range(3):
                for a, b in ([(0, 1), (1, 2)], [(1, 0), (1, 2)], [(0, 1), (2, 1)])[i]:
                    x, y = cols[a][i]
                    u, v = cols[b][i]
                    sgn = 1 if u > x else -1
                    line(x, y, u, v, LIGHT, 7)
                    d.polygon(
                        (
                            (u - 86 * sgn, v),
                            (u - 123 * sgn, v - 22),
                            (u - 123 * sgn, v + 22),
                        ),
                        fill=LIGHT,
                    )
        else:
            for k, (a, b) in enumerate(zip(cols, cols[1:])):
                for i, (x, y) in enumerate(a):
                    for j, (u, v) in enumerate(b):
                        if (
                            i == j % len(a)
                            or len(b) == 1
                            or (ID in ("10", "02", "03") and (j + i) % 3 == 1)
                        ):
                            line(x, y, u, v, LIGHT if i == 0 else "#7794A8", 6)
        for k, col in enumerate(cols):
            for i, (x, y) in enumerate(col):
                point(x, y, 56 if len(col) < 5 else 24, LIGHT if k == 1 else dark)
    elif ID in ("01", "07"):
        count = 12 if ID == "01" else 24
        for j, x in enumerate(([380, 1420] if ID == "01" else [320, 900, 1480])):
            for r in (105, 149, 193):
                d.ellipse((x - r, 552 - r, x + r, 552 + r), outline=deep, width=5)
            point(x, 552, 70, dark)
        for i in range(count):
            a = i * math.tau / count
            x, y = 900 + 728 * math.cos(a), 550 + 349 * math.sin(a)
            u = [380, 1420] if ID == "01" else [320, 900, 1480]
            line(x, y, min(u, key=lambda v: abs(v - x)), 552, deep, 4)
            point(x, y, 20 if count > 12 else 30, LIGHT)
    elif ID == "04":
        for i in range(4):
            for t in range(32):
                x, y = (
                    150
                    + t * 48
                    + 13 * math.sin(t * 0.6 + i) * math.exp(-abs(16 - t) / 8),
                    260 + 182 * i,
                )
                line(
                    x,
                    y - 40,
                    x,
                    y + 40,
                    LIGHT if (i == 0) == (t < 16) else "#89A4B8",
                    7,
                )
                if t % 4 == 0:
                    point(x, y, 17, dark)
        line(900, 170, 900, 904, LIGHT, 4)
    elif ID == "05":
        for i in range(4):
            x = 303 + i * 396
            if i < 3:
                line(x, 417, x + 396, 417, LIGHT, 14)
                line(x, 684, x + 396, 684, dark, 5)
            d.rounded_rectangle(
                (x - 119, 322, x + 119, 771), 28, fill=PAPERWHITE, outline=LIGHT, width=6
            )
            for k in range(12):
                dot(d, x - 57 + (k % 3) * 57, 408 + (k // 3) * 92, 20, dark)
    elif ID == "06":
        for k in range(6):
            x = 238 + 264 * k
            line(x, 223, x, 868, deep, 4)
        for k in range(3):
            pts = [
                (
                    238 + 264 * j,
                    840 - 610 * math.exp(-j * [0.8, 0.20, 0.055][k]) + k * 23,
                )
                for j in range(6)
            ]
            d.line(pts, fill=(LIGHT, dark, "#7A9EB8")[k], width=9)
            for x, y in pts:
                point(x, y, 19, (LIGHT, dark, "#7A9EB8")[k])
    elif ID == "09":
        for color, path in (
            (LIGHT, [(157, 290), (650, 290), (1140, 780), (1620, 780)]),
            (dark, [(157, 780), (650, 780), (1140, 290), (1620, 290)]),
        ):
            d.line(path, fill=color, width=30, joint="curve")
            for x, y in path:
                point(x, y, 30, color)
        point(895, 535, 72, dark)
        dot(d, 895, 535, 44, INK)
        dot(d, 895, 535, 27, LIGHT)
    line(85, 961, 1715, 961, deep, 3)
    text(d, (86, 1050), P["short"], 60, dark, BOLD, width=1620)
    text(d, (88, 1127), SPEC["motif"], 31, LIGHT, MONO, width=1620)
    im.save(FIG / "cover.png")


def fmt(v):
    return format(v, ".5g").replace("-", "−")


def panel(p, k):
    """Use a real zero baseline, mark every scale division and label individual values."""
    vals, names = p["values"], p["labels"]
    if (
        len(names) != len(vals)
        or not 1 <= len(vals) <= 10
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in vals)
    ):
        raise ValueError("Expected finite values with one label per measurement")
    extra = k >= 5
    w, h = 1800, (790 + 53 * max(0, len(vals) - 4)) if extra else 1450
    im = Image.new("RGB", (w, h), PAPERWHITE)
    d = ImageDraw.Draw(im)
    d.line((66, 15, w - 66, 15), fill=ACCENT, width=6)
    if extra:
        text(d, (62, 72), p["title"], 48, INK, BOLD, width=1350)
        text(d, (1735, 72), "FOLLOW-UP" if k == 5 else "CONTRAST" if k == 6 else "HELD OUT", 31, ACCENT, MONO, "rm", 265)
        text(d, (62, 143), str(p["unit"]), 37, ACCENT, REGULAR, width=1640)
    else:
        text(d, (76, 90), P["short"].upper(), 36, ACCENT, BOLD, width=1270)
        text(d, (1720, 90), f"{k:02d}   /   04", 33, INK, MONO, "rm")
        text(d, (76, 200), p["unit"], 58, INK, BOLD, width=1630)
    lo, hi = min(0, min(vals)), max(0, max(vals))
    if (
        p["unit"].lower()
        in (
            "fraction",
            "probability",
            "fraction of claims",
            "share of units",
            "fraction of fast sources",
            "p(x = 1)",
        )
        and lo >= 0
        and hi <= 1
    ):
        hi = 1.0
    if lo == hi:
        hi = 1
    raw = (hi - lo) / 4
    decade = 10 ** math.floor(math.log10(raw))
    unit = next(i * decade for i in [1, 2, 2.5, 5, 10] if i * decade >= raw)
    if all(type(v) is int for v in vals):
        unit = max(1, math.ceil(unit))
    start, stop = math.floor(lo / unit), math.ceil(hi / unit)

    def loc(v):
        return 524 + 914 * (v / unit - start) / (stop - start)

    top = 211 if extra else 300
    base = h - 127 if extra else 1024
    gap = (base - top) / len(vals)
    for j in range(start, stop + 1):
        x = loc(j * unit)
        d.line((x, top - 4, x, base + 10), fill=RULE if j else INK, width=3 if j else 4)
        text(
            d,
            (x, base + 56),
            fmt(j * unit),
            31 if extra else 34,
            MUTED,
            MONO,
            "mm",
            154,
        )
    for i, (name, v) in enumerate(zip(names, vals)):
        y = top + gap * (i + 0.5)
        text(d, (65, y), name, 39 if extra else 43, INK, REGULAR, width=420)
        a, b = sorted([loc(0), loc(v)])
        ht = min(33, gap * 0.23)
        col = ACCENT if v >= 0 else "#B34021"
        if k == 6:
            d.line((a, y, b, y), fill=col, width=8)
            dot(d, loc(v), y, 17, col)
            dot(d, loc(v), y, 7, PAPERWHITE)
        elif v:
            d.rectangle((a, y - ht, b, y + ht), fill=col)
        else:
            dot(d, loc(0), y, min(11, ht), INK)
        text(d, (1730, y), fmt(v), 42, INK, MONO, "rm", 248)
    if not extra:
        d.line((76, 1140, 1723, 1140), fill=RULE, width=3)
        text(d, (76, 1206), "INTERPRETATION", 30, ACCENT, BOLD)
        note = SPEC["interpretation"][k - 1]
        lines = [""]
        for word in note.split():
            trial = (lines[-1] + " " + word).strip()
            if d.textlength(trial, font=face(38)) > 1630:
                lines.append(word)
            else:
                lines[-1] = trial
        if len(lines) > 3:
            raise ValueError(note)
        for j, ln in enumerate(lines):
            text(d, (76, 1276 + j * 53), ln, 38, INK, width=1640)
    im.save(FIG / f"panel-{k}.png")


def main():
    FIG.mkdir(exist_ok=True, parents=True)
    assert len(P["panels"]) == 4
    cover()
    roster = []
    records = []
    supplement = json.loads((ROOT / "evidence/robustness.json").read_text())
    contrast = json.loads((ROOT / "evidence/extension.json").read_text())["plot"]
    from .publication import comparison
    held = comparison(json.loads((ROOT / "evidence/generative.json").read_bytes()))
    for i, p in enumerate(P["panels"] + [supplement["panel"], contrast, held], 1):
        panel(p, i)
        label = f"fig:panel{i}"
        path = f"panel-{i}.png"
        alt = (
            str(p["unit"])
            + ". "
            + ", ".join(f"{n} {fmt(v)}" for n, v in zip(p["labels"], p["values"]))
            + "."
        )
        alt = alt.replace('"', "'")
        caption = p["caption"].strip().replace("\n", " ")
        md = f'# {p["title"]}\n\n![{caption}](figures/{path}){{#{label} width=100% fig-alt="{alt}"}}\n'
        name = f"00{chr(i + 96)}_plate.md"
        if i < 5:
            roster.append(name)
            (PAPER / name).write_text(md)
        else:
            chapter = PAPER / ("03_results.md" if i < 7 else "05_reproducibility.md")
            src = chapter.read_text()
            image = md.splitlines()[-1].replace("width=100%", "width=94%")
            tag = f"(figures/{path})"
            if tag in src:
                original = next(x for x in src.splitlines() if tag in x)
                src = src.replace(original, image)
            else:
                src = src.rstrip() + "\n\n" + image + "\n"
            chapter.write_text(src)
        records.append(
            dict(
                filename=path,
                caption=caption,
                label=label,
                metadata={"alt_text": alt},
                generated_by="scripts/illustrate.py",
            )
        )
    config = {
        "paper": {
            "title": SPEC.get("paper_title", P["title"]),
            "cover": {
                "image": "docs/manuscript/figures/cover.png",
                "alt": SPEC["motif"],
            },
            "frontmatter": roster,
        },
        "authors": [
            {
                "name": "Daniel Ari Friedman",
                "affiliation": "Active Inference Institute",
                "email": "daniel@activeinference.institute",
                "orcid": "0000-0001-6232-9096",
            }
        ],
        "publication": {"release_status": "unreleased", "doi_status": json.loads((PAPER / "reservation.json").read_bytes())["doi"] + " (reserved)"},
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
    (PAPER / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True, width=160)
    )
    if (ROOT / "domain.json").exists():
        from .paired_plot import draw
        draw(ROOT)
        tag = next(line for line in (PAPER/"04_discussion.md").read_text().splitlines() if "(figures/paired.png)" in line)
        records.append(dict(filename="paired.png", caption=tag.split("](")[0][2:],
                            label="fig:paired", metadata={"alt_text":tag.split('fig-alt="')[1].split('"')[0]},
                            generated_by="scripts/illustrate.py"))
    (FIG / "figure_registry.json").write_text(
        json.dumps(
            {
                "schema_version": "template-infrastructure-figure-registry-v1",
                "figures": records,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    out = ROOT / "output/figures"
    out.mkdir(exist_ok=True, parents=True)
    for f in FIG.iterdir():
        if f.suffix in (".png", ".json"):
            shutil.copyfile(f, out / f.name)


if __name__ == "__main__":
    main()
