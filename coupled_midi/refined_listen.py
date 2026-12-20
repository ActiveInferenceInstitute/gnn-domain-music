"""Build an offline comparison page for aligned public-domain MIDI excerpts."""

from html import escape
from pathlib import Path
from urllib.parse import urlsplit

from real_midi.audition import local_url


TAKES = (
    ("original", "Reference"),
    ("observed", "Degraded input"),
    ("baseline", "Independent baseline"),
    ("coupled", "Published coupled"),
    ("refined", "Refined reconstruction"),
)


def source_link(url):
    if not url:
        return ""
    try:
        source = urlsplit(url)
        if source.scheme in ("http", "https") and source.hostname:
            return f' · <a href="{escape(url, quote=True)}">Score and source</a>'
    except ValueError:
        return ""
    return ""


def write_page(path, entries):
    """Write a comparison page with local audio and editable MIDI for each take."""
    sections = []
    for index, entry in enumerate(entries, 1):
        title = escape(entry["title"])
        attribution = escape(entry["attribution"])
        link = source_link(entry.get("source_url"))
        summary = entry.get("summary")
        evidence = f'<p class="summary">{escape(summary)}</p>' if summary else ""
        cards = []
        for key, label in TAKES:
            take = entry["variants"][key]
            audio = local_url(take["audio"])
            midi = local_url(take["midi"])
            heading = f"take-{index}-{key}"
            cards.append(f"""<div class="take" data-take="{key}">
<h3 id="{heading}">{label}</h3>
<audio controls preload="metadata" aria-labelledby="work-{index} {heading}" src="{audio}"></audio>
<a href="{midi}" download aria-label="Download MIDI for {title} · {label}">Download MIDI</a>
</div>""")
        sections.append(f"""<section aria-labelledby="work-{index}">
<h2 id="work-{index}">{title}</h2>
<p class="credit">{attribution}{link}</p>
{evidence}
<div class="takes">{''.join(cards)}</div>
</section>""")

    page = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Held-out MIDI recovery</title>
<style>
:root { color-scheme: light; --ink: #182722; --paper: #f5f4ed; --accent: #135348; }
* { box-sizing: border-box; }
body { margin: 0; color: var(--ink); background: var(--paper); font: 1rem/1.55 system-ui,sans-serif; }
main { max-width: 78rem; margin: auto; padding: clamp(1.2rem, 5vw, 4rem); }
header { max-width: 43rem; margin-bottom: 2.4rem; }
h1,h2 { font-family: Georgia,serif; line-height: 1.13; margin: 0 0 .45rem; overflow-wrap: anywhere; }
h1 { font-size: clamp(2.25rem, 6vw, 4.1rem); }
h2 { font-size: clamp(1.4rem, 3vw, 2.25rem); }
h3 { margin: 0 0 .8rem; font-size: 1rem; }
p { margin: .35rem 0 .9rem; }
section { border-top: 1px solid #b9c6be; padding: 1.6rem 0 2rem; }
.credit { color: #42534c; }
.summary { color: #314940; max-width: 66rem; }
.takes { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: .85rem; }
.take { min-width: 0; border: 1px solid #c3cdc6; border-radius: .6rem; padding: .85rem; background: #fff; }
.take[data-take="refined"] { background: #e6f1e9; border-color: #789984; }
a { color: var(--accent); text-underline-offset: .2em; }
audio { width: 100%; display: block; margin-bottom: .6rem; }
:focus-visible { outline: 3px solid #176958; outline-offset: 3px; }
@media (min-width: 62rem) { .takes { grid-template-columns: repeat(5,minmax(0,1fr)); } }
@media (max-width: 36rem) { .takes { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<main>
<header>
<h1>Refining note and tempo recovery</h1>
<p>Hear five versions of each excerpt. All three models received the same incomplete MIDI. Each version plays at its own tempo and includes an editable MIDI file.</p>
</header>
""" + "\n".join(sections) + """
</main>
<script>
const players = [...document.querySelectorAll("audio")];
players.forEach(player => player.addEventListener("play", () => {
  players.forEach(other => { if (other !== player) other.pause(); });
}));
</script>
</body>
</html>
"""
    Path(path).write_text(page, encoding="utf-8")
