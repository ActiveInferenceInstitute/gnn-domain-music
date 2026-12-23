"""Render polyphonic score comparisons without a sound font or network."""
from array import array
from bisect import bisect_right
from dataclasses import dataclass
from html import escape
from math import exp, sin, tau
from pathlib import Path, PurePosixPath
import sys
from urllib.parse import quote, urlsplit
import wave


@dataclass(frozen=True)
class Timeline:
    ppq: int
    ticks: tuple
    seconds: tuple
    rates: tuple

    @classmethod
    def from_score(cls, score):
        if score.ppq <= 0 or score.end < 0:
            raise ValueError("Invalid MIDI timeline")
        events = {0: 500000}
        for event in score.tempos:
            if not 0 <= event.tick <= score.end or event.us_per_quarter <= 0:
                raise ValueError("Invalid score tempo event")
            events[event.tick] = event.us_per_quarter
        ticks = tuple(sorted(events))
        rates = tuple(events[tick] / (1_000_000 * score.ppq) for tick in ticks)
        seconds = [0.0]
        for i in range(1, len(ticks)):
            seconds.append(seconds[-1] + (ticks[i] - ticks[i - 1]) * rates[i - 1])
        return cls(score.ppq, ticks, tuple(seconds), rates)

    def time(self, tick):
        if tick < 0:
            raise ValueError("MIDI ticks must be nonnegative")
        index = bisect_right(self.ticks, tick) - 1
        return self.seconds[index] + (tick - self.ticks[index]) * self.rates[index]


def tick_seconds(score, tick):
    return Timeline.from_score(score).time(tick)


def write_wav(path, score, rate=22050):
    """Preview all note events with a common piano-like timbre and gain."""
    if not 8000 <= rate <= 48000:
        raise ValueError("Preview rate must be between 8 and 48 kHz")
    timeline = Timeline.from_score(score)
    duration = timeline.time(score.end)
    if duration > 180 or len(score.notes) > 50000:
        raise ValueError("Preview requires an excerpt of at most 180 seconds and 50,000 notes")
    tail = round(rate * 0.16)
    frames = round(duration * rate) + tail
    stems = [array("f", [0.0]) * frames for _ in range(2)]
    work = 0

    for note in score.notes:
        if not (0 <= note.start < note.stop <= score.end and 0 <= note.pitch <= 127
                and 1 <= note.velocity <= 127):
            raise ValueError("Invalid score note")
        start = round(timeline.time(note.start) * rate)
        stop = round(timeline.time(note.stop) * rate)
        if stop <= start:
            continue
        # Beyond this point the decaying note is inaudible at 16-bit resolution.
        length = min(stop - start + tail, rate * 8)
        work += length
        if work > 50_000_000:
            raise ValueError("Preview exceeds the polyphony rendering budget")
        hz = 440 * 2 ** ((note.pitch - 69) / 12)
        angle = tau * hz / rate
        partials = [(ratio * angle, amount, exp(-decay / rate))
                    for ratio, amount, decay in ((1, 0.79, 1.6), (2.003, 0.19, 2.8),
                                                 (3.010, 0.09, 4.2), (4.022, 0.055, 10.0))
                    if hz * ratio < rate * 0.48]
        if not partials:
            continue
        amp = (note.velocity / 127) ** 1.25 * 0.24
        pan = max(-0.28, min(0.28, (note.pitch - 60) / 110))
        left, right = amp * (1 - pan), amp * (1 + pan)
        held = stop - start
        attack = max(1, round(rate * 0.004))
        for i in range(length):
            envelope = min(1.0, i / attack)
            if i >= held:
                envelope *= (1 - (i - held) / tail) ** 3
            harmonic = sum(level * sin(i * phase) * decay ** i for phase, level, decay in partials)
            sample = envelope * harmonic
            stems[0][start + i] += left * sample
            stems[1][start + i] += right * sample

    pcm = array("h")
    for stereo in zip(*stems, strict=True):
        # A fixed soft limiter keeps dense passages within range without
        # normalizing quiet/corrupted takes to a different reference gain.
        pcm.extend(round(32767 * value / (1 + abs(value))) for value in stereo)
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(str(path), "wb") as writer:
        writer.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        writer.writeframes(pcm.tobytes())


def local_url(value):
    path = PurePosixPath(str(value))
    if (path.is_absolute() or not path.parts or ".." in path.parts
            or "\\" in str(value) or urlsplit(str(value)).scheme):
        raise ValueError("Listening assets must have local relative paths")
    return quote(path.as_posix(), safe="/")


def write_listening_page(path, entries):
    """Write the portable comparison page; audio and MIDI stay beside it."""
    sections = []
    labels = (("original", "Original reference"), ("observed", "Before inference"),
              ("recovered", "After inference"))
    for index, entry in enumerate(entries, 1):
        title = escape(entry["title"])
        byline = escape(entry["attribution"])
        source = entry.get("source_url")
        if source:
            parsed = urlsplit(source)
            if parsed.scheme in ("http", "https") and parsed.hostname:
                byline += f' · <a href="{escape(source, quote=True)}">Score and source</a>'
        cards = []
        for kind, label in labels:
            variant = entry["variants"][kind]
            audio = local_url(variant["audio"])
            midi = local_url(variant["midi"])
            cards.append(f"""<div class="take">
<h3 id="take-{index}-{kind}">{label}</h3>
<audio controls preload="metadata" aria-labelledby="take-{index}-{kind}" src="{audio}"></audio>
<a href="{midi}" download aria-label="Download MIDI for {title} — {label}">Download MIDI</a>
</div>""")
        sections.append(f"""<section aria-labelledby="work-{index}">
<h2 id="work-{index}">{title}</h2><p>{byline}</p>
<div class="takes">{''.join(cards)}</div></section>""")
    html = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Public-domain MIDI recovery</title>
<style>
:root{color-scheme:light;--ink:#172741;--paper:#f8f6f1;--accent:#115768}
body{margin:0;color:var(--ink);background:var(--paper);font:1rem/1.6 system-ui,sans-serif}
main{max-width:75rem;margin:auto;padding:3rem clamp(1rem,5vw,4rem)}
header{max-width:54rem;margin-bottom:2rem}
h1,h2{font-family:Georgia,serif;line-height:1.15;margin:0 0 .5rem}
h1{font-size:clamp(2rem,6vw,4rem)} h2{font-size:clamp(1.5rem,3vw,2.4rem)}
h3{font-size:1rem;margin:0 0 .7rem} p{margin:.3rem 0 1rem}
section{border-top:1px solid #b8c3c7;padding:1.5rem 0}
.takes{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,17rem),1fr));gap:1rem}
.take{background:white;border:1px solid #d6dfde;border-radius:.85rem;padding:1rem}
audio{width:100%;display:block;margin:0 0 .7rem}
a{color:var(--accent);text-underline-offset:.2em} :focus-visible{outline:2px solid var(--accent);outline-offset:3px}
</style>
<main><header><h1>Public-domain MIDI recovery</h1>
<p>Compare the source excerpt, the incomplete evidence, and the RxInfer reconstruction. Each take includes editable MIDI and uses its own tempo map.</p>
</header>""" + "\n".join(sections) + """</main>
<script>
const takes = [...document.querySelectorAll("audio")];
takes.forEach(take => take.addEventListener("play", () => {
  takes.forEach(other => { if (take !== other) other.pause(); });
}));
</script></html>
"""
    Path(path).write_text(html, encoding="utf-8")
