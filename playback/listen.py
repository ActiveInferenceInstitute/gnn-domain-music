"""Build an offline listening and evidence browser from an inference export."""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path

TRACKS = {
    "observed": ("Observed", "observed", None),
    "filtered": ("Filtered", "filtered_played", "filtered_modes"),
    "posterior": ("Posterior", "posterior_played", "marginal_modes"),
    "posterior_sample": ("Posterior sample", "sampled_states", None),
    "generated": ("Generated", "generated_states", None),
}


def file_reference(path, mime, embed, bound, expected_sha256):
    if (bound and not isinstance(expected_sha256, str)) or not path.is_file():
        return None
    if not bound and not embed:
        return path.name
    data = path.read_bytes()
    if bound and hashlib.sha256(data).hexdigest() != expected_sha256:
        return None
    if not embed:
        return path.name
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def listening_data(folder, embed):
    receipt = json.loads((folder / "inference.json").read_bytes())
    models = receipt["models"]
    bars_from_models = max((len(model["observed"]) for model in models.values()), default=0)
    # Earlier receipts omit clock metadata and used a fixed 108 BPM, 4/4 fixture.
    clock = receipt.get("clock", {})
    bars = clock.get("bars", bars_from_models)
    seconds_per_bar = clock.get("tempo_us_per_quarter", 555556) * clock.get("beats_per_bar", 4) / 1e6
    if type(bars) is not int or bars < 1 or not math.isfinite(seconds_per_bar) or seconds_per_bar <= 0:
        raise ValueError("Invalid listening timeline")
    tracks = {}
    bound = receipt.get("schema") == "gnn-domain-music/playable-v2"
    exports = receipt.get("exports", {})
    for key, (title, field, fallback) in TRACKS.items():
        export = exports.get(key, {})
        for suffix, mime in (("mp3", "audio/mpeg"), ("wav", "audio/wav")):
            audio = file_reference(
                folder / f"{key}.{suffix}", mime, embed, bound,
                export.get("audio_sha256", {}).get(suffix),
            )
            if audio is not None:
                break
        else:
            continue
        midi = file_reference(
            folder / f"{key}.mid", "audio/midi", embed, bound, export.get("midi_sha256"),
        )
        tracks[key] = {
            "title": title,
            "field": field,
            "fallback": fallback,
            "audio": audio,
            "midi": midi,
        }
    if not tracks:
        raise ValueError("No matching WAV or MP3 previews found. Render audio before building the listening page.")
    return {"models": models, "bars": bars, "secondsPerBar": seconds_per_bar, "tracks": tracks}


def write_page(folder, embed=False):
    data = listening_data(folder, embed)
    # Script elements are raw text, so neutralize markup before inserting JSON.
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    target = folder / "listen.html"
    target.write_text(PAGE.replace("@@MODEL_DATA@@", payload, 1), encoding="utf-8")
    return target


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Listen to the inference</title>
<style>
  :root {
    color-scheme: light;
    --ink: #102529;
    --forest: #14483d;
    --surface: #f6f3ec;
    --sand: #ebe6da;
    --line: #a6b5ac;
    --focus: #c5742d;
    background: var(--surface);
    color: var(--ink);
    font: 1rem/1.5 Georgia, serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; }
  main { width: min(100% - 2rem, 1040px); margin: auto; padding: 2.5rem 0 4rem; }
  header { text-align: center; margin-bottom: 2rem; }
  h1, h2, p { margin: 0; }
  h1 { font-size: clamp(2.5rem, 7vw, 4.75rem); line-height: 1.03; letter-spacing: -.045em; }
  header p { margin-top: .7rem; font-size: clamp(1rem, 3vw, 1.35rem); }
  button, a { touch-action: manipulation; }
  :focus-visible { outline: 3px solid var(--focus); outline-offset: 3px; }
  button { cursor: pointer; font: inherit; }
  .transport { background: var(--forest); color: var(--surface); border-radius: 1rem; padding: 1.4rem; }
  .versions { display: flex; flex-wrap: wrap; gap: .35rem; }
  .versions button {
    flex: 1 1 auto;
    border: 1px solid var(--surface);
    background: transparent;
    color: inherit;
    border-radius: .35rem;
    padding: .62rem 1rem;
    font-weight: bold;
  }
  .versions button[aria-pressed=true] { background: var(--surface); color: var(--forest); }
  .audio { display: flex; flex-wrap: wrap; align-items: center; gap: .75rem 1.4rem; margin-top: 1.2rem; }
  audio { flex: 1 1 16rem; min-width: 0; height: 48px; }
  .audio a { color: var(--surface); text-underline-offset: .2em; font-size: 1.05rem; }
  .audio-status { margin-top: .5rem; }
  .audio-status:empty { display: none; }
  .bar-map {
    display: flex;
    align-items: start;
    flex-wrap: wrap;
    gap: .6rem 1rem;
    background: var(--sand);
    border-radius: .8rem;
    margin: 1.1rem 0;
    padding: .9rem 1.3rem;
  }
  .bar-map strong { padding: .53rem .3rem .53rem 0; }
  .bars { flex: 1 1 16rem; display: flex; flex-wrap: wrap; gap: .32rem; }
  .bars button {
    background: var(--surface);
    color: var(--ink);
    border: 1px solid var(--forest);
    border-radius: .35rem;
    width: 2.25rem;
    min-height: 2.35rem;
    font: 600 .85rem system-ui, sans-serif;
  }
  .bars button[aria-current=true] { background: var(--forest); color: var(--surface); }
  .table-wrap { overflow: auto; border: 1px solid var(--forest); border-radius: .65rem; }
  table { border-collapse: collapse; width: 100%; text-align: left; }
  caption { text-align: left; background: var(--forest); color: var(--surface); padding: .6rem 1rem; font-size: 1.35rem; font-weight: bold; }
  thead { background: var(--sand); }
  th, td { padding: .65rem .85rem; border-bottom: 1px solid var(--line); }
  tbody tr:last-child > * { border-bottom: 0; }
  .missing { color: #6b513b; }
  .notes { margin-top: 1rem; font: .88rem/1.55 system-ui, sans-serif; color: #435b58; }
  @media (max-width: 42rem) {
    main { padding-top: 1.5rem; }
    .transport { padding: .85rem; }
    .bar-map { padding: .6rem .85rem; }
    th, td { padding: .48rem .5rem; }
  }
</style>
</head>
<body>
<main>
<header>
  <h1>Listen to the inference</h1>
  <p>Compare the supplied cues with performances rendered from the model.</p>
</header>
<section class="transport" aria-label="Performance playback">
  <div class="versions" id="versions" role="group" aria-label="Choose a performance"></div>
  <div class="audio">
    <audio id="audio" controls preload="metadata" aria-label="Selected performance"></audio>
    <a id="midi" download hidden>Download MIDI</a>
  </div>
  <p id="status" class="audio-status" role="status"></p>
</section>
<nav class="bar-map" aria-label="Seek by bar">
  <strong id="bar-label">Bar 1</strong>
  <div class="bars" id="bars"></div>
</nav>
<div class="table-wrap">
  <table>
    <caption id="bar-caption">Bar 1</caption>
    <thead><tr><th scope="col">Model</th><th scope="col">Cue</th><th scope="col">Rendered state</th><th scope="col">Top posterior state</th></tr></thead>
    <tbody id="evidence"></tbody>
  </table>
</div>
<p class="notes">The last column shows the most probable state using all supplied cues, regardless of which performance is playing. A missing cue is a bar without a supplied label.</p>
<noscript>Enable JavaScript to use the listening controls and see the evidence.</noscript>
</main>
<script id="model-data" type="application/json">@@MODEL_DATA@@</script>
<script>
"use strict";
const data = JSON.parse(document.querySelector("#model-data").textContent);
const audio = document.querySelector("#audio");
const midi = document.querySelector("#midi");
const status = document.querySelector("#status");
const evidence = document.querySelector("#evidence");
const versionButtons = {};
const barButtons = [];
let version;
let bar = 0;
let pending = null;

function showEvidence(index) {
  bar = index;
  document.querySelector("#bar-label").textContent = "Bar " + (bar + 1);
  document.querySelector("#bar-caption").textContent = "Bar " + (bar + 1);
  barButtons.forEach((button, i) => {
    button.setAttribute("aria-current", String(i === bar));
  });
  evidence.replaceChildren(...Object.entries(data.models).map(([name, model]) => {
    const cue = model.observed?.[bar];
    const track = data.tracks[version];
    const rendered = (model[track.field] ?? model[track.fallback])?.[bar];
    const mode = model.marginal_modes?.[bar];
    const probability = model.posterior?.[bar]?.[model.labels?.indexOf(mode)];
    const posterior = mode == null ? "Unavailable" : mode + (
      Number.isFinite(probability) ? " · " + (probability * 100).toFixed(1) + "%" : ""
    );
    const row = document.createElement("tr");
    const heading = row.appendChild(document.createElement("th"));
    heading.scope = "row";
    heading.textContent = name.charAt(0).toUpperCase() + name.slice(1);
    [cue ?? "Missing", rendered ?? (version === "observed" ? "Silent" : "Unavailable"), posterior]
      .forEach((value, i) => {
        const cell = row.insertCell();
        cell.textContent = value;
        if (i === 0 && cue == null) cell.className = "missing";
      });
    return row;
  }));
}

function chooseVersion(key) {
  if (key === version) return;
  pending = pending ?? {time: audio.currentTime, resume: !audio.paused && !audio.ended};
  version = key;
  const track = data.tracks[key];
  Object.entries(versionButtons).forEach(([value, button]) =>
    button.setAttribute("aria-pressed", String(value === version))
  );
  midi.hidden = !track.midi;
  if (track.midi) {
    midi.href = track.midi;
    midi.download = version + ".mid";
  } else {
    midi.removeAttribute("href");
  }
  status.textContent = "";
  audio.setAttribute("aria-label", track.title + " performance");
  audio.src = track.audio;
  showEvidence(bar);
}

Object.entries(data.tracks).forEach(([key, track]) => {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = track.title;
  button.addEventListener("click", () => chooseVersion(key));
  versionButtons[key] = document.querySelector("#versions").appendChild(button);
});

for (let i = 0; i < data.bars; i++) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = String(i + 1);
  button.setAttribute("aria-label", "Seek to bar " + (i + 1));
  button.addEventListener("click", () => {
    const target = i * data.secondsPerBar;
    if (pending) pending.time = target;
    else audio.currentTime = target;
    showEvidence(i);
  });
  barButtons.push(document.querySelector("#bars").appendChild(button));
}

audio.addEventListener("loadedmetadata", () => {
  if (!pending) return;
  const {time, resume} = pending;
  pending = null;
  audio.currentTime = Number.isFinite(audio.duration) ? Math.min(time, audio.duration) : time;
  if (resume) audio.play().catch(() => { status.textContent = "Press play to resume."; });
});
audio.addEventListener("timeupdate", () => {
  if (pending) return;
  const next = Math.min(data.bars - 1, Math.floor((audio.currentTime + 0.00001) / data.secondsPerBar));
  if (next !== bar) showEvidence(next);
});
audio.addEventListener("error", () => {
  status.textContent = "This audio preview could not be loaded.";
});
chooseVersion(data.tracks.posterior ? "posterior" : Object.keys(data.tracks)[0]);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory with inference.json and audio exports")
    parser.add_argument("--embed", action="store_true", help="embed audio and MIDI in the HTML for sharing")
    args = parser.parse_args()
    print(write_page(args.directory, args.embed))
