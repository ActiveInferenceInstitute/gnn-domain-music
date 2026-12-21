"""Write a portable, score-synchronized viewer for tempo-model matrices."""

import json
import math
from pathlib import Path
from urllib.parse import urlsplit

from real_midi.audition import local_url
from coupled_midi import score_matrix_view


TAKES = {
    "original": "Reference",
    "observed": "Degraded input",
    "coupled": "Published coupled model",
    "capped": "Previous capped model",
    "gate": "Metrical gate",
    "recovery": "Tempo recovery",
    "anchor": "Anchor-cell recovery",
    "plateau": "Intermediate-tempo recovery",
    "return": "Return-tempo recovery",
    "timing": "Return timing",
    "phase": "Score-phase timing",
    "bar": "Bar-phase timing",
    "cycle": "Two-bar timing",
    "four_bar": "Four-bar timing",
    "eight_bar": "Eight-bar timing",
    "sixteen_bar": "Sixteen-bar control",
    "contextual": "Contextual symbolic",
    "soft_eight_bar": "Soft eight-bar alignment",
    "uncertain_dwell": "Uncertain dwell",
    "flat_eight_bar": "Flat-prior eight-bar",
    "flat_contextual": "Flat-prior contextual",
    "flat_soft_eight_bar": "Flat-prior soft alignment",
    "calibrated_dwell": "Calibrated uncertain dwell",
}

MODELS = {key: TAKES[key] for key in ("capped", "gate", "recovery", "anchor", "plateau", "return", "timing", "phase", "bar", "cycle", "four_bar", "eight_bar", "sixteen_bar", "contextual", "soft_eight_bar", "uncertain_dwell", "flat_eight_bar", "flat_contextual", "flat_soft_eight_bar", "calibrated_dwell")}


def public_link(url):
    if not isinstance(url, str) or not url:
        return None
    try:
        source = urlsplit(url)
        return url if source.scheme in ("http", "https") and source.hostname else None
    except ValueError:
        return None


def trace_data(trace, folder):
    if isinstance(trace, (str, Path)):
        local_url(trace)
        resolved = (folder / trace).resolve()
        if not resolved.is_relative_to(folder.resolve()):
            raise ValueError("Trace must stay inside the dashboard bundle")
        trace = json.loads(resolved.read_bytes())
    ticks = trace["ticks"]
    states, rates, regimes = (len(trace[k]) for k in ("state_labels", "rate_labels", "regimes"))
    if not ticks or any(a >= b for a, b in zip(ticks, ticks[1:])):
        raise ValueError("Trace ticks must be increasing")
    if not rates or regimes != 2 or states != rates * regimes:
        raise ValueError("Trace axes must identify rates and two regimes")

    def check_matrix(matrix, rows, columns, name):
        if len(matrix) != rows or any(len(row) != columns for row in matrix):
            raise ValueError(f"Invalid {name} matrix dimensions")

    check_matrix(trace["transition"], states, states, "transition")
    for name, columns in (("emission", states), ("posterior", rates)):
        matrices = trace[name]
        if len(matrices) != len(ticks):
            raise ValueError(f"{name} trace must contain one matrix per pulse")
        for matrix in matrices:
            check_matrix(matrix, regimes, columns, name)

    observed = trace.get("observed_row", 0)
    if isinstance(observed, list):
        if len(observed) != len(ticks) or any(row not in (0, 1) for row in observed):
            raise ValueError("Observed cue rows must match the pulse count")
    elif observed not in (0, 1):
        raise ValueError("Observed cue row must be zero or one")

    for key in ("reentry", "reentry_applied"):
        if key in trace:
            values = trace[key]
            if (not isinstance(values, list) or len(values) != len(ticks)
                    or any(type(value) is not bool for value in values)):
                raise ValueError(f"{key} must give one boolean per pulse")
    if "reentry_applied" in trace and (
        "reentry" not in trace or any(applied and not witnessed for witnessed, applied in
                                    zip(trace["reentry"], trace["reentry_applied"], strict=True))
    ):
        raise ValueError("An admitted re-entry cue must be witnessed")

    if "score_rate_order" in trace:
        rates_in_order = trace["score_rate_order"]
        if (not isinstance(rates_in_order, list) or not 3 <= len(rates_in_order) <= 8
                or any(type(bpm) not in (int, float) or not math.isfinite(bpm) or bpm <= 0
                       for bpm in rates_in_order)):
            raise ValueError("Publisher playback order must contain three to eight positive BPM values")
    if "score_rate_gap" in trace:
        gap = trace["score_rate_gap"]
        if ("score_rate_order" not in trace or not isinstance(gap, list) or len(gap) != 2
                or any(type(tick) is not int for tick in gap)
                or gap[0] not in ticks or gap[1] <= gap[0]):
            raise ValueError("Publisher playback gap must identify an increasing score tick interval")

    if "score_excursion_quarters" in trace:
        duration = trace["score_excursion_quarters"]
        if ("score_rate_order" not in trace or type(duration) not in (int, float)
                or not math.isfinite(duration) or duration <= 0):
            raise ValueError("Publisher excursion duration requires a rate order and positive quarter-note length")

    if "score_excursion_phase" in trace:
        phase = trace["score_excursion_phase"]
        if ("score_rate_order" not in trace or type(phase) not in (int, float)
                or not math.isfinite(phase) or not 0 <= phase < 1):
            raise ValueError("Publisher excursion phase requires a rate order and a fractional quarter-note offset")

    for label, phase_key, length_key in (
        ("bar", "score_bar_phase_quarters", "score_bar_cycle_quarters"),
        ("two-bar", "score_cycle_phase_quarters", "score_cycle_length_quarters"),
        ("four-bar", "score_four_bar_phase_quarters", "score_four_bar_length_quarters"),
        ("eight-bar", "score_eight_bar_phase_quarters", "score_eight_bar_length_quarters"),
        ("sixteen-bar", "score_sixteen_bar_phase_quarters", "score_sixteen_bar_length_quarters"),
    ):
        if phase_key in trace or length_key in trace:
            origin = trace.get(phase_key)
            length = trace.get(length_key)
            if ("score_rate_order" not in trace or type(origin) not in (int, float)
                    or type(length) not in (int, float) or not math.isfinite(origin)
                    or not math.isfinite(length) or not 0 <= origin < length):
                raise ValueError(f"Publisher {label} phase requires a rate order and an offset inside its cycle")

    if "entry_rule_by_pulse" in trace:
        rules = trace["entry_rule_by_pulse"]
        if not isinstance(rules, list) or len(rules) != len(ticks) or any(not isinstance(r, str) for r in rules):
            raise ValueError("entry_rule_by_pulse must give one explanation string per pulse")
    if "abstention_summary" in trace and not isinstance(trace["abstention_summary"], dict):
        raise ValueError("abstention_summary must be a JSON object")
    if "dwell_posterior" in trace:
        dp = trace["dwell_posterior"]
        if not isinstance(dp, dict) or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in dp.values()):
            raise ValueError("dwell_posterior must map duration labels to nonnegative finite probabilities")

    keys = ("ticks", "transition", "emission", "posterior", "state_labels", "rate_labels",
            "regimes", "gate", "reentry", "reentry_applied", "change_probability", "observed_row",
            "score_rate_order", "score_rate_gap", "score_excursion_quarters", "score_excursion_phase",
            "score_bar_phase_quarters", "score_bar_cycle_quarters",
            "score_cycle_phase_quarters", "score_cycle_length_quarters",
            "score_four_bar_phase_quarters", "score_four_bar_length_quarters",
            "score_eight_bar_phase_quarters", "score_eight_bar_length_quarters",
            "score_sixteen_bar_phase_quarters", "score_sixteen_bar_length_quarters",
            "entry_rule_by_pulse", "abstention_summary", "dwell_posterior", "summary")
    return {key: trace[key] for key in keys if key in trace}


def prepare_entry(entry, folder):
    matrix_sources = entry.get("matrix_variants", {})
    if matrix_sources.keys() - MODELS.keys():
        raise ValueError("Unknown matrix model. Choose from " + ", ".join(MODELS))
    trace = trace_data(matrix_sources.get("gate", entry.get("trace", entry.get("matrix_trace"))), folder)
    matrices = {}
    for key in MODELS:
        if key == "gate" or key not in matrix_sources:
            continue
        variant = trace_data(matrix_sources[key], folder)
        if variant["ticks"] != trace["ticks"]:
            raise ValueError("Matrix models must share score pulse ticks")
        matrices[key] = variant
    variants = {}
    for key in TAKES:
        if key in ("recovery", "anchor", "plateau", "return", "timing", "phase", "bar", "cycle", "four_bar", "eight_bar", "sixteen_bar", "contextual", "soft_eight_bar", "uncertain_dwell", "flat_eight_bar", "flat_contextual", "flat_soft_eight_bar", "calibrated_dwell") and key not in entry["variants"]:
            continue
        asset = entry["variants"][key]
        seconds = asset["pulse_seconds"]
        if (len(seconds) != len(trace["ticks"])
                or any(not math.isfinite(s) or s < 0 for s in seconds)
                or any(a >= b for a, b in zip(seconds, seconds[1:]))):
            raise ValueError(f"{key} audio must map every pulse to increasing seconds")
        variants[key] = {
            "audio": local_url(asset["audio"]),
            "midi": local_url(asset["midi"]),
            "pulse_seconds": seconds,
        }
    score = None
    if entry.get("score_trace") is not None:
        score = score_matrix_view.prepare_score_trace(
            entry["score_trace"], folder, trace["ticks"],
            engraving_url=entry.get("engraving_url"), source_score_url=entry.get("source_score_url"),
            engraving_page=entry.get("engraving_page"), engraving_caption=entry.get("engraving_caption"),
        )
    return {
        "title": entry["title"],
        "attribution": entry["attribution"],
        "source_url": public_link(entry.get("source_url")),
        "summary": entry.get("summary", ""),
        "variants": variants,
        "trace": trace,
        **({"matrix_variants": matrices} if matrices else {}),
        **({"score_trace": score} if score is not None else {}),
    }


def write_dashboard(path, entries):
    """Render a self-contained viewer with local, adjacent audio and MIDI."""
    destination = Path(path)
    works = [prepare_entry(entry, destination.parent) for entry in entries]
    if not works:
        raise ValueError("The dashboard requires at least one work")
    available_takes = {key: label for key, label in TAKES.items()
                       if any(key in work["variants"] for work in works)}
    payload = json.dumps({"works": works, "takes": available_takes, "models": MODELS},
                         allow_nan=False, separators=(",", ":"))
    page = PAGE.replace("/* SCORE STYLE */", score_matrix_view.STYLE)
    page = page.replace("<!-- SCORE VIEW -->", score_matrix_view.SECTION)
    page = page.replace("// SCORE SCRIPT", score_matrix_view.SCRIPT)
    destination.write_text(page.replace("<!-- MATRIX DATA -->", payload.replace("<", r"\u003c")), encoding="utf-8")


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>Tempo matrices by score pulse</title>
<style>
:root {color-scheme:light;--ink:#172825;--accent:#125b54;--paper:#f6f4ec;--line:#b6c8be}
* {box-sizing:border-box}
body {margin:0;background:var(--paper);color:var(--ink);font:1rem/1.52 system-ui,sans-serif}
main {max-width:83rem;margin:auto;padding:clamp(1rem,4vw,3rem)}
h1,h2 {font-family:Georgia,serif;line-height:1.14;margin:0 0 .5rem}
h1 {font-size:clamp(2rem,5vw,3.5rem)} h2 {font-size:1.45rem}
p {margin:.3rem 0 .8rem}
section {margin-top:1.1rem}
[hidden] {display:none!important}
.card {background:#fff;border:1px solid var(--line);border-radius:.55rem;padding:1rem}
.choices,.transport,.tabs {display:flex;flex-wrap:wrap;gap:.65rem;align-items:center}
.choice {display:grid;grid-template-columns:minmax(0,1fr);gap:.25rem;min-width:min(16rem,100%);flex:1}
label {font-weight:650}
select,button,input {font:inherit}
select,button {padding:.4rem .65rem;border:1px solid #829a91;border-radius:.3rem;color:var(--ink);background:#fff}
button {cursor:pointer}
button:disabled {cursor:default;color:#526760;border-color:#c4cfca}
[aria-selected=true] {background:var(--accent);border-color:var(--accent);color:white}
a {color:var(--accent);text-underline-offset:.16em}
audio {display:block;width:100%;margin:.8rem 0}
input[type=range] {flex:1;min-width:9rem;accent-color:var(--accent)}
output {font-variant-numeric:tabular-nums}
:focus-visible {outline:3px solid #177665;outline-offset:3px}
.inspect {display:grid;grid-template-columns:minmax(0,1.35fr) minmax(15rem,.65fr);gap:1rem;margin-top:.7rem}
.scale {display:flex;gap:.5rem;align-items:center;font-size:.87rem}
.gradient {width:8rem;height:.65rem;border-radius:1rem;background:linear-gradient(to right,#f0f4ec,#53696c,#122f37)}
canvas {display:block;width:100%;max-width:38rem;height:auto;border:1px solid #668178;user-select:none;cursor:crosshair}
.cell {background:#e8f0eb;border-radius:.3rem;padding:.65rem;margin-bottom:.6rem}
.cell dt {font-weight:650} .cell dd {margin:0 0 .3rem;overflow-wrap:anywhere}
.values {max-height:18rem;overflow:auto}
table {border-collapse:collapse;width:100%;font-size:.9rem}
th,td {padding:.22rem .4rem;border-bottom:1px solid #d2ddd5;text-align:left}
summary {cursor:pointer}
/* SCORE STYLE */
@media(max-width:49rem) {.inspect{grid-template-columns:1fr}.choice{min-width:100%}}
</style>
</head>
<body>
<main>
<header>
<h1>Tempo matrices by score pulse</h1>
<p>Listen to each take against the same score positions and inspect the model's probabilities at each pulse.</p>
</header>
<section class="card" aria-labelledby="listen-heading">
<h2 id="listen-heading">Audition</h2>
<div class="choices">
<div class="choice"><label for="work">Work</label><select id="work"></select></div>
<div class="choice"><label for="take">Take</label><select id="take"></select></div>
</div>
<p id="credit"></p>
<p id="notes"></p>
<audio id="audio" controls preload="metadata" aria-label="Selected MIDI take audio preview"></audio>
<a id="midi" download>Download editable MIDI for this take</a>
<div class="transport">
<button id="previous" type="button" aria-label="Previous score pulse">Previous</button>
<label for="pulse">Score pulse</label><input id="pulse" type="range" step="1" min="1" value="1">
<button id="next" type="button" aria-label="Next score pulse">Next</button>
<output id="position" for="pulse"></output>
</div>
<p id="context"></p>
</section>
<!-- SCORE VIEW -->
<section class="card" aria-labelledby="matrix-title">
<h2 id="matrix-title">Model matrices</h2>
<div class="choices" id="model-choice" hidden>
<div class="choice"><label for="model">Matrix model</label><select id="model"></select></div>
</div>
<p id="model-description"></p>
<div id="tabs" class="tabs" role="tablist" aria-label="Matrix">
<button id="tab-transition" role="tab" type="button" aria-controls="matrix-panel" aria-selected="true">Transition</button>
<button id="tab-effective" role="tab" type="button" aria-controls="matrix-panel" aria-selected="false" tabindex="-1">Cue-weighted transition</button>
<button id="tab-emission" role="tab" type="button" aria-controls="matrix-panel" aria-selected="false" tabindex="-1">Emission</button>
<button id="tab-posterior" role="tab" type="button" aria-controls="matrix-panel" aria-selected="false" tabindex="-1">Posterior</button>
</div>
<div id="matrix-panel" role="tabpanel" aria-labelledby="tab-transition">
<p id="matrix-description"></p>
<div class="inspect">
<div>
<canvas id="heatmap" tabindex="0" role="img" aria-label="Matrix heatmap" aria-describedby="matrix-description instructions"></canvas>
<p class="scale" aria-label="Probability color scale from zero to one">0 <span class="gradient"></span> 1</p>
<p id="instructions">Hover or select a cell to inspect its value. Focus the heatmap and use the arrow keys to move between cells.</p>
</div>
<div>
<dl id="cell" class="cell" aria-live="polite">
<dt id="row-title">Row</dt><dd id="row-label"></dd>
<dt id="column-title">Column</dt><dd id="column-label"></dd>
<dt>Probability</dt><dd id="probability"></dd>
</dl>
<details id="row-details">
<summary>Inspect the selected row as a table</summary>
<div class="values">
<table><caption id="row-caption"></caption><thead><tr><th scope="col">Column</th><th scope="col">Probability</th></tr></thead><tbody id="row-values"></tbody></table>
</div>
</details>
<button type="button" id="matrix-json">Download this matrix as JSON</button>
</div>
</div>
</div>
</section>
</main>
<script id="matrix-data" type="application/json"><!-- MATRIX DATA --></script>
<script>
"use strict";
const data = JSON.parse(document.getElementById("matrix-data").textContent);
const $ = id => document.getElementById(id);
const audio = $("audio");
const canvas = $("heatmap");
const draw = canvas.getContext("2d");
const paint = document.createElement("canvas");
const base = paint.getContext("2d");
const browserTabs = [...$("tabs").querySelectorAll('[role="tab"]')];
const viewKeys = ["transition", "effective", "emission", "posterior"];
let workIndex = 0, pulse = 0, tab = "transition", model = "gate", row = 0, col = 0;
let currentMatrix, pendingSeek = null;
const chosenWork = () => data.works[workIndex];
const asset = () => chosenWork().variants[$("take").value];
const traceFor = () => model === "gate" ? chosenWork().trace : chosenWork().matrix_variants[model];
const hasModel = key => key === "gate" || Object.hasOwn(chosenWork().matrix_variants ?? {}, key);
const number = p => p !== 0 && Math.abs(p) < 0.0001 ? p.toExponential(5) : p.toPrecision(7);

function addOption(select, value, label) {
  const option = document.createElement("option");
  option.value = value;
  option.textContent = label;
  select.append(option);
}

data.works.forEach((work, i) => addOption($("work"), i, work.title));

function chooseModel(key) {
  const next = hasModel(key) ? key : "gate";
  if (next !== model) row = col = 0;
  model = next;
  $("model").value = model;
}

function periodAt(seconds, time) {
  let lo = 0, hi = seconds.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    // Chrome can report a seek just below a pulse by one media microsecond.
    const tolerance = mid ? Math.min(0.00001, (seconds[mid] - seconds[mid - 1]) / 4) : 0;
    if (seconds[mid] <= time + tolerance) lo = mid + 1;
    else hi = mid;
  }
  return Math.max(0, lo - 1);
}

function currentSeconds() {
  return asset().pulse_seconds[pulse];
}

function seekToPulse() {
  pendingSeek = currentSeconds();
  if (audio.readyState >= 1) {
    audio.currentTime = pendingSeek;
    pendingSeek = null;
  }
}

function setTake(resume) {
  const take = $("take").value;
  if (Object.hasOwn(data.models, take)) chooseModel(take);
  audio.pause();
  audio.src = asset().audio;
  $("midi").href = asset().midi;
  pendingSeek = currentSeconds();
  audio.load();
  render();
  if (resume) audio.play().catch(() => {});
}

function setWork() {
  workIndex = Number($("work").value);
  pulse = row = col = 0;
  const work = chosenWork();
  const previousTake = $("take").value;
  $("take").replaceChildren();
  Object.entries(data.takes).forEach(([key, title]) => {
    if (Object.hasOwn(work.variants, key)) addOption($("take"), key, title);
  });
  $("take").value = Object.hasOwn(work.variants, previousTake) ? previousTake : "gate";
  $("model").replaceChildren();
  Object.entries(data.models).forEach(([key, title]) => {
    if (hasModel(key)) addOption($("model"), key, title);
  });
  $("model-choice").hidden = $("model").options.length < 2;
  chooseModel(model);
  $("pulse").max = work.trace.ticks.length;
  $("credit").textContent = work.attribution;
  if (work.source_url) {
    const link = document.createElement("a");
    link.href = work.source_url;
    link.textContent = "Score and source";
    $("credit").append(" · ", link);
  }
  $("notes").textContent = work.summary;
  setTake(false);
}

function setPulse(next) {
  pulse = Math.max(0, Math.min(chosenWork().trace.ticks.length - 1, next));
  seekToPulse();
  render();
}

$("work").addEventListener("change", setWork);
$("take").addEventListener("change", () => setTake(!audio.paused));
$("model").addEventListener("change", () => {
  chooseModel($("model").value);
  render();
});
$("pulse").addEventListener("input", event => setPulse(Number(event.target.value) - 1));
$("previous").addEventListener("click", () => setPulse(pulse - 1));
$("next").addEventListener("click", () => setPulse(pulse + 1));
audio.addEventListener("loadedmetadata", () => {
  if (pendingSeek !== null) {
    audio.currentTime = pendingSeek;
    pendingSeek = null;
  }
});
audio.addEventListener("timeupdate", () => {
  if (pendingSeek !== null) return;
  const next = periodAt(asset().pulse_seconds, audio.currentTime);
  if (next !== pulse) {
    pulse = next;
    render();
  }
});

function changeTab(index, focus) {
  tab = viewKeys[index];
  row = col = 0;
  browserTabs.forEach((button, i) => {
    button.setAttribute("aria-selected", i === index);
    button.tabIndex = i === index ? 0 : -1;
  });
  $("matrix-panel").setAttribute("aria-labelledby", browserTabs[index].id);
  if (focus) browserTabs[index].focus();
  render();
}

browserTabs.forEach((button, index) => {
  button.addEventListener("click", () => changeTab(index, false));
  button.addEventListener("keydown", event => {
    const direction = {ArrowLeft: -1, ArrowRight: 1}[event.key];
    let next;
    if (direction) next = (index + direction + viewKeys.length) % viewKeys.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = viewKeys.length - 1;
    else return;
    event.preventDefault();
    changeTab(next, true);
  });
});

function matrixAt(trace) {
  const observed = Array.isArray(trace.observed_row) ? trace.observed_row[pulse] : (trace.observed_row ?? 0);
  const states = trace.state_labels;
  if (tab === "emission") {
    return {values: trace.emission[pulse], rows: [0, 1].map(i => i === observed ? "Observed binary cue " + i : "Other binary cue " + i),
      cols: states, rowTitle: "Cue", colTitle: "State",
      description: "Native emission matrix at this pulse. Each column gives the binary cue probabilities for one tempo–regime state."};
  }
  if (tab === "posterior") {
    return {values: trace.posterior[pulse], rows: trace.regimes, cols: trace.rate_labels,
      rowTitle: "Regime", colTitle: "Tempo",
      description: "Native smoothed state probabilities from RxInfer. All cells together sum to one."};
  }
  if (tab === "effective") {
    const weights = trace.emission[pulse][observed];
    const weighted = trace.transition.map((values, i) => values.map(p => p * weights[i]));
    const totals = weights.map((_, j) => weighted.reduce((sum, values) => sum + values[j], 0));
    const normalized = weighted.map(values => values.map((p, j) => totals[j] ? p / totals[j] : 0));
    return {values: normalized, rows: states, cols: states, rowTitle: "Destination state", colTitle: "Previous state",
      description: "Derived one-step kernel for the observed cue. Each destination row is weighted by its cue likelihood, then each predecessor column is normalized. Pulse 1 uses the same kernel for inspection; native inference starts from the prior."};
  }
  return {values: trace.transition, rows: states, cols: states, rowTitle: "Destination state", colTitle: "Previous state",
    description: "Native transition matrix shared across score pulses. Each predecessor column gives the distribution over destination states."};
}

function describeValue(value) {
  if (value === undefined || value === null) return "—";
  if (typeof value === "boolean") return value ? "yes" : "no";
  return typeof value === "number" ? number(value) : String(value);
}

function color(p) {
  const f = Math.sqrt(Math.max(0, Math.min(1, p)));
  return "rgb(" + [240 - 222*f, 244 - 197*f, 236 - 181*f].map(Math.round).join(",") + ")";
}

function paintMatrix() {
  const nr = currentMatrix.rows.length, nc = currentMatrix.cols.length;
  const size = Math.max(6, Math.min(30, Math.floor(640 / nc)));
  paint.width = canvas.width = nc * size;
  paint.height = canvas.height = nr * size;
  for (let i = 0; i < nr; i++) {
    for (let j = 0; j < nc; j++) {
      base.fillStyle = color(currentMatrix.values[i][j]);
      base.fillRect(j * size, i * size, size, size);
    }
  }
}

function drawCells() {
  draw.drawImage(paint, 0, 0);
  const size = canvas.width / currentMatrix.cols.length;
  draw.strokeStyle = "#ffffff"; draw.lineWidth = 3;
  draw.strokeRect(col * size + 1.5, row * size + 1.5, size - 3, size - 3);
  draw.strokeStyle = "#172825"; draw.lineWidth = 1;
  draw.strokeRect(col * size + .5, row * size + .5, size - 1, size - 1);
}

function updateCell() {
  $("row-title").textContent = currentMatrix.rowTitle;
  $("column-title").textContent = currentMatrix.colTitle;
  $("row-label").textContent = currentMatrix.rows[row];
  $("column-label").textContent = currentMatrix.cols[col];
  $("probability").textContent = number(currentMatrix.values[row][col]);
  if ($("row-details").open) {
    $("row-caption").textContent = currentMatrix.rowTitle + " · " + currentMatrix.rows[row];
    const fragment = document.createDocumentFragment();
    currentMatrix.cols.forEach((label, j) => {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.scope = "row"; th.textContent = label;
      const td = document.createElement("td");
      td.textContent = number(currentMatrix.values[row][j]);
      tr.append(th, td); fragment.append(tr);
    });
    $("row-values").replaceChildren(fragment);
  }
}

function reentryAt(trace, index) {
  const witnessed = trace.reentry?.[index];
  const applied = trace.reentry_applied?.[index];
  if (witnessed === undefined) return undefined;
  if (!witnessed) return "not witnessed";
  if (applied === undefined) return "witnessed";
  return applied ? "witnessed / admitted" : "witnessed / suppressed";
}

function render() {
  const trace = traceFor();
  $("model-description").textContent = data.models[model] + " matrix trace. "
    + (trace.summary ?? "Choose a take independently of the matrix model to compare the same score pulse.");
  $("pulse").value = pulse + 1;
  $("previous").disabled = pulse === 0;
  $("next").disabled = pulse === trace.ticks.length - 1;
  $("position").textContent = "Pulse " + (pulse + 1) + " of " + trace.ticks.length
    + " · MIDI tick " + trace.ticks[pulse] + " · " + currentSeconds().toFixed(2) + " s";
  const readings = [
    ["Metrical gate", trace.gate?.[pulse]],
    ["Tempo cue re-entry", reentryAt(trace, pulse)],
    ["Change-regime posterior", trace.change_probability?.[pulse]],
    ["Entry rule", trace.entry_rule_by_pulse?.[pulse]],
  ];
  $("context").textContent = readings.filter(([,value]) => value !== undefined).map(([name, value]) => name + " " + describeValue(value)).join(" · ");
  currentMatrix = matrixAt(trace);
  $("matrix-description").textContent = currentMatrix.description;
  row = Math.min(row, currentMatrix.rows.length - 1);
  col = Math.min(col, currentMatrix.cols.length - 1);
  paintMatrix(); drawCells(); updateCell();
  renderScoreView();
}

function selectCell(r,c) {
  r = Math.max(0, Math.min(currentMatrix.rows.length - 1, r));
  c = Math.max(0, Math.min(currentMatrix.cols.length - 1, c));
  if (r === row && c === col) return;
  row = r; col = c; drawCells(); updateCell();
  if (tab !== "posterior") updateScoreEmission(col);
}

function pointer(event) {
  const rect = canvas.getBoundingClientRect();
  selectCell(Math.floor((event.clientY - rect.top) * currentMatrix.rows.length / rect.height),
             Math.floor((event.clientX - rect.left) * currentMatrix.cols.length / rect.width));
}

canvas.addEventListener("pointermove", pointer);
canvas.addEventListener("click", pointer);
canvas.addEventListener("keydown", event => {
  const delta = {ArrowUp:[-1,0], ArrowDown:[1,0], ArrowLeft:[0,-1], ArrowRight:[0,1]}[event.key];
  if (!delta) return;
  event.preventDefault();
  selectCell(row + delta[0], col + delta[1]);
});
$("row-details").addEventListener("toggle", updateCell);
$("matrix-json").addEventListener("click", () => {
  const info = {work: chosenWork().title, model: data.models[model], matrix: tab,
    pulse: pulse + 1, tick: traceFor().ticks[pulse], rows: currentMatrix.rows,
    columns: currentMatrix.cols, values: currentMatrix.values};
  const url = URL.createObjectURL(new Blob([JSON.stringify(info, null, 2)], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url; link.download = model + "-pulse-" + (pulse + 1) + "-" + tab + ".json"; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
});
// SCORE SCRIPT
setWork();
</script>
</body>
</html>
"""
