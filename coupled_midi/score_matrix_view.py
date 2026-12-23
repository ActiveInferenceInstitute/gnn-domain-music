"""Optional local MIDI score schematic and the evidence-to-emission readout."""

import json
import math
from pathlib import Path
from urllib.parse import urlsplit

from real_midi.audition import local_url


def score_link(url):
    if not isinstance(url, str):
        return None
    try:
        parts = urlsplit(url)
        return url if parts.scheme == "https" and parts.hostname else None
    except ValueError:
        return None


def engraving_image(value, folder):
    if value is None:
        return None
    url = local_url(value)
    resolved = (folder / value).resolve()
    if not resolved.is_relative_to(folder.resolve()):
        raise ValueError("Engraving image must stay inside the dashboard bundle")
    if resolved.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        raise ValueError("Engraving page must be a local PNG, JPEG or WebP image")
    return url


def prepare_score_trace(source, folder, ticks, *, engraving_url=None, source_score_url=None,
                        engraving_page=None, engraving_caption=None):
    """Validate a bundle-local score trace without making any network requests."""
    if isinstance(source, (str, Path)):
        local_url(source)
        resolved = (folder / source).resolve()
        if not resolved.is_relative_to(folder.resolve()):
            raise ValueError("Score trace must stay inside the dashboard bundle")
        source = json.loads(resolved.read_bytes())
    if not isinstance(source, dict):
        raise ValueError("Score trace must be an object")
    ppq, end = source.get("ppq"), source.get("end_tick")
    if type(ppq) is not int or ppq <= 0 or type(end) is not int or end < ticks[-1] or ticks[0] < 0:
        raise ValueError("Score trace PPQ and end tick must cover the matrix pulses")

    def events(name):
        rows = source.get(name, [])
        if not isinstance(rows, list):
            raise ValueError(f"{name} must be an array")
        for row in rows:
            if (not isinstance(row, dict) or type(row.get("tick")) is not int
                    or not 0 <= row["tick"] <= end or type(row.get("visible")) is not bool):
                raise ValueError(f"{name} must contain exact score ticks and visibility flags")
        return sorted(rows, key=lambda row: row["tick"])

    notes = events("notes")
    for note in notes:
        release, pitch = note.get("end_tick"), note.get("pitch")
        if (type(release) is not int or not note["tick"] < release <= end
                or type(pitch) is not int or not 0 <= pitch <= 127):
            raise ValueError("Note fragment must contain valid MIDI pitch and interval")

    tempos = events("tempo_events")
    for tempo in tempos:
        bpm = tempo.get("bpm")
        if type(bpm) not in (int, float) or not math.isfinite(bpm) or bpm <= 0:
            raise ValueError("Tempo events must have a positive finite BPM")

    meters = events("meter_events")
    for meter in meters:
        if any(type(meter.get(key)) is not int or meter[key] <= 0 for key in ("numerator", "denominator")):
            raise ValueError("Meter events must have a positive numerator and denominator")

    pulse_evidence = source.get("pulse_evidence")
    if pulse_evidence is not None:
        if not isinstance(pulse_evidence, list) or len(pulse_evidence) != len(ticks):
            raise ValueError("Score pulse evidence must align to every matrix pulse")
        for row, tick in zip(pulse_evidence, ticks, strict=True):
            if not isinstance(row, dict) or row.get("tick") != tick:
                raise ValueError("Score pulse evidence must align to exact matrix ticks")
            rate = row.get("observed_rate_bpm")
            if rate is not None and (type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0):
                raise ValueError("Observed score rate must be positive BPM or null")
            cells = row.get("note_cells", [])
            if not isinstance(cells, list):
                raise ValueError("Note evidence cells must be an array of lanes")
            for lane in cells:
                if not isinstance(lane, dict) or not isinstance(lane.get("lane"), str):
                    raise ValueError("Each note evidence row must identify its lane")
                values = lane.get("values")
                if (not isinstance(values, list) or len(values) != 2 or
                    any(v is not None and (type(v) is not int or v not in (0, 1, 2)) for v in values)):
                    raise ValueError("Each note evidence lane must have two cells coded 0, 1, 2 or null")
    page = engraving_image(engraving_page if engraving_page is not None else source.get("engraving_page"), folder)
    caption = engraving_caption if engraving_caption is not None else source.get("engraving_caption")
    if caption is not None and not isinstance(caption, str):
        raise ValueError("Engraving caption must be text")
    result = {
        "ppq": ppq, "end_tick": end, "notes": notes,
        "tempo_events": tempos, "meter_events": meters,
        "engraving_url": score_link(engraving_url or source.get("engraving_url")),
        "source_score_url": score_link(source_score_url or source.get("source_score_url")),
    }
    if page is not None:
        result["engraving_page"] = page
        result["engraving_caption"] = caption or "Published printed notation"
    if pulse_evidence is not None:
        result["pulse_evidence"] = pulse_evidence
    return result


STYLE = """
.score-scroll {overflow-x:auto;margin:.6rem 0}
#score-notes {width:100%;max-width:none;min-width:38rem;height:auto;background:#fcfcf8}
.score-legend {display:flex;flex-wrap:wrap;gap:.55rem 1.35rem;font-size:.9rem}
.score-legend span {display:inline-flex;align-items:center;gap:.35rem}
.score-legend i {width:1.2em;height:.7em;border:1px solid #13564c;background:#337568}
.score-legend .score-masked {border:1px dashed #8e4b19;background:#f8e6c9}
.score-facts {display:grid;grid-template-columns:max-content 1fr;gap:.3rem .8rem;margin:.65rem 0}
.score-facts dt {font-weight:650}
.score-facts dd {margin:0;overflow-wrap:anywhere}
#score-native td,#score-native th {text-align:left}
#score-native tr[data-observed=true] {background:#e8f0eb}
#score-audio-jump {margin-top:.45rem}
#score-engraving {margin:.65rem 0}
#score-engraving figure {margin:.55rem 0}
#score-engraving-image {display:block;width:100%;max-width:64rem;height:auto;background:#fff;border:1px solid var(--line)}
#score-engraving-caption {font-size:.9rem;margin-top:.3rem}
#score-note-evidence {margin:.7rem 0}
#score-note-evidence th,#score-note-evidence td {text-align:left}
#score-note-evidence td[data-masked=true] {background:#f8e6c9}
@media(max-width:36rem){.score-facts{display:block}.score-facts dd{margin-bottom:.45rem}}
"""

SECTION = """
<section class="card" id="score-view" aria-labelledby="score-heading" hidden>
<h2 id="score-heading">Score to matrix</h2>
<p>MIDI event schematic, with pitches arranged by register and quarter-note score ticks across the page. It preserves note overlaps and exact tick positions without reproducing the printed engraving.</p>
<p id="score-sources" hidden></p>
<details id="score-engraving" hidden>
<summary>Show printed notation</summary>
<figure><img id="score-engraving-image" alt="Excerpt of the publisher’s printed music notation"
  loading="lazy" decoding="async"><figcaption id="score-engraving-caption"></figcaption></figure>
</details>
<div class="score-scroll">
<canvas id="score-notes" width="880" height="276" role="img"
  aria-label="MIDI-derived note timeline" aria-describedby="score-position score-note-summary"></canvas>
</div>
<p class="score-legend"><span><i></i>Visible note fragment</span><span><i class="score-masked"></i>Masked reference fragment</span></p>
<p id="score-note-summary"></p>
<dl class="score-facts">
<dt>Score location</dt><dd id="score-position"></dd>
<dt>Authored tempo and meter</dt><dd id="score-reference"></dd>
<dt>Visible MIDI cue at this pulse</dt><dd id="score-observation"></dd>
<dt id="score-publisher-label" hidden>Publisher playback order</dt><dd id="score-publisher-cue" hidden></dd>
<dt>Candidate states</dt><dd id="score-candidates"></dd>
</dl>
<table id="score-note-evidence" hidden>
<caption>Actual note evidence at this pulse · selected pitch, track and channel lanes</caption>
<thead><tr><th scope="col">Lane</th><th scope="col">First sixteenth</th><th scope="col">Second sixteenth</th></tr></thead>
<tbody></tbody>
</table>
<p>Masked reference events are shown for comparison only. The native emission uses visible or derived cues. The observed binary row carries relative likelihood evidence for each tempo–regime state. The other row completes its probability column.</p>
<div class="choices">
<div class="choice"><label for="score-state">Inspect native emission state</label><select id="score-state"></select></div>
</div>
<table id="score-native">
<caption id="score-native-caption">Native emission · selected column</caption>
<thead><tr><th scope="col">Binary cue</th><th scope="col">Probability</th></tr></thead>
<tbody>
<tr id="score-bin-0"><th scope="row">0</th><td></td></tr>
<tr id="score-bin-1"><th scope="row">1</th><td></td></tr>
</tbody>
</table>
<button type="button" id="score-audio-jump">Inspect this state in the emission matrix</button>
</section>
"""

SCRIPT = r"""
const scoreCanvas = $("score-notes");
const scoreDraw = scoreCanvas.getContext("2d");
const pitchNames = ["C","C♯","D","D♯","E","F","F♯","G","G♯","A","A♯","B"];
let scoreStateSource, scoreStateIndex = 0, scoreWindow, scoreSourcesShown;
const noteName = pitch => pitchNames[pitch % 12] + (Math.floor(pitch / 12) - 1);

function latestScoreEvent(events, tick) {
  let lo = 0, hi = events.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (events[mid].tick <= tick) lo = mid + 1;
    else hi = mid;
  }
  return events[lo - 1];
}

function drawScoreNotes(score, tick, end) {
  const {width, height} = scoreCanvas;
  const margin = 51, right = width - 10;
  const window = Math.min(score.end_tick, 8 * score.ppq);
  const start = Math.max(0, Math.min(score.end_tick - window, Math.floor(tick / score.ppq - 3) * score.ppq));
  const stop = Math.max(start + 1, start + window);
  const notes = score.notes.filter(n => n.tick < stop && n.end_tick > start);
  const pitches = notes.map(n => n.pitch);
  const low = Math.max(0, Math.min(48, ...pitches) - 1);
  const high = Math.min(127, Math.max(72, ...pitches) + 1);
  const x = scoreTick => margin + (scoreTick - start) / (stop - start) * (right - margin);
  const y = pitch => height - 16 - (pitch - low) / (high - low) * (height - 45);
  scoreWindow = {start, stop, margin, right};
  scoreDraw.fillStyle = "#fcfcf8"; scoreDraw.fillRect(0, 0, width, height);
  scoreDraw.font = "11px system-ui";
  scoreDraw.fillStyle = "#e9f2ec";
  scoreDraw.fillRect(x(tick), 21, Math.max(1, x(Math.min(end, stop)) - x(tick)), height - 26);
  for (let pitch = low; pitch <= high; pitch++) {
    const degree = pitch % 12;
    if (![0, 4, 7].includes(degree)) continue;
    scoreDraw.fillStyle = degree === 0 ? "#a5b9ae" : "#dce5de";
    scoreDraw.fillRect(margin, y(pitch), right - margin, 1);
    if (degree === 0) {
      scoreDraw.fillStyle = "#354b42"; scoreDraw.fillText(noteName(pitch), 10, y(pitch) + 4);
    }
  }
  for (let q = Math.ceil(start / score.ppq); q * score.ppq <= stop; q++) {
    const line = x(q * score.ppq);
    scoreDraw.fillStyle = "#c7d5cd"; scoreDraw.fillRect(line, 20, 1, height - 26);
    scoreDraw.fillStyle = "#354b42"; scoreDraw.fillText(String(q * score.ppq), line + 3, 14);
  }
  for (const note of notes) {
    const px = x(Math.max(start, note.tick));
    const w = Math.max(1.5, x(Math.min(stop, note.end_tick)) - px);
    const py = y(note.pitch) - 2.5;
    scoreDraw.fillStyle = note.visible ? "#337568" : "#f3d9ae";
    scoreDraw.fillRect(px, py, w, 5);
    if (!note.visible) {
      scoreDraw.strokeStyle = "#8e4b19";
      scoreDraw.setLineDash([3, 2]); scoreDraw.strokeRect(px, py, w, 5); scoreDraw.setLineDash([]);
    }
  }
  scoreDraw.fillStyle = "#172825"; scoreDraw.fillRect(x(tick), 19, 2, height - 24);
}

function authoredCaption(event, format) {
  if (!event) return "unavailable";
  return format(event) + " at tick " + event.tick + (event.visible ? " (visible)" : " (masked reference)");
}

function populateScoreSources(score) {
  if (scoreSourcesShown === score) return;
  scoreSourcesShown = score;
  const details = $("score-engraving");
  const image = $("score-engraving-image");
  details.hidden = !score.engraving_page;
  details.open = false;
  if (score.engraving_page) {
    image.src = score.engraving_page;
    $("score-engraving-caption").textContent = score.engraving_caption;
  } else {
    image.removeAttribute("src");
    $("score-engraving-caption").textContent = "";
  }
  const sources = $("score-sources");
  sources.replaceChildren();
  for (const [label, url] of [["Publisher engraving (PDF)", score.engraving_url],
                             ["Publisher score source", score.source_score_url]]) {
    if (!url) continue;
    if (sources.childNodes.length) sources.append(" · ");
    const link = document.createElement("a");
    link.textContent = label; link.href = url;
    sources.append(link);
  }
  sources.hidden = !sources.childNodes.length;
}

function populateNoteEvidence(evidence) {
  const table = $("score-note-evidence");
  const cells = evidence?.note_cells ?? [];
  table.hidden = !cells.length;
  const rows = document.createDocumentFragment();
  const names = ["0 · rest", "1 · attack", "2 · sustain"];
  for (const lane of cells) {
    const tr = document.createElement("tr");
    const name = document.createElement("th");
    name.scope = "row";
    name.textContent = lane.lane;
    tr.append(name);
    for (const value of lane.values) {
      const td = document.createElement("td");
      td.dataset.masked = value === null;
      td.textContent = value === null ? "null · masked" : names[value];
      tr.append(td);
    }
    rows.append(tr);
  }
  table.querySelector("tbody").replaceChildren(rows);
}

function renderScoreView() {
  const score = chosenWork().score_trace;
  $("score-view").hidden = !score;
  if (!score) return;
  const trace = traceFor();
  const tick = trace.ticks[pulse];
  const end = trace.ticks[pulse + 1] ?? score.end_tick;
  drawScoreNotes(score, tick, end);
  populateScoreSources(score);
  $("score-position").textContent = "MIDI tick " + tick + " ÷ " + score.ppq
    + " PPQ = quarter-note position " + (tick / score.ppq).toFixed(3) + " from the excerpt start.";
  $("score-reference").textContent = authoredCaption(latestScoreEvent(score.tempo_events, tick), e => e.bpm.toFixed(2) + " BPM")
    + " · " + authoredCaption(latestScoreEvent(score.meter_events, tick), e => e.numerator + "/" + e.denominator) + ".";
  const overlaps = score.notes.filter(n => n.tick <= Math.max(tick, end - 1) && n.end_tick > tick);
  const pitches = visible => [...new Set(overlaps.filter(n => n.visible === visible).map(n => n.pitch))]
    .sort((a, b) => a - b).map(noteName).join(", ") || "none";
  $("score-note-summary").textContent = "Within this pulse interval · visible pitches: " + pitches(true)
    + " · masked reference pitches: " + pitches(false) + ".";
  const evidence = score.pulse_evidence?.[pulse];
  populateNoteEvidence(evidence);
  const values = [];
  if (evidence && Object.hasOwn(evidence, "observed_rate_bpm")) {
    values.push(evidence.observed_rate_bpm === null ? "no visible rate cue" : evidence.observed_rate_bpm.toFixed(2) + " BPM");
  }
  if (evidence?.phase_label) values.push(evidence.phase_label);
  if (evidence?.cue_label) values.push(evidence.cue_label);
  $("score-observation").textContent = values.length ? values.join(" · ") : "No per-pulse cue annotation";
  const publisherRates = trace.score_rate_order;
  $("score-publisher-label").hidden = $("score-publisher-cue").hidden = !publisherRates;
  const publisherText = $("score-publisher-cue");
  publisherText.textContent = "";
  if (publisherRates) {
    const printBpm = new Intl.NumberFormat(undefined, {maximumFractionDigits: 3});
    const duration = trace.score_excursion_quarters;
    const durationText = duration === undefined ? "" : " Publisher excursion length: "
      + printBpm.format(duration) + (duration === 1 ? " quarter note." : " quarter notes.");
    const phase = trace.score_excursion_phase;
    const phaseText = phase === undefined ? "" : " Publisher excursion onset phase: "
      + (phase === 0 ? "on the quarter-note grid." : printBpm.format(phase) + " quarter notes after the grid line.");
    const barPhase = trace.score_bar_phase_quarters;
    const barCycle = trace.score_bar_cycle_quarters;
    const barText = barPhase === undefined ? "" : " Publisher bar-cycle onset phase: "
      + printBpm.format(barPhase) + " quarters into a " + printBpm.format(barCycle)
      + "-quarter cycle measured from source MIDI tick zero.";
    const cyclePhase = trace.score_cycle_phase_quarters;
    const cycleText = cyclePhase === undefined ? "" : " Publisher two-bar onset phase: "
      + printBpm.format(cyclePhase) + " quarters into a " + printBpm.format(trace.score_cycle_length_quarters)
      + "-quarter cycle from source MIDI tick zero.";
    const fourBarPhase = trace.score_four_bar_phase_quarters;
    const fourBarText = fourBarPhase === undefined ? "" : " Publisher four-bar onset phase: "
      + printBpm.format(fourBarPhase) + " quarters into a " + printBpm.format(trace.score_four_bar_length_quarters)
      + "-quarter cycle from source MIDI tick zero.";
    const eightBarPhase = trace.score_eight_bar_phase_quarters;
    const eightBarText = eightBarPhase === undefined ? "" : " Publisher eight-bar onset phase: "
      + printBpm.format(eightBarPhase) + " quarters into a " + printBpm.format(trace.score_eight_bar_length_quarters)
      + "-quarter cycle from source MIDI tick zero.";
    publisherText.textContent = publisherRates.map(bpm => printBpm.format(bpm)).join(" → ")
      + " BPM." + durationText + phaseText + barText + cycleText + fourBarText + eightBarText + " RxInfer estimates the change positions.";
    if (trace.score_rate_gap) {
      const [start, stop] = trace.score_rate_gap;
      publisherText.textContent += " Recovery window: score tick " + start + " to " + stop + " (end excluded).";
    }
  }
  const rateAxis = publisherRates ? " ordered tempo stages × " : " tempo rates × ";
  $("score-candidates").textContent = trace.rate_labels.length + rateAxis + trace.regimes.join(" / ")
    + " = " + trace.state_labels.length + " tempo–regime states. Metrical phase and the meter gate are separate evidence, where available.";
  if (scoreStateSource !== trace) {
    scoreStateSource = trace;
    scoreStateIndex = 0;
    $("score-state").replaceChildren();
    trace.state_labels.forEach((label, state) => addOption($("score-state"), state, label));
  }
  updateScoreEmission(null);
}

function updateScoreEmission(selectedColumn) {
  if (!$("score-view") || $("score-view").hidden) return;
  const trace = traceFor();
  if (selectedColumn !== null && selectedColumn < trace.state_labels.length) scoreStateIndex = selectedColumn;
  $("score-state").value = scoreStateIndex;
  const emission = trace.emission[pulse];
  const observed = Array.isArray(trace.observed_row) ? trace.observed_row[pulse] : (trace.observed_row ?? 0);
  $("score-native-caption").textContent = data.models[model] + " · Pulse " + (pulse + 1)
    + " · Native emission column " + (scoreStateIndex + 1) + " of " + trace.state_labels.length;
  for (const i of [0, 1]) {
    const tr = $("score-bin-" + i);
    tr.dataset.observed = i === observed;
    tr.querySelector("th").textContent = i + (i === observed ? " · observed cue" : " · other cue");
    tr.querySelector("td").textContent = number(emission[i][scoreStateIndex]);
  }
}

$("score-state").addEventListener("change", event => {
  scoreStateIndex = Number(event.target.value);
  updateScoreEmission(null);
});

$("score-audio-jump").addEventListener("click", () => {
  const column = scoreStateIndex;
  changeTab(viewKeys.indexOf("emission"), true);
  const observed = traceFor().observed_row ?? 0;
  selectCell(Array.isArray(observed) ? observed[pulse] : observed, column);
  $("matrix-panel").scrollIntoView({block:"nearest"});
});

scoreCanvas.addEventListener("click", event => {
  if (!scoreWindow || $("score-view").hidden) return;
  const rect = scoreCanvas.getBoundingClientRect();
  const x = (event.clientX - rect.left) * scoreCanvas.width / rect.width;
  const fraction = (x - scoreWindow.margin) / (scoreWindow.right - scoreWindow.margin);
  const tick = scoreWindow.start + fraction * (scoreWindow.stop - scoreWindow.start);
  setPulse(periodAt(traceFor().ticks, tick));
});
"""
