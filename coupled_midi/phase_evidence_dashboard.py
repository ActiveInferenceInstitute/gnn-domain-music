"""Add paired timing evidence to the portable score/matrix player."""

import json
from pathlib import Path


def _read(path):
    return json.loads(path.read_bytes())


def _curves(matrix, cut_states):
    if not matrix.get("score_excursion_quarters") or len(matrix["rate_labels"]) < 3:
        return None
    regime = matrix["regimes"].index("change")
    columns = {"onset": 1, "exit": -1}
    columns.update({f"interior-{i}": state // 2 for i, state in enumerate(cut_states[1:-1], 1)})
    return {key: [pulse[regime][index] for pulse in matrix["posterior"]]
            for key, index in columns.items()}


def _pairs(trial, arms):
    baseline, phase = (trial["metrics"][arm]["tempo"]["target_changes"] for arm in arms)
    ordinal = arms[1] in ("cycle", "four_bar", "eight_bar", "sixteen_bar", "contextual", "soft_eight_bar", "uncertain_dwell", "flat_eight_bar", "flat_contextual", "flat_soft_eight_bar", "calibrated_dwell")
    rendered = [trial[arm]["cut_ticks"] for arm in arms] if ordinal else None
    if ordinal and any(len(cuts) != len(baseline) for cuts in rendered):
        raise ValueError("Ordered timing arms must render every registered cut")
    result = []
    for index, (a, b) in enumerate(zip(baseline, phase, strict=True)):
        if a["reference_tick"] != b["reference_tick"] or a["masked_at_change"] != b["masked_at_change"]:
            raise ValueError("Benchmark arms must share reference targets")
        if a["masked_at_change"]:
            tick = a["reference_tick"]
            matched = [a["matched_tick"], b["matched_tick"]]
            threshold_error = [a["error_ticks"], b["error_ticks"]]
            positions = [cuts[index] for cuts in rendered] if ordinal else matched
            error = [position - tick for position in positions] if ordinal else threshold_error
            result.append({"tick": tick, "error": error, "matched": positions,
                           **({"threshold_error": threshold_error} if ordinal else {})})
    return result


def _support(matrix, ppq):
    gap = matrix.get("score_rate_gap")
    duration = matrix.get("score_excursion_quarters")
    phase = matrix.get("score_excursion_phase")
    if gap is None or duration is None or phase is None:
        return None
    candidates = [tick for tick in matrix["ticks"]
                  if gap[0] <= tick and tick + duration * ppq < gap[1]]
    quarter = [tick for tick in candidates if abs(tick % ppq - phase * ppq) < 1e-6]
    return [len(candidates), len(quarter)]


def _bar_support(quarter_matrix, bar_matrix, ppq):
    bracket = _support(quarter_matrix, ppq)
    cycle = bar_matrix.get("score_bar_cycle_quarters")
    phase = bar_matrix.get("score_bar_phase_quarters")
    if bracket is None or cycle is None or phase is None:
        return None
    start, end = quarter_matrix["score_rate_gap"]
    duration = quarter_matrix["score_excursion_quarters"]
    quarter_phase = quarter_matrix["score_excursion_phase"]
    candidates = (tick for tick in quarter_matrix["ticks"]
                  if start <= tick and tick + duration * ppq < end
                  and abs(tick % ppq - quarter_phase * ppq) < 1e-6)
    within_bar = sum(abs(tick % (cycle * ppq) - phase * ppq) < 1e-6 for tick in candidates)
    return [bracket[1], within_bar]


def add_evidence_panel(path, entries, reports):
    """Enrich an existing dashboard in place.

    Pass labeled benchmark objects as `(label, benchmark_dict)`. Native
    traces and the demo trial are loaded relative to the player HTML.
    """
    destination = Path(path)
    base = destination.parent
    evidence = []
    for entry in entries:
        paths = entry.get("matrix_variants", {})
        has_bar = {"phase", "bar"} <= paths.keys()
        has_cycle = {"bar", "cycle"} <= paths.keys()
        has_four_bar = {"cycle", "four_bar"} <= paths.keys()
        has_eight_bar = {"four_bar", "eight_bar"} <= paths.keys()
        has_sixteen_bar = {"eight_bar", "sixteen_bar"} <= paths.keys()
        has_contextual = {"eight_bar", "contextual"} <= paths.keys()
        has_soft_eight = {"eight_bar", "soft_eight_bar"} <= paths.keys()
        has_uncertain_dwell = {"eight_bar", "uncertain_dwell"} <= paths.keys()
        has_flat_ctx = {"flat_eight_bar", "flat_contextual"} <= paths.keys()
        has_flat_soft = {"flat_eight_bar", "flat_soft_eight_bar"} <= paths.keys()
        has_cal_dwell = {"flat_eight_bar", "calibrated_dwell"} <= paths.keys()
        if has_flat_ctx:
            arms, labels, support_key = ("flat_eight_bar", "flat_contextual"), ("Flat-prior eight-bar", "Flat-prior contextual"), "eight_bar_starts"
        elif has_flat_soft:
            arms, labels, support_key = ("flat_eight_bar", "flat_soft_eight_bar"), ("Flat-prior eight-bar", "Flat-prior soft alignment"), "four_bar_starts"
        elif has_cal_dwell:
            arms, labels, support_key = ("flat_eight_bar", "calibrated_dwell"), ("Flat-prior eight-bar", "Calibrated uncertain dwell"), "eight_bar_starts"
        elif has_sixteen_bar:
            arms, labels, support_key = ("eight_bar", "sixteen_bar"), ("Eight-bar timing", "Sixteen-bar control"), "eight_bar_starts"
        elif has_contextual:
            arms, labels, support_key = ("eight_bar", "contextual"), ("Eight-bar timing", "Contextual symbolic"), "eight_bar_starts"
        elif has_soft_eight:
            arms, labels, support_key = ("eight_bar", "soft_eight_bar"), ("Eight-bar timing", "Soft eight-bar alignment"), "four_bar_starts"
        elif has_uncertain_dwell:
            arms, labels, support_key = ("eight_bar", "uncertain_dwell"), ("Eight-bar timing", "Uncertain dwell"), "eight_bar_starts"
        elif has_eight_bar:
            arms, labels, support_key = ("four_bar", "eight_bar"), ("Four-bar timing", "Eight-bar timing"), "four_bar_starts"
        elif has_four_bar:
            arms, labels, support_key = ("cycle", "four_bar"), ("Two-bar timing", "Four-bar timing"), "cycle_starts"
        elif has_cycle:
            arms, labels, support_key = ("bar", "cycle"), ("Bar-phase timing", "Two-bar timing"), "bar_starts"
        elif has_bar:
            arms, labels, support_key = ("phase", "bar"), ("Quarter-phase timing", "Bar-phase timing"), "quarter_starts"
        else:
            arms, labels, support_key = ("timing", "phase"), ("Timing baseline", "Score-phase timing"), None
        if not set(arms) <= paths.keys():
            evidence.append(None)
            continue
        demo = _read((base / paths[arms[1]]).parent / "trace.json")["trial"]
        pair = _pairs(demo, arms)
        rows = [{"cohort": label, "seed": trial["seed"], "cuts": _pairs(trial, arms)}
                for label, report in reports for trial in report["trials"] if trial["work"] == demo["work"] and set(arms) <= trial["metrics"].keys()]
        matrices = [_read(base / paths[model]) for model in arms]
        activation = demo.get("activation", {})
        if has_sixteen_bar and isinstance(matrices[1].get("supported_starts"), list):
            support_sets = [activation.get("eight_bar_starts"), matrices[1]["supported_starts"]]
        else:
            support_sets = [activation.get(key) for key in (support_key, "supported_starts")]
        exact_support = support_key is not None and all(isinstance(starts, list) for starts in support_sets)
        if exact_support:
            support = [len(starts) for starts in support_sets]
        elif has_cycle or has_four_bar or has_eight_bar:
            support = None
        elif has_bar:
            support = _bar_support(*matrices, entry["ppq"])
        else:
            support = _support(matrices[1], entry["ppq"])
        estimates = [demo.get(model, {}).get("cut_ticks") or [cut["matched"][index] for cut in pair]
                     for index, model in enumerate(arms)]
        eight_bar = demo.get("eight_bar", {}) if has_eight_bar and exact_support else {}
        local_phase = eight_bar.get("local_eight_bar_phase_quarters")
        onset_states = eight_bar.get("cut_state_starts", [])
        first_change_column = onset_states[0] + 1 if onset_states else None
        period = matrices[1].get("score_eight_bar_length_quarters") if has_eight_bar else None
        entry_rules = matrices[1].get("entry_rule_by_pulse") or matrices[0].get("entry_rule_by_pulse")
        evidence.append({
            "arms": arms, "labels": labels,
            "seed": demo["seed"], "reference": [cut["tick"] for cut in pair], "estimated": estimates,
            "ppq": entry["ppq"], "rows": rows,
            "ticks": matrices[0]["ticks"], "gap": matrices[0].get("score_rate_gap"),
            "curves": [_curves(matrix, demo.get(model, {}).get("cut_state_starts", []))
                       for model, matrix in zip(arms, matrices, strict=True)],
            "support": support, "support_pulses": support_sets if exact_support else None,
            **({"local_phase": local_phase, "phase_period": period, "first_change_column": first_change_column}
               if local_phase is not None and period else {}),
            **({"abstention": matrices[1]["abstention_summary"]} if "abstention_summary" in matrices[1] else {}),
            **({"dwell_posterior": matrices[1]["dwell_posterior"]} if "dwell_posterior" in matrices[1] else {}),
            **({"entry_rules": entry_rules} if entry_rules else {}),
            **({"rates": matrices[1].get("score_rate_order")} if matrices[1].get("score_rate_order") else {}),
            **({"duration_seconds": entry.get("variants", {}).get(arms[1], {}).get("duration_seconds")}
               if entry.get("variants", {}).get(arms[1], {}).get("duration_seconds") is not None else {}),
            **({"peak_dbfs": entry.get("assets", {}).get(arms[1], {}).get("peak_dbfs")}
               if entry.get("assets", {}).get(arms[1], {}).get("peak_dbfs") is not None else {}),
        })
    page = destination.read_text(encoding="utf-8")
    if 'id="phase-evidence-data"' in page or 'id="matrix-data"' not in page:
        raise ValueError("Expected an unenriched score/matrix dashboard")
    payload = json.dumps(evidence, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    page = page.replace("</head>", f"<style>{STYLE}</style>\n</head>", 1)
    if any(evidence):
        page = page.replace("</header>", '<p id="ev-jump-link"><a href="#evidence-heading">Inspect timing evidence</a></p></header>', 1)
    page = page.replace("</main>", PANEL + "\n</main>", 1)
    page = page.replace("</body>", f'<script id="phase-evidence-data" type="application/json">{payload}</script>'
                        f"<script>{SCRIPT}</script>\n</body>", 1)
    destination.write_text(page, encoding="utf-8")


STYLE = """
#phase-evidence{border-top:4px solid #0c6159;padding:clamp(.9rem,2vw,1.6rem);background:#fdfdf9}
#ev-native-label{margin:.6rem 0}.ev-controls,.ev-legend,.ev-statline{display:flex;align-items:center;flex-wrap:wrap;gap:.65rem 1.15rem}
.ev-statline{margin:1rem 0;gap:.65rem;align-items:stretch}
.ev-statline div{min-width:11rem;border:1px solid #ccd9d2;border-radius:.45rem;padding:.55rem .75rem;background:white}
.ev-statline b,.ev-statline span{display:block}.ev-statline b{font-size:1.35rem;color:#123a34}
.ev-statline span,.ev-caption{font-size:.89rem;color:#394e47}
.ev-grid{display:grid;grid-template-columns:1fr 1fr;gap:1rem}
.ev-grid figure,.ev-residual figure{margin:.25rem 0;padding:.65rem;background:white;border:1px solid #ced9d4;border-radius:.45rem}
.ev-scroll{overflow-x:auto}.ev-scroll svg{min-width:21rem;width:100%;height:auto;display:block}
.ev-wide svg{max-width:64rem}.ev-scroll text{fill:#314640;font:12px system-ui,sans-serif}
.ev-axis{stroke:#738980;stroke-width:1}.ev-gridline{stroke:#e0e8e2;stroke-width:1}
.ev-old{color:#a5450a}.ev-new{color:#006e67}.ev-ref{color:#4e635d}
.ev-legend span{white-space:nowrap}.ev-legend strong{font-size:1.16rem}
.ev-jump:hover,.ev-jump:focus-visible{filter:brightness(.7);outline-color:#111}
.ev-scroll svg .ev-jump{cursor:pointer}
#phase-evidence-table{overflow:auto;margin-top:.6rem}
@media (max-width:54rem){.ev-grid{grid-template-columns:1fr}}
"""

PANEL = """
<section id="phase-evidence" class="card" aria-labelledby="evidence-heading" hidden>
 <h2 id="evidence-heading">Timing evidence</h2>
 <div class="ev-statline" id="ev-stats"></div>
 <div class="ev-residual">
  <h3>Cut error across masks</h3>
  <div class="ev-controls"><label for="ev-cut-select">Show cuts</label>
   <select id="ev-cut-select"><option value="all">All cuts</option><option value="onset">Onsets</option>
    <option value="interior">Interior cuts</option><option value="exit">Exits</option></select></div>
  <div class="ev-legend"><span class="ev-old"><strong>○</strong> <span id="ev-old-legend">Timing baseline</span></span>
   <span class="ev-new"><strong>◆</strong> <span id="ev-new-legend">Score-phase timing</span></span></div>
  <figure><div class="ev-scroll ev-wide" id="ev-residual-chart"></div>
   <figcaption class="ev-caption" id="ev-residual-caption"></figcaption></figure>
  <details id="phase-evidence-table"><summary>Read cut positions and errors as a table</summary>
   <table><thead><tr><th>Cohort</th><th>Seed</th><th>Cut</th><th>Reference tick</th><th id="ev-old-column">Timing tick (error)</th><th id="ev-new-column">Score-phase tick (error)</th></tr></thead>
   <tbody id="ev-table-rows"></tbody></table></details>
 </div>
 <h3>Native posterior for the audible mask</h3>
 <div class="ev-controls" aria-label="Audition at the selected score pulse">
  <button type="button" id="ev-play-timing" aria-pressed="false">Play timing baseline</button>
  <button type="button" id="ev-play-phase" aria-pressed="false">Play score-phase timing</button>
  <button type="button" id="ev-pause">Pause</button>
 </div>
 <div id="ev-native-label" class="ev-caption"></div>
 <div class="ev-controls" id="ev-support-pulses" aria-label="Feasible entrance positions" hidden></div>
 <div class="ev-controls">
  <p id="ev-selected-support" class="ev-caption" hidden></p>
  <button type="button" id="ev-entry-emission" aria-controls="matrix-panel" hidden>Inspect eight-bar first-entry emission</button>
 </div>
 <div id="ev-native-grid" class="ev-grid"></div>
 <div id="ev-boundary-scales" class="ev-statline" aria-label="Distinct inference, tempo, and audibility scales" hidden></div>
 <div id="ev-dwell-chart" class="ev-scroll" aria-label="Posterior over intermediate dwell durations" hidden></div>
 <p class="ev-caption" id="ev-native-caption">Lines read the RxInfer change-regime occupancy at each score pulse at the entry state for each plotted cut. The shaded band identifies the masked interval. The fixed dwell durations link the rendered cuts. Markers identify the reference, rendered cuts, and current player position. Click a colored cut marker to seek.</p>
</section>
"""

SCRIPT = r"""
(() => {
  "use strict";
  const all = JSON.parse(document.getElementById("phase-evidence-data").textContent);
  const ui = id => document.getElementById(id);
  const palette = ["#a5450a","#006e67"];
  const playButtons = ["ev-play-timing", "ev-play-phase"];
  const phaseSupportLabels = {
    bar: ["from quarter to bar phase", "quarter only", "quarter and bar"],
    cycle: ["from bar phase to two-bar timing", "bar only", "bar and two-bar"],
    four_bar: ["from two-bar phase to four-bar timing", "two-bar only", "two-bar and four-bar"],
    eight_bar: ["from four-bar phase to eight-bar timing", "four-bar only", "four-bar and eight-bar"],
    sixteen_bar: ["from eight-bar timing to sixteen-bar control", "eight-bar only", "eight-bar and sixteen-bar"],
    contextual: ["with symbolic contextual weighting", "eight-bar only", "retained"],
    soft_eight_bar: ["hard eight-bar vs. soft kernel", "hard-zeroed", "retained"],
    uncertain_dwell: ["with branching dwell states", "eight-bar only", "retained"],
    flat_contextual: ["with flat onset prior + symbolic cues", "eight-bar only", "retained"],
    flat_soft_eight_bar: ["flat prior + soft alignment kernel", "hard-zeroed", "retained"],
    calibrated_dwell: ["flat prior + calibrated dwell", "eight-bar only", "retained"],
  };
  const svgNode = (name, attrs = {}, content = null) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (content !== null) node.textContent = content;
    return node;
  };
  const append = (parent,name,attrs,content) => {
    const node = svgNode(name,attrs,content); parent.append(node); return node;
  };
  const line = (parent,x1,y1,x2,y2,attrs={}) => append(parent,"line",{x1,y1,x2,y2,...attrs});
  const txt = (parent,x,y,value,alignment="start") =>
    append(parent,"text",{x,y,"text-anchor":alignment},value);
  const chart = (container,w,h,name) => {
    const svg = svgNode("svg",{viewBox:`0 0 ${w} ${h}`,role:"group","aria-label":name});
    container.replaceChildren(svg);
    return svg;
  };
  const signed = value => (value > 0 ? "+" : "") + value;
  const cuts = row => row.cuts.map((cut,index)=>{
    const kind = index === 0 ? "onset" : index === row.cuts.length-1 ? "exit" : "interior";
    const label = kind === "onset" ? "Onset" : kind === "exit" ? "Exit" : `Interior ${index}`;
    return {cut,kind,label,...row};
  });
  function showCounts(item) {
    const rows = item.rows.flatMap(cuts);
    const tool = ui("ev-stats"); tool.replaceChildren();
    if (!rows.length) return;
    const baseline = rows.filter(row=>row.cut.error[0] === 0).length;
    const next = rows.filter(row=>row.cut.error[1] === 0).length;
    const common = rows.filter(row=>row.cut.error.every(x=>x!==null));
    const mean = index => new Intl.NumberFormat(undefined,{maximumFractionDigits:1})
                           .format(common.reduce((total,row)=>total+Math.abs(row.cut.error[index]),0)/common.length);
    const ordinal = ["cycle", "four_bar", "eight_bar", "sixteen_bar", "contextual", "soft_eight_bar", "uncertain_dwell", "flat_eight_bar", "flat_contextual", "flat_soft_eight_bar", "calibrated_dwell"].includes(item.arms[1]);
    const paired = common.length ? `${mean(0)} → ${mean(1)} ticks` : "No shared matches";
    const cards = [[`${baseline} → ${next} of ${rows.length}`,`Exact cuts, ${item.labels.join(" → ")}`],
                   [paired,`Mean absolute error on ${common.length} ${ordinal ? "ordered cut pairs" : "paired matches"}`],
                   [item.rows.length,"Work–seed trials"], [item.ppq,"MIDI ticks per quarter"]];
    if (ordinal) {
      const matched = index => rows.filter(row=>row.cut.threshold_error[index]!==null).length;
      cards.push([`${matched(0)} → ${matched(1)} of ${rows.length}`,"Within benchmark matching tolerance"]);
    }
    for (const [value,label] of cards) {
      const box = document.createElement("div");
      for (const [tag,text] of [["b",value],["span",label]]) {
        const cell=document.createElement(tag); cell.textContent=text; box.append(cell);
      }
      tool.append(box);
    }
  }
  function showResidual(item) {
    const chosen = ui("ev-cut-select").value;
    const rows = item.rows.flatMap(cuts).filter(x=>chosen==="all" || x.kind===chosen);
    const w=630,x0=125,x1=600,h=Math.max(100,rows.length*25+64),bottom=h-40;
    const ordinal = ["cycle", "four_bar", "eight_bar", "sixteen_bar", "contextual", "soft_eight_bar", "uncertain_dwell", "flat_eight_bar", "flat_contextual", "flat_soft_eight_bar", "calibrated_dwell"].includes(item.arms[1]);
    ui("ev-residual-caption").textContent = ordinal
      ? "Each rendered cut is paired to the reference by sequence order, even outside the benchmark matching tolerance. Signed residuals are in MIDI ticks. Zero is exact, negative is early. Repeated masks on one work are dependent."
      : "Signed error is matched MIDI cut minus reference cut. Zero is exact, negative is early. Residuals are in MIDI ticks. A blank marker means the benchmark found no match within its timing and rate tolerance. Repeated masks on one work are dependent.";
    const svg=chart(ui("ev-residual-chart"),w,h,ordinal ? "Ordered-cut residuals by seed" : "Paired signed cut errors by seed");
    const radius=Math.max(item.ppq/2,...rows.flatMap(row=>row.cut.error.filter(x=>x!==null).map(Math.abs)));
    const x=d=>x0+(x1-x0)*(d+radius)/(2*radius);
    for (const n of [-radius,0,radius]) {
      line(svg,x(n),13,x(n),bottom,{class:n===0?"ev-axis":"ev-gridline"});
      txt(svg,x(n),bottom+17,signed(n),"middle");
    }
    txt(svg,(x0+x1)/2,h-5,ordinal ? "Ordered-cut residual (MIDI ticks)" : "Signed error (MIDI ticks)","middle");
    const tbody=ui("ev-table-rows"); tbody.replaceChildren();
    rows.forEach(({cut,label,seed,cohort},i)=>{
      const y=22+i*25;
      txt(svg,4,y+4,`Seed ${seed} · ${label}`);
      const [a,b]=cut.error;
      if(a!==null && b!==null) line(svg,x(a),y-4,x(b),y+4,{stroke:"#82998d"});
      if(a!==null) append(svg,"circle",{cx:x(a),cy:y-4,r:4,fill:"white",stroke:palette[0],"stroke-width":2});
      if(b!==null) append(svg,"rect",{x:x(b)-3,y:y+1,width:6,height:6,fill:palette[1],
                                      transform:`rotate(45 ${x(b)} ${y+4})`});
      const row=document.createElement("tr");
      const values=[cohort,seed,label,cut.tick,
                    ...cut.matched.map((m,j)=>m===null?"No match":`${m} (${signed(cut.error[j])})`)];
      values.forEach(value=>{const cell=document.createElement("td");cell.textContent=value;row.append(cell);});
      tbody.append(row);
    });
    if (!rows.length) txt(svg,125,34,"No registered comparisons in this view.");
  }
  const cursor = [];
  function showNative(item) {
    cursor.length=0;
    ui("ev-native-label").textContent=`Seed ${item.seed} · Dotted line: reference · Colored marks: rendered model cuts · Dark line: player pulse`;
    const phaseLabels = phaseSupportLabels[item.arms[1]];
    if (item.support) {
      const detail = phaseLabels?.[0] ?? "after phase support";
      ui("ev-native-label").textContent += ` · Feasible onsets ${item.support[0]} → ${item.support[1]} ${detail}`;
    }
    const supportControl = ui("ev-support-pulses");
    supportControl.replaceChildren();
    supportControl.hidden = !item.support_pulses;
    if (item.support_pulses) {
      const label = document.createElement("span");
      label.className = "ev-caption";
      label.textContent = "Seek to an admissible entrance";
      supportControl.append(label);
      const [baseline, conditioned] = item.support_pulses;
      for (const i of baseline) {
        const button = document.createElement("button");
        button.type = "button";
        const retained = conditioned.includes(i);
        button.className = retained ? "ev-new" : "ev-old";
        button.textContent = `${item.ticks[i]} · ${phaseLabels[retained ? 2 : 1]}`;
        button.addEventListener("click", () => setPulse(i));
        supportControl.append(button);
      }
    }
    const grid=ui("ev-native-grid"); grid.replaceChildren();
    const panels=item.reference.map((_,i)=> i===0?[i,"onset","Onset"]:
      i===item.reference.length-1?[i,"exit","Exit"]:[i,`interior-${i}`,`Interior cut ${i}`]);
    for(const [index,cut,title] of panels) {
      const figure=document.createElement("figure"), scroll=document.createElement("div");
      scroll.className="ev-scroll"; figure.append(scroll);grid.append(figure);
      const caption=document.createElement("figcaption");
      caption.className="ev-caption";caption.textContent=`${title} · ○ ${item.labels[0]} · ◆ ${item.labels[1]}`;
      figure.append(caption);
      const svg=chart(scroll,470,204,`${title} native stage probability`);
      if(!item.curves.some(series=>series?.[cut])) {
        txt(svg,12,32,"No duration-state posterior for this take.");continue;
      }
      const ticks=item.ticks, lo=ticks[0], hi=ticks.at(-1), x0=42,x1=447,y0=153,y1=24;
      const x=tick=>x0+(tick-lo)*(x1-x0)/Math.max(1,hi-lo);
      const y=p=>y0-p*(y0-y1);
      if(item.gap) append(svg,"rect",{x:x(item.gap[0]),y:y1,
        width:x(item.gap[1])-x(item.gap[0]),height:y0-y1,fill:"#edf5f1"});
      for (const p of [0,.5,1]) {
        line(svg,x0,y(p),x1,y(p),{class:"ev-gridline"});
        txt(svg,x0-7,y(p)+4,p.toFixed(1),"end");
      }
      const maxQuarter=hi/item.ppq;
      const step=Math.max(1,Math.ceil(maxQuarter/5));
      for(let q=0;q<=maxQuarter;q+=step) txt(svg,x(q*item.ppq),174,q,"middle");
      txt(svg,x0,13,"Probability");
      txt(svg,244,197,"Score position (quarter notes from excerpt start)","middle");
      if(item.reference[index]!==undefined) {
        const r=x(item.reference[index]);line(svg,r,y1,r,y0,{stroke:"#4e635d","stroke-dasharray":"3 4"});
      }
      item.curves.forEach((series,i)=>{
        if(!series?.[cut])return;
        const points=ticks.map((tick,j)=>`${x(tick)},${y(series[cut][j])}`).join(" ");
        append(svg,"polyline",{points,fill:"none",stroke:palette[i],"stroke-width":2.4,
               "stroke-dasharray":i===0?"5 3":"none"});
        const estimates=item.estimated[i];
        const selected=estimates?.[index];
        if(selected===null || selected===undefined)return;
        const mark=x(selected), yy=y1-8+(i*8);
        const shape = i===0 ? {cx:mark,cy:yy,r:5.5} : {x:mark-4,y:yy-4,width:8,height:8,
          transform:`rotate(45 ${mark} ${yy})`};
        const button = append(svg,i===0?"circle":"rect",{...shape,fill:i===0?"white":palette[i],
          stroke:palette[i],"stroke-width":2,tabindex:0,role:"button",class:"ev-jump",
          "aria-label":`Seek to ${item.labels[i]} ${cut} at tick ${selected}`});
        append(button,"title",{},`${item.labels[i]} ${cut}: MIDI tick ${selected}`);
        const jump = () => setPulse(ticks.reduce((best,t,j)=>
          Math.abs(t-selected)<Math.abs(ticks[best]-selected)?j:best,0));
        button.addEventListener("click",jump);
        button.addEventListener("keydown",event=>{if(event.key==="Enter"||event.key===" "){event.preventDefault();jump();}});
      });
      const needle=line(svg,x(ticks[pulse]),y1,x(ticks[pulse]),y0,{stroke:"#242d28","stroke-width":1.2,
        "pointer-events":"none"});
      cursor.push({needle,x,ticks});
    }
  }
  function showSelectedSupport(item) {
    const caption = ui("ev-selected-support");
    const hasLocal = item?.local_phase != null;
    const rule = item?.entry_rules?.[pulse];
    caption.hidden = !hasLocal && !rule;
    ui("ev-entry-emission").hidden = !hasLocal || item.first_change_column == null
      || !chosenWork().score_trace || !item.support_pulses[0].includes(pulse);
    if (caption.hidden) return;
    const tick = item.ticks[pulse];
    if (hasLocal) {
      const [baseline, conditioned] = item.support_pulses;
      const phase = (tick / item.ppq) % item.phase_period;
      const quarter = value => new Intl.NumberFormat(undefined, {maximumFractionDigits: 4}).format(value);
      const entry = conditioned.includes(pulse) ? "First-entry support retained in both models."
        : baseline.includes(pulse) ? "First-entry emission weight set to zero by the eight-bar cue."
        : "Outside the four-bar first-entry support.";
      caption.textContent = `Tick ${tick} · ${quarter(phase)} quarters into the ${quarter(item.phase_period)}-quarter cycle from excerpt start. `
        + `Publisher onset residue on the excerpt clock: ${quarter(item.local_phase)} quarters. ${entry}`;
      if (rule) caption.textContent += ` Rule: ${rule}`;
    } else {
      caption.textContent = `Tick ${tick} · Rule: ${rule}`;
    }
  }
  function showBoundaryScales(item) {
    const box = ui("ev-boundary-scales");
    const dwellBox = ui("ev-dwell-chart");
    if (!item || (!item.abstention && !item.dwell_posterior && !item.rates)) {
      box.hidden = true; dwellBox.hidden = true; return;
    }
    box.replaceChildren();
    const cards = [];
    if (item.abstention) {
      const a = item.abstention;
      const status = a.abstained ? "ABSTAINED" : "DECIDED";
      cards.push([
        `${status} · ${a.surviving_mode_count} mode(s)`,
        `Uncertainty scale · top mass ${Number(a.top_mode_mass).toFixed(3)} · H=${Number(a.onset_entropy_bits).toFixed(3)} bits`
      ]);
    }
    if (item.rates && item.estimated?.[1]?.length) {
      cards.push([
        `${item.rates.map(r => Math.round(r * 10) / 10).join(" → ")} BPM`,
        `Exported tempo scale · MIDI cut ticks [${item.estimated[1].join(", ")}]`
      ]);
    }
    if (item.duration_seconds !== undefined || item.peak_dbfs !== undefined) {
      const parts = [];
      if (item.duration_seconds !== undefined) parts.push(`${Number(item.duration_seconds).toFixed(2)} s`);
      if (item.peak_dbfs !== undefined) parts.push(`peak ${Number(item.peak_dbfs).toFixed(1)} dBFS`);
      cards.push([parts.join(" · "), "Audibility scale · synthesized playback timeline"]);
    }
    for (const [value, label] of cards) {
      const card = document.createElement("div");
      const b = document.createElement("b"); b.textContent = value;
      const span = document.createElement("span"); span.textContent = label;
      card.append(b, span); box.append(card);
    }
    box.hidden = cards.length === 0;
    if (item.dwell_posterior && Object.keys(item.dwell_posterior).length) {
      const entries = Object.entries(item.dwell_posterior);
      const w = 480, h = 148, x0 = 42, y0 = 112, barW = Math.min(54, Math.floor(380 / entries.length) - 8);
      const svg = chart(dwellBox, w, h, "Intermediate dwell posterior probability");
      line(svg, x0, y0, w - 20, y0, {class: "ev-axis"});
      txt(svg, x0, 14, "Dwell posterior (probability mass over candidate durations)");
      entries.forEach(([label, prob], i) => {
        const bx = x0 + 18 + i * ((w - x0 - 40) / entries.length);
        const bh = Math.max(1, prob * 84);
        append(svg, "rect", {x: bx, y: y0 - bh, width: barW, height: bh, fill: palette[1], rx: 2});
        txt(svg, bx + barW / 2, y0 - bh - 5, Number(prob).toFixed(2), "middle");
        txt(svg, bx + barW / 2, y0 + 17, label + "q", "middle");
      });
      dwellBox.hidden = false;
    } else {
      dwellBox.hidden = true;
    }
  }
  let shown = -1;
  function renderEvidence() {
    const next = Number(ui("work").value);
    const item=all[next];
    if (next!==shown) {
      shown=next;
      ui("phase-evidence").hidden=!item;
      if (ui("ev-jump-link")) ui("ev-jump-link").hidden=!item;
      if (!item) {cursor.length=0;showSelectedSupport(item);return;}
      for (const [i, prefix] of ["old", "new"].entries()) {
        ui("ev-"+prefix+"-legend").textContent=item.labels[i];
        ui("ev-"+prefix+"-column").textContent=item.labels[i]+" tick (error)";
        ui(playButtons[i]).textContent="Play "+item.labels[i].toLowerCase();
      }
      showCounts(item);showResidual(item);showNative(item);showBoundaryScales(item);
      refreshPlaybackControls();
    }
    showSelectedSupport(item);
    for(const {needle,x,ticks} of cursor) {
      needle.setAttribute("x1",x(ticks[pulse]));needle.setAttribute("x2",x(ticks[pulse]));
    }
  }
  const sound = ui("audio"), take = ui("take");
  function refreshPlaybackControls() {
    for (const [i,id] of playButtons.entries()) {
      const key=all[Number(ui("work").value)]?.arms[i];
      const button=ui(id);
      button.disabled=![...take.options].some(option=>option.value===key);
      button.setAttribute("aria-pressed",String(take.value===key && !sound.paused));
    }
    ui("ev-pause").disabled=sound.paused;
  }
  for (const [i,id] of playButtons.entries()) {
    ui(id).addEventListener("click",()=>{
      const key=all[Number(ui("work").value)]?.arms[i];
      if (!key) return;
      if (take.value!==key) {
        take.value=key;
        take.dispatchEvent(new Event("change"));
      }
      sound.play().catch(()=>{});
    });
  }
  ui("ev-pause").addEventListener("click",()=>sound.pause());
  ui("ev-entry-emission").addEventListener("click", () => {
    const item = all[shown];
    chooseModel(item.arms[1]);
    render();
    ui("score-state").value = item.first_change_column;
    ui("score-state").dispatchEvent(new Event("change"));
    ui("score-audio-jump").click();
    ui("heatmap").focus({preventScroll:true});
  });
  for (const event of ["play","pause","ended"]) sound.addEventListener(event,refreshPlaybackControls);
  take.addEventListener("change",refreshPlaybackControls);
  ui("work").addEventListener("change",refreshPlaybackControls);
  new MutationObserver(renderEvidence).observe(ui("position"),{childList:true});
  ui("work").addEventListener("change",renderEvidence);
  ui("ev-cut-select").addEventListener("change",()=>{const item=all[shown];if(item)showResidual(item);});
  renderEvidence();
  refreshPlaybackControls();
})();
"""
