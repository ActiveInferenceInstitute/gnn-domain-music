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


def _pairs(trial):
    baseline = trial["metrics"]["timing"]["tempo"]["target_changes"]
    phase = trial["metrics"]["phase"]["tempo"]["target_changes"]
    result = []
    for a, b in zip(baseline, phase, strict=True):
        if a["reference_tick"] != b["reference_tick"] or a["masked_at_change"] != b["masked_at_change"]:
            raise ValueError("Benchmark arms must share reference targets")
        if a["masked_at_change"]:
            result.append({"tick": a["reference_tick"],
                           "error": [a["error_ticks"], b["error_ticks"]],
                           "matched": [a["matched_tick"], b["matched_tick"]]})
    return result


def _support(matrix, ppq):
    gap = matrix.get("score_rate_gap")
    duration = matrix.get("score_excursion_quarters")
    phase = matrix.get("score_excursion_phase")
    if gap is None or duration is None or phase is None:
        return None
    candidates = [tick for tick in matrix["ticks"]
                  if gap[0] <= tick and tick + duration * ppq < gap[1]]
    return [len(candidates), sum(abs(tick % ppq - phase * ppq) < 1e-6 for tick in candidates)]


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
        if not {"timing", "phase"} <= paths.keys():
            evidence.append(None)
            continue
        demo = _read((base / paths["phase"]).parent / "trace.json")["trial"]
        pair = _pairs(demo)
        rows = [{"cohort": label, "seed": trial["seed"], "cuts": _pairs(trial)}
                for label, report in reports for trial in report["trials"] if trial["work"] == demo["work"]]
        matrices = [_read(base / paths[model]) for model in ("timing", "phase")]
        estimates = [demo.get(model, {}).get("cut_ticks") or [cut["matched"][index] for cut in pair]
                     for index, model in enumerate(("timing", "phase"))]
        evidence.append({
            "seed": demo["seed"], "reference": [cut["tick"] for cut in pair], "estimated": estimates,
            "ppq": entry["ppq"], "rows": rows,
            "ticks": matrices[0]["ticks"], "gap": matrices[0].get("score_rate_gap"),
            "curves": [_curves(matrix, demo.get(model, {}).get("cut_state_starts", []))
                       for model, matrix in zip(("timing", "phase"), matrices, strict=True)],
            "support": _support(matrices[1], entry["ppq"]),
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
  <div class="ev-legend"><span class="ev-old"><strong>○</strong> Timing baseline</span>
   <span class="ev-new"><strong>◆</strong> Score-phase timing</span></div>
  <figure><div class="ev-scroll ev-wide" id="ev-residual-chart"></div>
   <figcaption class="ev-caption">Signed error is matched MIDI cut minus reference cut. Zero is exact, negative is early. Residuals are in MIDI ticks. The table also gives the absolute score positions. A blank marker means the benchmark found no match within its timing and rate tolerance. Repeated masks on one work are dependent.</figcaption></figure>
  <details id="phase-evidence-table"><summary>Read cut positions and errors as a table</summary>
   <table><thead><tr><th>Cohort</th><th>Seed</th><th>Cut</th><th>Reference tick</th><th>Timing tick (error)</th><th>Score-phase tick (error)</th></tr></thead>
   <tbody id="ev-table-rows"></tbody></table></details>
 </div>
 <h3>Native posterior for the audible mask</h3>
 <div class="ev-controls" aria-label="Audition at the selected score pulse">
  <button type="button" id="ev-play-timing" aria-pressed="false">Play timing baseline</button>
  <button type="button" id="ev-play-phase" aria-pressed="false">Play score-phase timing</button>
  <button type="button" id="ev-pause">Pause</button>
 </div>
 <div id="ev-native-label" class="ev-caption"></div>
 <div id="ev-native-grid" class="ev-grid"></div>
 <p class="ev-caption" id="ev-native-caption">Lines read the RxInfer change-regime occupancy at each score pulse at the entry state for each plotted cut. The shaded band identifies the masked interval. The fixed dwell duration links the two rendered cuts. Markers identify the reference, rendered cuts, and current player position. Click a colored cut marker to seek.</p>
</section>
"""

SCRIPT = r"""
(() => {
  "use strict";
  const all = JSON.parse(document.getElementById("phase-evidence-data").textContent);
  const ui = id => document.getElementById(id);
  const palette = ["#a5450a","#006e67"];
  const modelNames = ["Timing baseline", "Score-phase timing"];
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
    const paired = common.length ? `${mean(0)} → ${mean(1)} ticks` : "No shared matches";
    for (const [value,label] of [[`${baseline} → ${next} of ${rows.length}`,"Exact cuts, timing → score phase"],
             [paired,`Mean absolute error on ${common.length} paired matches`],
             [item.rows.length,"Work–seed trials"], [item.ppq,"MIDI ticks per quarter"]]) {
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
    const svg=chart(ui("ev-residual-chart"),w,h,"Paired signed cut errors by seed");
    const radius=Math.max(item.ppq/2,...rows.flatMap(row=>row.cut.error.filter(x=>x!==null).map(Math.abs)));
    const x=d=>x0+(x1-x0)*(d+radius)/(2*radius);
    for (const n of [-radius,0,radius]) {
      line(svg,x(n),13,x(n),bottom,{class:n===0?"ev-axis":"ev-gridline"});
      txt(svg,x(n),bottom+17,signed(n),"middle");
    }
    txt(svg,(x0+x1)/2,h-5,"Signed error (MIDI ticks)","middle");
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
    if (item.support) ui("ev-native-label").textContent += ` · Feasible onsets ${item.support[0]} → ${item.support[1]} after phase support`;
    const grid=ui("ev-native-grid"); grid.replaceChildren();
    const panels=item.reference.map((_,i)=> i===0?[i,"onset","Onset"]:
      i===item.reference.length-1?[i,"exit","Exit"]:[i,`interior-${i}`,`Interior cut ${i}`]);
    for(const [index,cut,title] of panels) {
      const figure=document.createElement("figure"), scroll=document.createElement("div");
      scroll.className="ev-scroll"; figure.append(scroll);grid.append(figure);
      const caption=document.createElement("figcaption");
      caption.className="ev-caption";caption.textContent=`${title} · ○ Timing baseline · ◆ Score-phase timing`;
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
          "aria-label":`Seek to ${modelNames[i]} ${cut} at tick ${selected}`});
        append(button,"title",{},`${modelNames[i]} ${cut}: MIDI tick ${selected}`);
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
  let shown = -1;
  function renderEvidence() {
    const next = Number(ui("work").value);
    const item=all[next];
    if (next!==shown) {
      shown=next;
      ui("phase-evidence").hidden=!item;
      if (ui("ev-jump-link")) ui("ev-jump-link").hidden=!item;
      if (!item) {cursor.length=0;return;}
      showCounts(item);showResidual(item);showNative(item);
    }
    for(const {needle,x,ticks} of cursor) {
      needle.setAttribute("x1",x(ticks[pulse]));needle.setAttribute("x2",x(ticks[pulse]));
    }
  }
  const sound = ui("audio"), take = ui("take");
  function refreshPlaybackControls() {
    for (const key of ["timing","phase"]) {
      const button=ui("ev-play-"+key);
      button.disabled=![...take.options].some(option=>option.value===key);
      button.setAttribute("aria-pressed",String(take.value===key && !sound.paused));
    }
    ui("ev-pause").disabled=sound.paused;
  }
  for (const key of ["timing","phase"]) {
    ui("ev-play-"+key).addEventListener("click",()=>{
      if (take.value!==key) {
        take.value=key;
        take.dispatchEvent(new Event("change"));
      }
      sound.play().catch(()=>{});
    });
  }
  ui("ev-pause").addEventListener("click",()=>sound.pause());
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
