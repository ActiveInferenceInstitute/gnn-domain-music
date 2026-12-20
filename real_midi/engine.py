"""Bind the public-score GNN factors to the native RxInfer chain worker."""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace
from math import ceil, exp, log
from pathlib import Path
import random
from statistics import median
import sys

# This example shares the categorical worker and independent oracle with the
# original playable GNN example. Both folders travel together in the bundle.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "playback"))
from run import assignments, native_execute, posterior_check, read_sections
if __package__:
    from .score import Meter, Note, Tempo
else:
    from score import Meter, Note, Tempo


AUDIT_TOLERANCE = 1e-6


MODELS = {
    "polyphony": (
        "PolyphonicFactorialChain", ["state>state", "state>cue", "context>state"], [
            "state[1,l] ~ Categorical(prior)",
            "state[t,l] ~ DiscreteTransition(state[t-1,l], transition)",
            "cue[t,l] ~ DiscreteTransition(state[t,l], emission)",
            "likelihood[t,l] = observed_emission[t,l] * missing_context_likelihood[t,l]",
        ],
    ),
    "tempo": (
        "TempoChain", ["state>state", "state>cue"], [
            "state[1] ~ Categorical(log_tempo_prior)",
            "state[t] ~ DiscreteTransition(state[t-1], sticky_tempo_transition)",
            "cue[t] ~ NormalMeanVariance(log(bpm[state[t]]), observation_log_variance)",
        ],
    ),
    "meter": (
        "CyclicMeterChain", ["state>state", "state>signature", "state>accent"], [
            "state[1] ~ Categorical(uniform_signature_phase_prior)",
            "state[t] ~ DiscreteTransition(state[t-1], cyclic_meter_transition)",
            "signature[t] ~ Categorical(signature_confusion[state[t]])",
            "accent[t] ~ Bernoulli(accent_probability[phase_class(state[t])])",
        ],
    ),
}


def load_models(directory):
    specs = {}
    for name, (section, edges, equations) in MODELS.items():
        sections, digest = read_sections(directory / f"{name}.gnn.md")
        params = assignments(sections["InitialParameterization"])
        limit = params["max_frames"]
        variables = {"polyphony": ("state", "cue", "context"), "tempo": ("state", "cue"),
                     "meter": ("state", "signature", "accent")}[name]
        axis = f"{limit},{params['max_lanes']}" if name == "polyphony" else str(limit)
        variables = [f"{variable}[{axis},type={'float' if variable == 'context' or (name == 'tempo' and variable == 'cue') else 'int'}]"
                     for variable in variables]
        unit = "sixteenth_note" if name == "polyphony" else "eighth_note"
        if (sections["GNNVersionAndFlags"] != ["GNN v1"] or sections["GNNSection"] != [section]
                or edges != sections["Connections"] or equations != sections["Equations"]
                or sections["StateSpaceBlock"] != variables
                or sections["Time"] != ["Dynamic", "DiscreteTime", f"TimeUnit={unit}", f"ModelTimeHorizon={limit}"]):
            raise ValueError(f"Unsupported GNN graph or axes: {name}")
        specs[name] = params | {"sha256": digest}
    if (specs["tempo"]["steps_per_quarter"] != specs["meter"]["steps_per_quarter"]
            or specs["polyphony"]["steps_per_quarter"] % specs["tempo"]["steps_per_quarter"]):
        raise ValueError("Tempo and meter must share a pulse grid nested in the note grid")
    return specs


@dataclass(frozen=True)
class Grid:
    ppq: int
    end: int
    steps: int

    @property
    def size(self):
        return ceil(self.end * self.steps / self.ppq)

    def tick(self, frame):
        return min(self.end, round(frame * self.ppq / self.steps))

    def first_sample_at_or_after(self, tick):
        return min(self.size - 1, ceil(tick * self.steps / self.ppq))


@dataclass
class Case:
    score: object
    notes: Grid
    pulse: Grid
    truth: dict
    cues: dict
    active_lanes: list
    tempo: dict
    meter: dict
    meter_states: list
    tempo_candidates: list
    models: list


def normalize(values):
    total = sum(values)
    return [v / total for v in values]


def packet(prior, transition, likelihoods, emission=None):
    rows = [[v / max(row) for v in row] for row in likelihoods]
    if emission is None:
        emission = [[1.0] * len(prior)]
    return {"prior": prior, "transition": transition, "likelihoods": rows,
            "emission": emission, "cues": [None] * len(rows)}


def note_grid(score, grid):
    lanes = {}
    for note in score.notes:
        if note.channel == 9:
            continue
        key = (note.track, note.channel, note.pitch)
        values = lanes.setdefault(key, [0] * grid.size)
        start = min(grid.size - 1, round(note.start * grid.steps / grid.ppq))
        stop = min(grid.size, max(start + 1, round(note.stop * grid.steps / grid.ppq)))
        values[start] = 1
        for i in range(start + 1, stop):
            if not values[i]:
                values[i] = 2
    return dict(sorted(lanes.items()))


def clock_series(events, grid):
    ticks = [event.tick for event in events]
    return [events[bisect_right(ticks, grid.tick(i)) - 1] for i in range(grid.size)]


def allowed(i, grid, targets, profile, rng, dropout, radius):
    if not i:
        return True
    if profile == "dropout":
        return rng.random() >= dropout
    margin = radius * grid.ppq
    return all(abs(grid.tick(i) - tick) > margin for tick in targets)


def mask_inputs(truth, note_grid_, pulse_grid, score, targets, profile, rng):
    if profile not in ("dropout", "change_gap"):
        raise ValueError("Expected dropout or change_gap")
    cues = {}
    combined_targets = sorted(set(targets["tempo"] + targets["meter"]))
    if not combined_targets:
        combined_targets = [score.end // 2]
    for lane, values in truth.items():
        obscured = profile == "dropout" or rng.random() < 0.56
        cues[lane] = [
            value if not obscured or allowed(i, note_grid_, combined_targets, profile, rng, 0.20, 1.0)
            else None for i, value in enumerate(values)
        ]
    clocks = {}
    for name, series, get_value in (
        ("tempo", score.tempos, lambda e: e.us_per_quarter),
        ("meter", score.meters, lambda e: (e.numerator, e.denominator)),
    ):
        values = [get_value(e) for e in clock_series(series, pulse_grid)]
        centers = targets[name] or [score.end // 2]
        visible = [allowed(i, pulse_grid, centers, profile, rng, 0.20, 1.0) for i in range(pulse_grid.size)]
        clocks[name] = {"truth": values, "visible": visible}
    return cues, clocks


def polyphonic_packets(spec, cues, pulse_meter, ratio):
    active_lanes = [lane for lane, values in cues.items() if any(v in (1, 2) for v in values)]
    if len(active_lanes) > spec["max_lanes"]:
        raise ValueError("Polyphonic clip exceeds the GNN lane bound")
    activity = defaultdict(int)
    for (track, channel, pitch), values in cues.items():
        for i, value in enumerate(values):
            if value in (1, 2):
                activity[track, channel, pitch % 12, i] += 1

    current_meter = (4, 4)
    period = []
    for meter, visible in zip(pulse_meter["truth"], pulse_meter["visible"], strict=True):
        if visible:
            current_meter = meter
        period.extend([round(current_meter[0] * 4 * spec["steps_per_quarter"] / current_meter[1])] * ratio)

    output = []
    for lane in active_lanes:
        track, channel, pitch = lane
        values = cues[lane]
        likelihoods = []
        for i, value in enumerate(values):
            if value is not None:
                likelihoods.append(spec["emission"][value])
                continue
            weight = spec["register_octave_weight"] if activity[track, channel, pitch % 12, i] else 1
            row = [1.0, weight, weight]
            for adjacent in (i - period[i], i + period[i]):
                if 0 <= adjacent < len(values) and values[adjacent] in (1, 2):
                    row[values[adjacent]] *= spec["repetition_weight"]
            likelihoods.append(row)
        output.append(packet(spec["prior"], spec["transition"], likelihoods, spec["emission"]))
    return active_lanes, output


def log_weights(values, center, deviation, floor):
    exponents = [-0.5 * ((value - center) / deviation) ** 2 for value in values]
    mean_max = max(exponents)
    return [max(floor, exp(value - mean_max)) for value in exponents]


def tempo_packet(spec, tempo):
    values = [log(value) for value in spec["bpm"]]
    stay = spec["stay_probability"]
    jump = spec["jump_fraction"]
    columns = [
        [stay * (i == j) + (1 - stay) * ((1 - jump) * p + jump / len(values))
         for i, p in enumerate(normalize(log_weights(values, center, spec["local_log_sd"], spec["likelihood_floor"])))]
        for j, center in enumerate(values)
    ]
    likelihoods = [
        log_weights(values, log(60_000_000 / us), spec["observation_log_sd"], spec["likelihood_floor"]) if visible else [1] * len(values)
        for us, visible in zip(tempo["truth"], tempo["visible"], strict=True)
    ]
    return packet(normalize(log_weights(values, log(spec["prior_center_bpm"]), spec["prior_log_sd"], spec["likelihood_floor"])),
                  list(map(list, zip(*columns, strict=True))), likelihoods)


def meter_packet(spec, meter, cues, ratio, pulses):
    signatures = [tuple(value) for value in spec["signatures"]]
    lengths = [n * 4 * spec["steps_per_quarter"] // d for n, d in signatures]
    states = [(sig, phase) for sig, n in enumerate(lengths) for phase in range(n)]
    prior = [1 / (len(signatures) * lengths[sig]) for sig, _ in states]
    transitions = []
    for sig, phase in states:
        advance = (phase + 1) % lengths[sig]
        stay = spec["stay_probability"] if advance == 0 else 1 - spec["interior_change_probability"]
        switch = (1 - stay) / (len(signatures) - 1)
        transitions.append(normalize([
            spec["transition_floor"] + (stay if nxt == sig and nphase == advance else 0)
            + (switch if nxt != sig and nphase == 0 else 0) for nxt, nphase in states
        ]))
    likelihoods = []
    reliability = spec["signature_reliability"]
    for i in range(pulses):
        meter_value = meter["truth"][i]
        signature_seen = meter["visible"][i] and meter_value in signatures
        evidence = [value for lane in cues.values() for value in lane[i * ratio:(i + 1) * ratio]]
        accent = sum(value == 1 for value in evidence) >= spec["accent_min_attacks"]
        accent_seen = bool(evidence) and (accent or None not in evidence)
        row = []
        for sig, phase in states:
            denominator = signatures[sig][1]
            beat_length = max(1, 4 * spec["steps_per_quarter"] // denominator)
            cls = 0 if phase == 0 else 1 if phase % beat_length == 0 else 2
            accent_p = spec["accent_probability"][cls]
            prob = reliability if signatures[sig] == meter_value else (1 - reliability) / (len(signatures) - 1)
            row.append((prob if signature_seen else 1) * ((accent_p if accent else 1 - accent_p) if accent_seen else 1))
        likelihoods.append(row)
    return states, packet(prior, list(map(list, zip(*transitions, strict=True))), likelihoods)


def grids(score, specs):
    notes = Grid(score.ppq, score.end, specs["polyphony"]["steps_per_quarter"])
    pulse = Grid(score.ppq, score.end, specs["tempo"]["steps_per_quarter"])
    if (not notes.size or notes.size > specs["polyphony"]["max_frames"]
            or pulse.size > min(specs["tempo"]["max_frames"], specs["meter"]["max_frames"])
            or notes.steps > score.ppq):
        raise ValueError("Excerpt exceeds grid bounds")
    return notes, pulse


def build_case(score, specs, notes, pulse, truth, cues, clocks):
    ratio = notes.steps // pulse.steps
    active, packets = polyphonic_packets(specs["polyphony"], cues, clocks["meter"], ratio)
    meter_states, meter_model = meter_packet(specs["meter"], clocks["meter"], {lane: cues[lane] for lane in active}, ratio, pulse.size)
    packets.extend([tempo_packet(specs["tempo"], clocks["tempo"]), meter_model])
    signatures = [tuple(s) for s in specs["meter"]["signatures"]]
    return Case(score, notes, pulse, truth, cues, active, clocks["tempo"], clocks["meter"],
                [signatures[sig] for sig, _ in meter_states],
                [round(60_000_000 / bpm) for bpm in specs["tempo"]["bpm"]], packets)


def prepare(score, specs, targets, profile, seed):
    notes, pulse = grids(score, specs)
    truth = note_grid(score, notes)
    cues, clocks = mask_inputs(truth, notes, pulse, score, targets, profile, random.Random(seed))
    return build_case(score, specs, notes, pulse, truth, cues, clocks)


def prepare_observed(score, specs, gaps):
    """Interpret explicit half-open source-tick intervals as missing evidence."""
    notes, pulse = grids(score, specs)
    if set(gaps) - {"notes", "tempo", "meter"}:
        raise ValueError("Gap keys must be notes, tempo or meter")
    for intervals in gaps.values():
        for start, end in intervals:
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= score.end:
                raise ValueError("Gap intervals must be valid [start, stop] source ticks")

    def hits(grid, i, key):
        left, right = grid.tick(i), grid.tick(i + 1)
        if key == "notes":
            # An attack is assigned to its nearest grid tick, so mask the
            # full half-step neighborhood that could contribute to that bin.
            left -= grid.ppq / (2 * grid.steps)
            right -= grid.ppq / (2 * grid.steps)
            if i == grid.size - 1:
                right = grid.end
        return any(a < right and left < b for a, b in gaps.get(key, []))

    states = note_grid(score, notes)
    cues = {lane: [None if hits(notes, i, "notes") else state for i, state in enumerate(row)]
            for lane, row in states.items()}
    clocks = {}
    for key, events, get_value in (
        ("tempo", score.tempos, lambda e: e.us_per_quarter),
        ("meter", score.meters, lambda e: (e.numerator, e.denominator)),
    ):
        clocks[key] = {"truth": [get_value(e) for e in clock_series(events, pulse)],
                       "visible": [not hits(pulse, i, key) for i in range(pulse.size)]}
        if not clocks[key]["visible"][0]:
            # MIDI requires an initial map. Replace an unavailable input
            # annotation with the SMF default in the degraded projection.
            clocks[key]["truth"][0] = 500000 if key == "tempo" else (4, 4)
    return build_case(score, specs, notes, pulse, states, cues, clocks)


def infer_batch(models):
    return native_execute({"seed": 6247, "models": models})


def pick(probabilities):
    return max(range(len(probabilities)), key=probabilities.__getitem__)


def realize_notes(case, decoded):
    velocities = defaultdict(list)
    for note in case.score.notes:
        lane = note.track, note.channel, note.pitch
        frame = min(case.notes.size - 1, round(note.start * case.notes.steps / case.notes.ppq))
        if lane in case.cues and case.cues[lane][frame] == 1:
            velocities[lane].append(note.velocity)
    notes = []
    for lane, values in decoded.items():
        start = None
        velocity = round(median(velocities[lane])) if velocities[lane] else 74
        for i, value in enumerate(values + [0]):
            if start is not None and value in (0, 1):
                begin, end = case.notes.tick(start), case.notes.tick(i)
                if end > begin:
                    notes.append(Note(*lane, begin, end, velocity))
                start = None
            if start is None and value in (1, 2):
                start = i
    return tuple(sorted(notes, key=lambda n: (n.start, n.track, n.channel, n.pitch, n.stop)))


def realize_clock(source, grid, evidence, estimates, build, value):
    visible = evidence["visible"]
    clock = {event.tick: value(event) for event in source if visible[grid.first_sample_at_or_after(event.tick)]}
    for i, (observed, known) in enumerate(zip(evidence["truth"], visible, strict=True)):
        if known and i and not visible[i - 1]:
            clock.setdefault(grid.tick(i), observed)
        elif not known and estimates is not None:
            clock[grid.tick(i)] = estimates[i]
    if 0 not in clock:
        clock[0] = evidence["truth"][0]
    entries = []
    for tick, metronome in sorted(clock.items()):
        if not entries or value(entries[-1]) != metronome:
            entries.append(build(tick, metronome))
    return tuple(entries)


def finish(case, results):
    posteriors = [result["posterior"] for result in results]
    errors = [posterior_check(model, posterior, tolerance=AUDIT_TOLERANCE)
              for model, posterior in zip(case.models, posteriors, strict=True)]
    decoded = dict(zip(case.active_lanes, posteriors[:-2], strict=True))
    repaired = {
        lane: [value if value is not None else pick(decoded[lane][i]) if lane in decoded else 0
               for i, value in enumerate(values)]
        for lane, values in case.cues.items()
    }
    tempo = [case.tempo_candidates[pick(p)] for p in posteriors[-2]]
    meter = [max(beliefs, key=beliefs.get)
             for beliefs in meter_marginals(case, posteriors[-1])]
    return materialize(case, repaired, tempo, meter, max(errors))


def meter_marginals(case, posteriors):
    distributions = []
    for posterior in posteriors:
        beliefs = defaultdict(float)
        for signature, probability in zip(case.meter_states, posterior, strict=True):
            beliefs[signature] += probability
        distributions.append(dict(beliefs))
    return distributions


def materialize(case, repaired, tempo, meter, max_error):
    baseline = {lane: [value or 0 for value in values] for lane, values in case.cues.items()}

    def realize(notes, tempo_estimates, meter_estimates):
        return replace(case.score, notes=realize_notes(case, notes),
                       tempos=realize_clock(case.score.tempos, case.pulse, case.tempo, tempo_estimates,
                                            Tempo, lambda event: event.us_per_quarter),
                       meters=realize_clock(case.score.meters, case.pulse, case.meter, meter_estimates,
                                            lambda tick, sig: Meter(tick, *sig),
                                            lambda event: (event.numerator, event.denominator)))

    observed = realize(baseline, None, None)
    recovered = realize(repaired, tempo, meter)

    def trace(evidence, before, after, get_value, reference_events):
        return {
            **evidence,
            "ticks": [case.pulse.tick(i) for i in range(case.pulse.size)],
            "observed": [get_value(e) for e in clock_series(before, case.pulse)],
            "recovered": [get_value(e) for e in clock_series(after, case.pulse)],
            "source_events": [[e.tick, get_value(e)] for e in reference_events],
            "observed_events": [[e.tick, get_value(e)] for e in before],
            "recovered_events": [[e.tick, get_value(e)] for e in after],
        }

    def stringify(mapping):
        return {":".join(map(str, lane)): values for lane, values in mapping.items()}

    def projected(score):
        cells = note_grid(score, case.notes)
        return stringify({lane: cells.get(lane, [0] * case.notes.size) for lane in case.truth})

    report = {
        "native_max_error": max_error,
        "note": {"step_per_quarter": case.notes.steps, "truth": stringify(case.truth),
                 "observed": stringify(case.cues), "baseline": projected(observed),
                 "recovered": projected(recovered)},
        "tempo": trace(case.tempo, observed.tempos, recovered.tempos,
                       lambda e: e.us_per_quarter, case.score.tempos),
        "meter": trace(case.meter, observed.meters, recovered.meters,
                       lambda e: (e.numerator, e.denominator), case.score.meters),
    }
    return observed, recovered, report
