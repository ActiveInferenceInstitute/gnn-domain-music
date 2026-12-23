"""Censor terminal re-entry and decode an interior cut from native tempo marginals."""
from dataclasses import dataclass, replace

from coupled_midi.model import decode_tempo, masked_intervals
from coupled_midi.refined_tempo import plateau_frames
from coupled_midi.tempo_gate import HERE, finish_gate, load_gate_models, matrix_trace
from real_midi import engine
from real_midi.score import Tempo
from run import assignments, posterior_check, read_sections


CONNECTIONS = ["state>state", "state>tempo", "state>reentry", "gate>reentry", "edge>reentry", "edge>state", "state>cut"]
EQUATIONS = [
    "state[1] ~ Categorical(tempo_regime_prior)",
    "state[t] ~ DiscreteTransition(state[t-1], tempo_regime_transition)",
    "likelihood[t] = published_tempo_likelihood[t] * admitted_reentry_likelihood[t] * terminal_change_likelihood[t]",
    "cut[run] = weighted_median(interior_change_posterior[run])",
]


def load_recovery_models(directory=HERE / "models"):
    specs = load_gate_models(directory)
    sections, digest = read_sections(directory / "tempo_recovery.gnn.md")
    if (sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["GNNSection"] != ["BoundaryAwareTempoChain"]
            or sections["Connections"] != CONNECTIONS
            or sections["Equations"] != EQUATIONS):
        raise ValueError("Unexpected boundary-aware tempo graph")
    recovery = assignments(sections["InitialParameterization"])
    if (set(recovery) != {"terminal_change_weight", "interior_uniform_fraction"}
            or not 0 < recovery["terminal_change_weight"] <= 1
            or not 0 <= recovery["interior_uniform_fraction"] <= 1):
        raise ValueError("Invalid boundary-aware tempo parameters")
    specs["tempo_recovery"] = recovery | {"sha256": digest}
    return specs


def interior_runs(gate):
    """Windows are declared solely by available anchors and note cues."""
    case = gate.case
    eligible = plateau_frames(case, gate.published.specs["tempo_boundary"])
    return [
        (begin, end) for begin, end in masked_intervals(case.tempo["visible"])
        if begin in eligible and end in eligible and gate.status[begin] == "stable meter"
        and not any(frame in gate.applied for frame in range(begin, end))
    ]


def recovery_packet(gate, refined_spec, recovery_spec, runs):
    if not runs:
        return gate.tempo
    endings = {end for _, end in runs}
    admitted = gate.applied - endings
    original = gate.published.models[-1]
    reentry = refined_spec["reentry_emission_probability"]
    caution = [1, recovery_spec["terminal_change_weight"]]
    rows = [
        [value * (reentry[state % 2] if t in admitted else 1)
         * (caution[state % 2] if t in endings else 1)
         for state, value in enumerate(row)]
        for t, row in enumerate(original["likelihoods"])
    ]
    return engine.packet(original["prior"], original["transition"], rows)


@dataclass
class RecoveryCase:
    tempo: dict
    gate_case: object
    gate_fit: list
    runs: list
    reused: object
    spec: dict

    @property
    def models(self):
        return [] if self.reused is not None else [self.tempo]


def prepare_recovery(case, published_case, published_fit, capped_case, capped_fit, gate_case, gate_fit, specs):
    if case is not gate_case.case or published_case is not gate_case.published or capped_case is not gate_case.capped:
        raise ValueError("Tempo recovery received unpaired stage evidence")
    spec = specs["tempo_recovery"]
    runs = interior_runs(gate_case)
    tempo = recovery_packet(gate_case, specs["refined_tempo"], spec, runs)
    gate_native = gate_case.reused if gate_case.reused is not None else gate_fit[0]
    if tempo == gate_case.tempo:
        prior = gate_native
    elif tempo == capped_case.models[-1]:
        prior = capped_fit[-1]
    elif tempo == published_case.models[-1]:
        prior = published_fit[-1]
    else:
        prior = None
    return RecoveryCase(tempo, gate_case, gate_fit, runs, prior, spec)


def median_cut(change, begin, end, uniform):
    """First median of the conditional change mass and a uniform prior."""
    weights = change[begin:end]
    mass = sum(weights)
    if not mass:
        return begin + (end - begin - 1) // 2
    cumulative = 0
    for i, weight in enumerate(weights, begin):
        cumulative += (1 - uniform) * weight / mass + uniform / len(weights)
        if cumulative >= 0.5:
            return i
    return end - 1


def decode_recovered_tempo(recovery, posterior):
    gate = recovery.gate_case
    estimates, changes, cuts = decode_tempo(gate.published, posterior)
    runs = set(recovery.runs)
    cuts = [cut for cut in cuts if (cut["begin_frame"], cut["end_frame"]) not in runs]
    tempo = gate.case.tempo
    review = ["unchanged decision"] * len(posterior)
    for begin, end in recovery.runs:
        cut = median_cut(changes, begin, end, recovery.spec["interior_uniform_fraction"])
        left, right = tempo["truth"][begin - 1], tempo["truth"][end]
        estimates[begin:end] = [left if i < cut else right for i in range(begin, end)]
        cuts.append({"begin_frame": begin, "end_frame": end, "cut_frame": cut,
                     "posterior_change_probability": changes[cut],
                     "from_us_per_quarter": left, "to_us_per_quarter": right,
                     "rule": "interior posterior median"})
        review[begin:end] = ["interior-cut window"] * (end - begin)
        review[cut] = "selected interior cut"
        review[end] = "first visible sample · downweighted change"
    return estimates, changes, cuts, review


def finish_recovery(recovery, results):
    gate = recovery.gate_case
    observed, gated, detail = finish_gate(gate, recovery.gate_fit)
    if len(results) != len(recovery.models):
        raise ValueError("Wrong native result count for tempo recovery")
    native = recovery.reused if recovery.reused is not None else results[0]
    posterior = native["posterior"]
    error = posterior_check(recovery.tempo, posterior, tolerance=engine.AUDIT_TOLERANCE)
    estimates, changes, cuts, review = decode_recovered_tempo(recovery, posterior)
    score = gate.case.score
    pulse = gate.case.pulse
    events = engine.realize_clock(score.tempos, pulse, gate.case.tempo, estimates, Tempo,
                                  lambda event: event.us_per_quarter)
    result = replace(gated, tempos=events)
    detail["tempo"]["recovered"] = [event.us_per_quarter for event in engine.clock_series(events, pulse)]
    detail["tempo"]["recovered_events"] = [[event.tick, event.us_per_quarter] for event in events]
    detail["native_max_error"] = max(error, detail["native_max_error"])
    ends = {end for _, end in recovery.runs}
    detail["recovery"] = {
        "gnn_sha256": recovery.spec["sha256"], "tempo_native_error": error,
        "suppressed_reentry_frames": sorted(gate.witnessed - gate.applied),
        "terminal_reentry_frames": sorted(gate.applied & ends),
        "terminal_downweighted_frames": sorted(ends),
        "posterior_tempo_change_probability": changes, "plateau_cuts": sorted(cuts, key=lambda cut: cut["begin_frame"]),
    }
    trace_gate = replace(gate, tempo=recovery.tempo, applied=gate.applied - ends)
    trace = matrix_trace(trace_gate, posterior, changes)
    trace["recovery"] = review
    trace["recovery_applied"] = [label != "unchanged decision" for label in review]
    trace["summary"] = ("Boundary-aware GNN. Terminal samples retain visible tempo evidence but downweight the change regime "
                        "when only an interior cut is identifiable. Fixed native transition; virtual emission and posterior vary by pulse.")
    detail["matrix_trace"] = trace
    return observed, result, detail
