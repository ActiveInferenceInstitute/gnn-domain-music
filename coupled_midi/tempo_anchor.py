"""Extend the tempo-recovery graph to a single visible anchor at score end."""
from dataclasses import dataclass, replace
from math import log

from coupled_midi.model import masked_intervals
from coupled_midi.tempo_gate import HERE
from coupled_midi.tempo_recovery import finish_recovery, load_recovery_models, recovery_packet
from run import assignments, read_sections

CONNECTIONS = ["state>state", "state>tempo", "meter>edge", "edge>state", "state>cut"]
EQUATIONS = [
    "state[1] ~ Categorical(tempo_regime_prior)",
    "state[t] ~ DiscreteTransition(state[t-1], tempo_regime_transition)",
    "terminal_support[run] = one_visible_terminal_tempo(run) * stable_left_tempo(run) * equal_visible_meter(run)",
    "likelihood[t] = boundary_recovery_likelihood[t] * terminal_anchor_factor[t]",
    "cut[run] = weighted_median(interior_change_posterior[run])",
]


def load_anchor_models(directory=HERE / "models"):
    specs = load_recovery_models(directory)
    sections, digest = read_sections(directory / "tempo_anchor.gnn.md")
    if (sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["GNNSection"] != ["TerminalAnchorTempoChain"]
            or sections["Connections"] != CONNECTIONS
            or sections["Equations"] != EQUATIONS):
        raise ValueError("Unexpected terminal-anchor tempo graph")
    anchors = assignments(sections["InitialParameterization"])
    if (set(anchors) != {"left_anchor_count", "right_terminal_anchor_count"}
            or type(anchors["left_anchor_count"]) is not int or anchors["left_anchor_count"] < 2
            or anchors["right_terminal_anchor_count"] != 1):
        raise ValueError("Invalid terminal-anchor policy")
    specs["tempo_anchor"] = anchors | {"sha256": digest}
    return specs


def terminal_anchor_runs(case, prior_spec, anchor_spec):
    tempo = case.tempo
    meter = case.meter
    size = len(tempo["visible"])
    left_count = anchor_spec["left_anchor_count"]
    right_count = anchor_spec["right_terminal_anchor_count"]
    tolerance = prior_spec["anchor_stability_log_tolerance"]
    span = prior_spec["strong_anchor_log_span"]
    runs = []
    blind = []
    for begin, end in masked_intervals(tempo["visible"]):
        if end == size:
            blind.append((begin, end))
        if size - end != right_count or begin < left_count:
            continue
        left = range(begin - left_count, begin)
        anchors = [*left, end]
        if not all(tempo["visible"][i] and meter["visible"][i] for i in anchors):
            continue
        left_rate = tempo["truth"][begin - 1]
        right_rate = tempo["truth"][end]
        if any(abs(log(tempo["truth"][i] / left_rate)) > tolerance for i in left):
            continue
        if abs(log(left_rate / right_rate)) < span:
            continue
        if len({tuple(meter["truth"][i]) for i in anchors}) == 1:
            runs.append((begin, end))
    return runs, blind


@dataclass
class AnchorCase:
    recovery: object
    added_runs: list
    terminal_blind_runs: list
    sha256: str
    source: str

    @property
    def models(self):
        return self.recovery.models

    @property
    def tempo(self):
        return self.recovery.tempo

    @property
    def reused(self):
        return self.recovery.reused


def prepare_anchor(case, published_case, published_fit, capped_case, capped_fit,
                   gate_case, gate_fit, recovery_case, recovery_fit, specs):
    if case is not gate_case.case or recovery_case.gate_case is not gate_case:
        raise ValueError("Terminal anchors require the paired score and tempo cascade")
    spec = specs["tempo_anchor"]
    extra, blind = terminal_anchor_runs(case, published_case.specs["tempo_boundary"], spec)
    if not extra:
        native = recovery_case.reused if recovery_case.reused is not None else recovery_fit[0]
        return AnchorCase(replace(recovery_case, reused=native), extra, blind, spec["sha256"], "previous recovery graph")
    runs = sorted(set(recovery_case.runs).union(extra))
    tempo = recovery_packet(gate_case, specs["refined_tempo"], recovery_case.spec, runs)
    if tempo == recovery_case.tempo:
        native = recovery_case.reused if recovery_case.reused is not None else recovery_fit[0]
        source = "previous recovery graph"
    elif tempo == published_case.models[-1]:
        native, source = published_fit[-1], "published tempo graph"
    elif tempo == capped_case.models[-1]:
        native, source = capped_fit[-1], "capped tempo graph"
    elif tempo == gate_case.tempo:
        native = gate_case.reused if gate_case.reused is not None else gate_fit[0]
        source = "meter-gated tempo graph"
    else:
        native, source = None, "native terminal-anchor tempo graph"
    recovery = replace(recovery_case, tempo=tempo, runs=runs, reused=native)
    return AnchorCase(recovery, extra, blind, spec["sha256"], source)


def finish_anchor(anchor, results):
    observed, recovered, detail = finish_recovery(anchor.recovery, results)
    endpoints = [end for _, end in anchor.added_runs]
    detail["anchor"] = {
        "gnn_sha256": anchor.sha256,
        "added_runs": anchor.added_runs,
        "terminal_blind_runs": anchor.terminal_blind_runs,
        "terminal_anchor_frames": endpoints,
        "tempo_source": anchor.source,
    }
    trace = detail["matrix_trace"]
    trace["summary"] = ("Terminal-anchor GNN. A single visible tempo sample at excerpt end "
                        "can anchor the right side without a second sample. Two consistent left samples "
                        "and matching visible meter are required. Native emissions and posteriors follow the pulse.")
    for frame in endpoints:
        trace["recovery"][frame] = "single right tempo anchor"
    return observed, recovered, detail
