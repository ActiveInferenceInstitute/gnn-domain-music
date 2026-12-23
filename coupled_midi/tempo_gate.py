"""Gate rest-to-attack tempo evidence around known or uncertain meter changes."""
from dataclasses import dataclass, replace
from pathlib import Path

from coupled_midi.capped import finish_capped, load_capped_models
from coupled_midi.model import decode_tempo, masked_intervals
from coupled_midi.refined_tempo import plateau_frames, reentry_frames
from real_midi import engine
from real_midi.score import Tempo
from run import assignments, posterior_check, read_sections

HERE = Path(__file__).resolve().parent
CONNECTIONS = ["state>state", "state>tempo", "state>boundary", "state>reentry", "meter>gate", "gate>reentry"]
EQUATIONS = [
    "state[1] ~ Categorical(tempo_regime_prior)",
    "state[t] ~ DiscreteTransition(state[t-1], tempo_regime_transition)",
    "tempo[t] ~ NormalMeanVariance(log(bpm[rate(state[t])]), cue_log_variance)",
    "boundary[t] ~ Bernoulli(boundary_emission_probability[regime(state[t])])",
    "gate[t] = stable_visible_meter_anchors(masked_tempo_run[t])",
    "reentry[t] ~ Bernoulli(reentry_emission_probability[regime(state[t])])",
    "likelihood[t] = published_tempo_likelihood[t] * gated_reentry_likelihood[t]",
]


def load_gate_models(directory=HERE / "models"):
    specs = load_capped_models(directory)
    sections, digest = read_sections(directory / "tempo_gate.gnn.md")
    if (sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["GNNSection"] != ["MeterGatedTempoChain"]
            or sections["Connections"] != CONNECTIONS
            or sections["Equations"] != EQUATIONS):
        raise ValueError("Unsupported meter-gated tempo graph")
    gate = assignments(sections["InitialParameterization"])
    if (set(gate) != {"meter_anchor_count", "meter_anchor_radius_pulses"}
            or any(type(value) is not int for value in gate.values())
            or not 1 <= gate["meter_anchor_count"] <= gate["meter_anchor_radius_pulses"] <= 16):
        raise ValueError("Invalid meter anchor support")
    specs["tempo_gate"] = gate | {"sha256": digest}
    return specs


def run_meter_status(meter, begin, end, spec):
    """Read only the closest witnessed signatures outside a hidden tempo run."""
    size = len(meter["visible"])
    count = spec["meter_anchor_count"]
    radius = spec["meter_anchor_radius_pulses"]

    def anchors(indices):
        return [tuple(meter["truth"][i]) for i in indices if meter["visible"][i]][:count]

    left = anchors(range(begin - 1, max(-1, begin - radius - 1), -1))
    right = anchors(range(end, min(size, end + radius)))
    if len(left) < count or len(right) < count:
        return "meter anchors unavailable"
    if len(set(left)) != 1 or len(set(right)) != 1:
        return "meter anchors ambiguous"
    return "stable meter" if left[0] == right[0] else "meter change"


def gated_packet(case, published, refined_spec, gate_spec):
    graph = published.models[-1]
    status = ["no tempo gap"] * case.pulse.size
    stable = set()
    for begin, end in masked_intervals(case.tempo["visible"]):
        label = run_meter_status(case.meter, begin, end, gate_spec)
        support = range(begin, min(case.pulse.size, end + 1))
        for frame in support:
            status[frame] = label
        if label == "stable meter":
            stable.update(support)
    witnessed = reentry_frames(case, refined_spec) & plateau_frames(case, published.specs["tempo_boundary"])
    applied = witnessed & stable
    if applied:
        probabilities = refined_spec["reentry_emission_probability"]
        likelihoods = [
            [value * probabilities[state % 2] for state, value in enumerate(row)] if i in applied else row
            for i, row in enumerate(graph["likelihoods"])
        ]
        graph = engine.packet(graph["prior"], graph["transition"], likelihoods)
    return graph, status, witnessed, applied


@dataclass
class GateCase:
    case: object
    published: object
    capped: object
    capped_fit: list
    tempo: dict
    reused: object
    source: str
    status: list
    witnessed: set
    applied: set
    sha256: str

    @property
    def models(self):
        return [] if self.reused is not None else [self.tempo]


def prepare_gate(case, published_case, published_fit, capped_case, capped_fit, spec):
    tempo, status, witness, applied = gated_packet(case, published_case, spec["refined_tempo"], spec["tempo_gate"])
    if tempo == capped_case.models[-1]:
        reused, source = capped_fit[-1], "capped tempo graph"
    elif tempo == published_case.models[-1]:
        reused, source = published_fit[-1], "published tempo graph"
    else:
        reused, source = None, "gated tempo graph"
    return GateCase(case, published_case, capped_case, capped_fit, tempo, reused, source,
                    status, witness, applied, spec["tempo_gate"]["sha256"])


def matrix_trace(gate, posterior, change):
    rates = gate.published.tempo_rates
    labels = [f"{60_000_000 / tempo:.2f} BPM" for tempo in rates]
    regimes = list(gate.published.specs["tempo_boundary"]["regime_labels"])
    # playback/infer.jl encodes L as [L/2, 1 - L/2] with row 0 observed.
    first_rows = [[weight / 2 for weight in row] for row in gate.tempo["likelihoods"]]
    return {
        "ticks": [gate.case.pulse.tick(i) for i in range(gate.case.pulse.size)],
        "transition": gate.tempo["transition"],
        "emission": [[first, [1 - value for value in first]] for first in first_rows],
        "posterior": [[row[::2], row[1::2]] for row in posterior],
        "state_labels": [f"{rate} · {regime}" for rate in labels for regime in regimes],
        "rate_labels": labels, "regimes": regimes, "observed_row": 0,
        "gate": gate.status,
        "reentry": [i in gate.witnessed for i in range(len(posterior))],
        "reentry_applied": [i in gate.applied for i in range(len(posterior))],
        "change_probability": change,
        "summary": ("The dashboard always shows the meter-gated model. The audition can switch takes. "
                    "Transition columns describe the prior next-state probabilities. Emissions are normalized virtual evidence. "
                    "The cue-weighted transition is a derived, column-normalized likelihood view."),
    }


def finish_gate(gate, gate_results):
    observed, capped, detail = finish_capped(gate.capped, gate.capped_fit)
    if len(gate_results) != len(gate.models):
        raise ValueError("Wrong native result count for the gated tempo graph")
    native = gate.reused if gate.reused is not None else gate_results[0]
    posterior = native["posterior"]
    error = posterior_check(gate.tempo, posterior, tolerance=engine.AUDIT_TOLERANCE)
    estimate, change, cuts = decode_tempo(gate.published, posterior)
    score = gate.case.score
    allocator = gate.case.pulse
    tempo = engine.realize_clock(score.tempos, allocator, gate.case.tempo, estimate, Tempo,
                                 lambda event: event.us_per_quarter)
    result = replace(capped, tempos=tempo)
    detail["tempo"]["recovered"] = [event.us_per_quarter for event in engine.clock_series(tempo, allocator)]
    detail["tempo"]["recovered_events"] = [[event.tick, event.us_per_quarter] for event in tempo]
    detail["native_max_error"] = max(error, detail["native_max_error"])
    detail["gate"] = {"gnn_sha256": gate.sha256, "tempo_source": gate.source, "tempo_native_error": error,
                      "status": gate.status, "reentry_frames": sorted(gate.witnessed),
                      "applied_reentry_frames": sorted(gate.applied), "posterior_tempo_change_probability": change,
                      "plateau_cuts": cuts}
    detail["matrix_trace"] = matrix_trace(gate, posterior, change)
    return observed, result, detail
