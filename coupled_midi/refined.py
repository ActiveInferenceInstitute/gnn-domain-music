"""Duration-aware decision on RxInfer marginals and refined tempo recovery."""
from dataclasses import dataclass
from pathlib import Path

from coupled_midi import model
from real_midi import engine
from run import assignments, posterior_check, read_sections

HERE = Path(__file__).resolve().parent

ATTACK_EQUATIONS = [
    "population_transition = normalize_columns(pool_prior_count * base_transition + visible_population_counts)",
    "lane_transition[l] = normalize_columns(lane_prior_count * population_transition + visible_lane_counts[l])",
    "state[1,l] ~ Categorical(refined_note_regime_prior)",
    "state[t,l] ~ DiscreteTransition(state[t-1,l], refined_note_regime_transition[l])",
    "likelihood[t,l] = published_attack_likelihood[t,l]",
    "decision[l] = argmax_path(sum_t posterior_cell_utility[t,l])",
]


def load_attack_spec(directory=HERE / "models"):
    sections, sha = read_sections(directory / "refined_attack.gnn.md")
    parameters = assignments(sections["InitialParameterization"])
    if (sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["GNNSection"] != ["DurationAwareAttackChain"]
            or sections["Equations"] != ATTACK_EQUATIONS
            or sections["Connections"] != ["state>state", "state>own", "state>peer", "motif>state", "state>decision"]):
        raise ValueError("Unexpected refined note graph")
    if (set(parameters) != {"pool_prior_count", "lane_prior_count", "attack_gain", "activity_threshold",
                            "attack_threshold", "attack_weight", "new_onset_cost", "reattack_cost"}
            or len(parameters["attack_gain"]) != 2
            or min(parameters["attack_gain"]) <= 0
            or min(parameters[key] for key in ("pool_prior_count", "lane_prior_count", "attack_weight")) <= 0
            or min(parameters[key] for key in ("new_onset_cost", "reattack_cost")) < 0
            or any(not 0 < parameters[key] < 1 for key in ("activity_threshold", "attack_threshold"))):
        raise ValueError("Invalid duration-aware model parameters")
    return parameters | {"sha256": sha}


def load_refined_models(directory=HERE / "models"):
    from coupled_midi.refined_tempo import load_tempo_spec

    return {
        "refined_attack": load_attack_spec(directory),
        "refined_tempo": load_tempo_spec(directory / "refined_tempo.gnn.md"),
    }


def visible_transition_counts(cues):
    counts = [[0, 0, 0] for _ in range(3)]
    for left, right in zip(cues, cues[1:]):
        if left is not None and right is not None:
            counts[right][left] += 1
    return counts


def smooth_transition(parent, observations, pseudo):
    columns = [
        engine.normalize([pseudo * parent[state][previous] + observations[state][previous] for state in range(3)])
        for previous in range(3)
    ]
    return model.columns_as_rows(columns)


def prepare_attack_models(case, published, spec):
    counts = [visible_transition_counts(case.cues[lane]) for lane in case.active_lanes]
    total = [[sum(c[i][j] for c in counts) for j in range(3)] for i in range(3)]
    base = published.specs["polyphony"]
    population = smooth_transition(base["transition"], total, spec["pool_prior_count"])
    attack = published.specs["attack"] | {"attack_gain": spec["attack_gain"]}
    models = []
    for lane_counts, previous in zip(counts, published.models[:-1], strict=True):
        transition = smooth_transition(population, lane_counts, spec["lane_prior_count"])
        _, prior, chain = model.note_prior_and_transition(base | {"transition": transition}, attack)
        models.append(engine.packet(prior, chain, previous["likelihoods"]))
    return models


def decode_lane(cues, posteriors, spec):
    """Choose a coherent note path by maximizing posterior expected utility."""
    invalid = float("-inf")
    accumulated = [0.0, invalid, invalid]
    backpointers = []
    for i, (cue, posterior) in enumerate(zip(cues, posteriors, strict=True)):
        _, attack, sustain = model.collapse_regime(posterior)
        active = attack + sustain - spec["activity_threshold"]
        attack_delta = spec["attack_weight"] * (attack - spec["attack_threshold"])
        scores, links = [invalid] * 3, [0] * 3
        for state in range(3) if cue is None else (cue,):
            utility = 0 if state == 0 or cue is not None else active
            if state == 1 and cue is None:
                utility += attack_delta
            for previous, prefix in enumerate(accumulated):
                constrained = cue is None or (i and cues[i - 1] is None)
                if previous == 0 and state == 2 and constrained:
                    continue
                penalty = 0
                if state == 1 and cue is None:
                    penalty = spec["new_onset_cost"] if previous == 0 else spec["reattack_cost"]
                score = prefix + utility - penalty
                if score > scores[state]:
                    scores[state] = score
                    links[state] = previous
        if max(scores) == invalid:
            raise ValueError(f"No admissible note path at frame {i}")
        accumulated = scores
        backpointers.append(links)
    path = [engine.pick(accumulated)]
    for links in reversed(backpointers[1:]):
        path.append(links[path[-1]])
    return list(reversed(path))


@dataclass
class RefinedCase:
    baseline: engine.Case
    meter: list
    models: list
    specs: dict
    tempo_auxiliary: object


def prepare_refined(case, baseline_fit, published_case, published_fit, specs):
    from coupled_midi.refined_tempo import prepare_tempo

    del baseline_fit, published_fit  # only first-stage cue evidence enters the model
    models = prepare_attack_models(case, published_case, specs["refined_attack"])
    tempo, auxiliary = prepare_tempo(case, published_case, specs["refined_tempo"])
    models.append(tempo)
    return RefinedCase(case, published_case.meter, models, specs, auxiliary)


def finish_refined(case, results):
    from coupled_midi.refined_tempo import decode_refined_tempo

    original = case.baseline
    posteriors = [result["posterior"] for result in results]
    errors = [posterior_check(spec, posterior, tolerance=engine.AUDIT_TOLERANCE)
              for spec, posterior in zip(case.models, posteriors, strict=True)]
    lanes = dict(zip(original.active_lanes, posteriors[:-1], strict=True))
    spec = case.specs["refined_attack"]
    repaired = {
        lane: decode_lane(cues, lanes[lane], spec) if lane in lanes
        else [state or 0 for state in cues]
        for lane, cues in original.cues.items()
    }
    tempo, evidence = decode_refined_tempo(case.tempo_auxiliary, posteriors[-1])
    meter = [max(value, key=value.get) for value in case.meter]
    observed, recovered, details = engine.materialize(original, repaired, tempo, meter, max(errors))
    details["refined"] = {"attack_gnn_sha256": spec["sha256"], **evidence}
    return observed, recovered, details
