"""Conservative posterior decisions with visible sustain anchors."""
from dataclasses import replace
from pathlib import Path

from coupled_midi import model
from coupled_midi.refined import finish_refined, load_refined_models, prepare_refined
from real_midi import engine
from run import assignments, read_sections

HERE = Path(__file__).resolve().parent
EQUATIONS = [
    "anchor[t,l] = max(left_active[l] / left_distance[t,l], right_sustain[l] / right_distance[t,l])",
    "active_utility[t,l] = p_active[t,l] - activity_threshold + continuation_bonus * anchor[t,l]",
    "attack_utility[t,l] = active_utility[t,l] + attack_weight * (p_attack[t,l] - attack_threshold) - onset_cost[t,l]",
    "decision[l] = argmax_path(sum_t guarded_cell_utility[t,l])",
]


def load_guarded_models(directory=HERE / "models"):
    models = load_refined_models(directory)
    sections, sha = read_sections(directory / "guarded_attack.gnn.md")
    if (sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["GNNSection"] != ["GuardedDurationDecision"]
            or sections["Connections"] != ["posterior>decision", "cue>decision"]
            or sections["Equations"] != EQUATIONS):
        raise ValueError("Unexpected guarded note decision graph")
    models["guarded_attack"] = assignments(sections["InitialParameterization"]) | {"sha256": sha}
    return models


def anchoring(cues):
    weights = [0.0] * len(cues)
    for begin, end in model.masked_intervals([value is not None for value in cues]):
        left = begin > 0 and cues[begin - 1] in (1, 2)
        right = end < len(cues) and cues[end] == 2
        for i in range(begin, end):
            weights[i] = max(1 / (1 + i - begin) if left else 0, 1 / (end - i) if right else 0)
    return weights


def decode_guarded(cues, marginals, spec):
    invalid = float("-inf")
    scores = [0.0, invalid, invalid]
    pointers = []
    for i, (cue, row, anchor) in enumerate(zip(cues, marginals, anchoring(cues), strict=True)):
        _, attack, sustain = model.collapse_regime(row)
        active = attack + sustain - spec["activity_threshold"] + spec["continuation_bonus"] * anchor
        attack_delta = spec["attack_weight"] * (attack - spec["attack_threshold"])
        next_scores, links = [invalid] * 3, [0] * 3
        for state in range(3) if cue is None else (cue,):
            utility = 0 if not state or cue is not None else active + (attack_delta if state == 1 else 0)
            constrained = cue is None or (i and cues[i - 1] is None)
            for previous, prefix in enumerate(scores):
                if state == 2 and previous == 0 and constrained:
                    continue
                cost = 0.0
                if cue is None and state == 1:
                    cost = spec["new_onset_cost"] if previous == 0 else spec["reattack_cost"]
                    if attack < spec["low_attack_probability"]:
                        cost += spec["low_attack_cost"]
                total = prefix + utility - cost
                if total > next_scores[state]:
                    next_scores[state], links[state] = total, previous
        if max(next_scores) == invalid:
            raise ValueError(f"No guarded path at frame {i}")
        pointers.append(links)
        scores = next_scores
    path = [engine.pick(scores)]
    for links in reversed(pointers[1:]):
        path.append(links[path[-1]])
    return list(reversed(path))


def prepare_guarded(case, baseline_fit, previous_case, previous_fit, specs):
    return prepare_refined(case, baseline_fit, previous_case, previous_fit, specs)


def finish_guarded(case, results):
    # The same native tempo/notes are audited by finish_refined. Replace
    # only the note decision and its editable projection.
    observed, outside, detail = finish_refined(case, results)
    original = case.baseline
    beliefs = dict(zip(original.active_lanes, (result["posterior"] for result in results[:-1]), strict=True))
    guard = case.specs["guarded_attack"]
    notes = {lane: decode_guarded(cues, beliefs[lane], guard) if lane in beliefs
             else [state or 0 for state in cues] for lane, cues in original.cues.items()}
    recovered = replace(outside, notes=engine.realize_notes(original, notes))
    cells = engine.note_grid(recovered, original.notes)
    detail["note"]["recovered"] = {
        ":".join(map(str, lane)): cells.get(lane, [0] * original.notes.size) for lane in original.truth
    }
    detail["guarded_gnn_sha256"] = guard["sha256"]
    return observed, recovered, detail
