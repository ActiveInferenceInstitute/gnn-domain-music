"""Capped attack decisions from refined RxInfer marginals."""
from dataclasses import dataclass, replace

from coupled_midi import model
from coupled_midi.guarded import anchoring
from coupled_midi.refined import HERE, finish_refined, load_refined_models, prepare_refined
from real_midi import engine
from run import assignments, read_sections

EQUATIONS = [
    "anchor[t,l] = max(left_active[l] / left_distance[t,l], right_sustain[l] / right_distance[t,l])",
    "active_utility[t,l] = p_active[t,l] - activity_threshold + continuation_bonus * anchor[t,l]",
    "attack_utility[t,l] = active_utility[t,l] + attack_weight * (p_attack[t,l] - attack_threshold) - onset_cost[t,l]",
    "admissible_attack[t,l] = published_rendered_attack[t,l]",
    "decision[l] = argmax_admissible_path(sum_t capped_cell_utility[t,l])",
]


def load_capped_models(directory=HERE / "models"):
    specs = load_refined_models(directory)
    sections, sha = read_sections(directory / "capped_attack.gnn.md")
    if (sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["GNNSection"] != ["CappedDurationDecision"]
            or sections["Connections"] != ["posterior>decision", "published>decision", "cue>decision"]
            or sections["Equations"] != EQUATIONS):
        raise ValueError("Unexpected capped note graph")
    specs["capped_attack"] = assignments(sections["InitialParameterization"]) | {"sha256": sha}
    return specs


def decode_capped(cues, posteriors, proposed, spec):
    invalid = float("-inf")
    scores = [0.0, invalid, invalid]
    pointers = []
    for cue, row, proposal, anchor in zip(cues, posteriors, proposed, anchoring(cues), strict=True):
        _, attack, sustain = model.collapse_regime(row)
        active = sustain + attack - spec["activity_threshold"] + spec["continuation_bonus"] * anchor
        next_scores, links = [invalid] * 3, [0] * 3
        allowed = (cue,) if cue is not None else (0, 1, 2) if proposal == 1 else (0, 2)
        for state in allowed:
            for previous, prefix in enumerate(scores):
                if cue is None and previous == 0 and state == 2:
                    continue
                utility = 0.0 if cue is not None or state == 0 else active
                if cue is None and state == 1:
                    cost = spec["new_onset_cost"] if previous == 0 else spec["reattack_cost"]
                    utility += spec["attack_weight"] * (attack - spec["attack_threshold"]) - cost
                total = prefix + utility
                if total > next_scores[state]:
                    next_scores[state], links[state] = total, previous
        if max(next_scores) == invalid:
            raise ValueError("No admissible capped note path")
        scores = next_scores
        pointers.append(links)
    path = [engine.pick(scores)]
    for links in reversed(pointers[1:]):
        path.append(links[path[-1]])
    return list(reversed(path))


@dataclass
class CappedCase:
    refined: object
    published: dict

    @property
    def models(self):
        return self.refined.models


def prepare_capped(case, baseline_fit, previous_case, previous_fit, specs):
    _, published_score, _ = model.finish_pair(previous_case, previous_fit)
    refined = prepare_refined(case, baseline_fit, previous_case, previous_fit, specs)
    return CappedCase(refined, engine.note_grid(published_score, case.notes))


def finish_capped(case, results):
    observed, outside, detail = finish_refined(case.refined, results)
    original = case.refined.baseline
    beliefs = dict(zip(original.active_lanes, (result["posterior"] for result in results[:-1]), strict=True))
    spec = case.refined.specs["capped_attack"]
    empty = [0] * original.notes.size
    notes = {
        lane: decode_capped(cues, beliefs[lane], case.published.get(lane, empty), spec)
        if lane in beliefs else [state or 0 for state in cues]
        for lane, cues in original.cues.items()
    }
    recovered = replace(outside, notes=engine.realize_notes(original, notes))
    cells = engine.note_grid(recovered, original.notes)
    for lane, cues in original.cues.items():
        if any(cue is None and estimate == 1 and proposal != 1
               for cue, estimate, proposal in zip(cues, cells.get(lane, empty), case.published.get(lane, empty), strict=True)):
            raise ValueError("A masked attack escaped the published admissibility cap")
    detail["note"]["recovered"] = {
        ":".join(map(str, lane)): cells.get(lane, empty) for lane in original.truth
    }
    detail["capped_gnn_sha256"] = spec["sha256"]
    return observed, recovered, detail
