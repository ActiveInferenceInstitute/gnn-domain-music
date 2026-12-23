"""Add an ordered base–excursion–base chain after monotone plateau recovery."""
from dataclasses import dataclass, replace

from coupled_midi.model import masked_intervals
from coupled_midi.tempo_gate import HERE
from coupled_midi.tempo_plateau import (
    CONNECTIONS,
    EQUATIONS,
    finish_plateau,
    load_plateau_models,
    ordered_packet,
)
from run import assignments, read_sections


def load_return_models(directory=HERE / "models"):
    specs = load_plateau_models(directory)
    sections, digest = read_sections(directory / "tempo_return.gnn.md")
    if (sections["GNNSection"] != ["ReturnTempoChain"]
            or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["Connections"] != CONNECTIONS or sections["Equations"] != EQUATIONS):
        raise ValueError("Unsupported return tempo graph")
    spec = assignments(sections["InitialParameterization"])
    if (set(spec) != set(specs["tempo_plateau"]) - {"sha256"}
            or not 0 < spec["advance_probability"] < 1
            or not 0 <= spec["attack_gain"] <= 1 or spec["minimum_step_bpm"] < 1
            or any(type(spec[key]) is not int or spec[key] < 2
                   for key in ("left_anchor_count", "minimum_gap_pulses"))):
        raise ValueError("Invalid return tempo parameters")
    return specs | {"tempo_return": spec | {"sha256": digest}}


def return_admissions(case, rates, spec):
    """Match publisher tempo order using only witnessed clock samples."""
    tempo, meter = case.tempo, case.meter
    count = spec["left_anchor_count"]
    size = len(tempo["visible"])
    admitted = []
    for begin, end in masked_intervals(tempo["visible"]):
        if begin < count or end >= size or end - begin < spec["minimum_gap_pulses"]:
            continue
        anchors = (*range(begin - count, begin), end)
        if not all(tempo["visible"][i] and meter["visible"][i] for i in anchors):
            continue
        if len({tempo["truth"][i] for i in anchors}) != 1:
            continue
        if len({tuple(meter["truth"][i]) for i in anchors}) != 1:
            continue
        base = 60_000_000 / tempo["truth"][end]
        triples = {(a, b, c) for a, b, c in zip(rates, rates[1:], rates[2:])
                   if a == c and abs(a - base) < .001 and abs(b - a) >= spec["minimum_step_bpm"]}
        if len(triples) == 1:
            admitted.append((begin, end, triples.pop()))
    return admitted


@dataclass
class ReturnCase:
    plateau: object
    plateau_fit: list
    excursion: object | None
    sha256: str

    @property
    def models(self):
        return [] if self.excursion is None else self.excursion.models


def prepare_return(case, plateau_stage, plateau_fit, score_rates, specs):
    if case is not plateau_stage.case:
        raise ValueError("Tempo return requires the paired plateau evidence")
    spec = specs["tempo_return"]
    runs = return_admissions(case, score_rates, spec) if plateau_stage.admission is None else []
    excursion = None
    if len(runs) == 1:
        begin, end, _ = runs[0]
        excursion = replace(plateau_stage, admission=runs[0], packet=ordered_packet(case, begin, end, spec),
                            sha256=spec["sha256"])
    return ReturnCase(plateau_stage, plateau_fit, excursion, spec["sha256"])


def finish_return(stage, results):
    if len(results) != len(stage.models):
        raise ValueError("Wrong native result count for the return tempo graph")
    if stage.excursion is None:
        observed, before, detail = finish_plateau(stage.plateau, stage.plateau_fit)
        detail["return"] = {"gnn_sha256": stage.sha256, "runs": [], "abstained": True}
        return observed, before, detail

    observed, after, detail = finish_plateau(stage.excursion, results)
    excursion = detail["plateau"]
    detail["plateau"] = {"gnn_sha256": stage.plateau.sha256, "runs": [], "abstained": True}
    detail["return"] = excursion
    trace = detail["matrix_trace"]
    stages = ["Initial base", "Excursion", "Returned base"]
    labels = [f"{name} · {bpm:g} BPM" for name, bpm in zip(stages, excursion["rates_bpm"], strict=True)]
    trace.update(
        rate_labels=labels,
        state_labels=[f"{name} · {regime}" for name in labels for regime in trace["regimes"]],
        summary=("Return-tempo GNN. The publisher supplies an unplaced base, excursion and base order. "
                 "Initial and returned base rates are equal, with distinct native stages. "
                 "The inferred timing uses the bracket, ordered transition and visible note attacks."),
    )
    return observed, after, detail
