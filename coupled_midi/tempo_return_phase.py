"""Condition the return timing graph on a verified fractional score phase."""
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
import re

from coupled_midi.tempo_gate import HERE
from coupled_midi.tempo_plateau import MACRO
from coupled_midi.tempo_return_timing import (
    TEMPO_TOKEN,
    blank,
    duration_packet,
    explicit_skip_duration,
    finish_timing,
    load_timing_models,
)
from real_midi import engine
from real_midi.study import sha
from run import assignments, read_sections

CONNECTIONS = ["state>state", "state>tempo", "duration>state", "phase>state", "attack>state", "state>cut"]
EQUATIONS = [
    "state[1] ~ Categorical(initial_base_prior)",
    "state[t] ~ DiscreteTransition(state[t-1], duration_transition)",
    "likelihood[t] = bracket_support[t] * attack_boundary_factor[t] * score_phase_support[t]",
    "onset = first_posterior_median(excursion_crossing_probability)",
    "return_cut = onset + excursion_pulses",
]
VOICE_START = re.compile(r"[ \t]*[A-Za-z][A-Za-z0-9]*[ \t]*=[ \t]*(?:\\repeat[ \t]+unfold[ \t]+\d+[ \t]*)?\{")
PARTIAL = re.compile(r"\\partial\s+(?:1|2|4|8|16|32|64)\.{0,3}(?![\w.])")
PREROLL_METADATA = re.compile(r"\\(?:TIME|KEYTIME|KEY)\b")


def load_phase_models(directory=HERE / "models"):
    specs = load_timing_models(directory)
    sections, digest = read_sections(directory / "tempo_return_phase.gnn.md")
    if (sections["GNNSection"] != ["ScorePhaseTempoReturn"]
            or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["Connections"] != CONNECTIONS or sections["Equations"] != EQUATIONS):
        raise ValueError("Unsupported score-phase graph")
    spec = assignments(sections["InitialParameterization"])
    if spec != {"phase_period_quarters": 1}:
        raise ValueError("The score phase period must be one quarter note")
    return specs | {"tempo_return_phase": spec | {"sha256": digest}}


def tempo_value(token, macros):
    unit, rate, name = token.groups()
    return Fraction(4 * int(rate), int(unit)) if unit else macros.get(name)


def checked_preroll(source, record):
    value = record.get("preroll_source_line")
    if value is None:
        return Fraction()
    if type(value) is not int or not 1 <= value <= len(source):
        raise ValueError("Invalid score preroll line number")
    row = re.fullmatch(r"\s*SILENCE\s*=\s*\{([^{}]+)\}\s*", source[value - 1])
    if row is None:
        raise ValueError("Expected a one-line SILENCE playback voice")
    return explicit_skip_duration(PARTIAL.sub("", PREROLL_METADATA.sub("", row[1])))


def read_phase_cues(path, expected_sha, timing_cues, phase_records):
    """Verify a linear score voice prefix and return rates, length and phase only."""
    path = Path(path)
    if sha(path) != expected_sha:
        raise ValueError("LilyPond phase source changed")
    if not phase_records:
        return ()
    score = re.sub(r"%\{.*?%\}|%[^\n]*", blank, path.read_text(), flags=re.S)
    macros = {name: Fraction(4 * int(rate), int(unit)) for name, unit, rate in MACRO.findall(score)}
    source = score.splitlines()
    cues = []
    for record in phase_records:
        rates = tuple(float(rate) for rate in record["rates_bpm"])
        target_line, start_line = record["source_line"], record["voice_start_line"]
        if (type(start_line) is not int or type(target_line) is not int
                or not 1 <= start_line <= target_line <= len(source)):
            raise ValueError("Invalid score playback prefix lines")
        opener = VOICE_START.match(source[start_line - 1])
        if opener is None:
            raise ValueError("Expected a linear named LilyPond playback voice")
        target = source[target_line - 1]
        matching = [token for token in TEMPO_TOKEN.finditer(target) if tempo_value(token, macros) == rates[1]]
        if len(matching) != 1:
            raise ValueError("Expected one excursion directive on the registered source line")
        token = matching[0]
        if start_line == target_line:
            prefix = target[opener.end():token.start()]
        else:
            prefix = "\n".join([source[start_line - 1][opener.end():],
                                 *source[start_line:target_line - 1], target[:token.start()]])
        prefix = PARTIAL.sub("", prefix)
        prefix = re.sub(r"(?<=\\!)_[pf]{1,4}\b", "", prefix)
        prefix = TEMPO_TOKEN.sub(lambda match: "" if tempo_value(match, macros) is not None else match[0], prefix)
        phase = (checked_preroll(source, record) + explicit_skip_duration(prefix)) % 1
        if phase != Fraction(str(record["phase_quarters"])):
            raise ValueError("Registered excursion phase disagrees with the publisher voice")
        durations = {duration for order, duration in timing_cues if order == rates}
        if len(durations) != 1:
            raise ValueError("Score phase requires one verified compatible duration")
        cues.append((rates, durations.pop(), phase))
    return tuple(cues)


@dataclass
class PhaseCase:
    prior: object
    prior_fit: list
    packet: dict | None
    phase: Fraction | None
    sha256: str

    @property
    def models(self):
        return [self.packet] if self.packet is not None else []


def prepare_phase(case, timing_stage, timing_fit, phase_cues, specs):
    if case is not timing_stage.prior.plateau.case:
        raise ValueError("Score phase requires paired timing evidence")
    spec = specs["tempo_return_phase"]
    selected = packet = None
    if timing_stage.admission is not None:
        begin, end, rates, dwell = timing_stage.admission
        steps = case.pulse.steps
        phases = {phase for order, duration, phase in phase_cues if order == rates and duration * steps == dwell}
        if len(phases) == 1:
            phase = phases.pop()
            period = spec["phase_period_quarters"] * steps
            residue = phase * steps
            candidates = range(begin, end - dwell)
            supported = sum(frame % period == residue for frame in candidates)
            if 0 < supported < len(candidates):
                selected = phase
                timing = specs["tempo_return_timing"] | {"quarter_onset_gain": 0}
                base = duration_packet(case, begin, end, dwell, timing)
                rows = [[0 if state == 3 and t % period != residue else weight for state, weight in enumerate(row)]
                        for t, row in enumerate(base["likelihoods"])]
                packet = engine.packet(base["prior"], base["transition"], rows)
    return PhaseCase(timing_stage, timing_fit, packet, selected, spec["sha256"])


def finish_phase(stage, results):
    if len(results) != len(stage.models):
        raise ValueError("Wrong native result count for the score-phase graph")
    observed, before, prior_detail = finish_timing(stage.prior, stage.prior_fit)
    if stage.packet is None:
        prior_detail["phase"] = {"gnn_sha256": stage.sha256, "runs": [], "abstained": True}
        return observed, before, prior_detail
    projected = replace(stage.prior, packet=stage.packet, sha256=stage.sha256)
    observed, after, detail = finish_timing(projected, results)
    detail["phase"] = detail["timing"] | {"source_phase_quarters": float(stage.phase)}
    detail["timing"] = prior_detail["timing"]
    detail["matrix_trace"].update(
        score_excursion_phase=float(stage.phase),
        summary=("Publisher phase restricts the first excursion state to a repeating quarter-grid position. "
                 "RxInfer combines that support with duration, visible attacks and the bracket to locate the cuts."),
    )
    return observed, after, detail
