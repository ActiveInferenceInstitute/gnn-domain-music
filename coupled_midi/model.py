"""Compile the coupled GNN models and decode their native RxInfer marginals."""
from collections import Counter
from dataclasses import dataclass
from itertools import product
from math import exp, log
from pathlib import Path

from real_midi import engine
from run import assignments, posterior_check, read_sections

HERE = Path(__file__).resolve().parent


def load_coupled_models(directory=HERE / "models", baseline_specs=None):
    contracts = {
        "attack": ("CoupledAttackChain", ["state>state", "state>own", "state>peer", "motif>state"], [
            "state[1,l] ~ Categorical(note_regime_prior)",
            "state[t,l] ~ DiscreteTransition(state[t-1,l], note_regime_transition)",
            "own[t,l] ~ Categorical(note_emission[note(state[t,l])])",
            "peer[t,l] ~ Bernoulli(peer_cue_probability[regime(state[t,l])])",
            "likelihood[t,l] = own_likelihood[t,l] * peer_likelihood[t,l] * motif_likelihood[t,l]",
        ]),
        "tempo_boundary": ("CoupledTempoBoundaryChain", ["state>state", "state>tempo", "state>boundary"], [
            "state[1] ~ Categorical(tempo_regime_prior)",
            "state[t] ~ DiscreteTransition(state[t-1], tempo_regime_transition)",
            "tempo[t] ~ NormalMeanVariance(log(bpm[rate(state[t])]), cue_log_variance)",
            "boundary[t] ~ Bernoulli(boundary_emission_probability[regime(state[t])])",
        ]),
    }
    specs = {}
    for name, (section, connections, equations) in contracts.items():
        model, digest = read_sections(directory / f"{name}.gnn.md")
        if (model["GNNVersionAndFlags"] != ["GNN v1"] or model["GNNSection"] != [section]
                or model["Connections"] != connections or model["Equations"] != equations):
            raise ValueError(f"Unsupported coupled graph: {name}")
        specs[name] = assignments(model["InitialParameterization"]) | {"sha256": digest}
    base = baseline_specs if baseline_specs is not None else engine.load_models(HERE.parent / "real_midi" / "models")
    return specs | {"polyphony": base["polyphony"], "tempo": base["tempo"]}


@dataclass
class CoupledCase:
    baseline: engine.Case
    meter: list
    tempo_rates: list
    models: list
    specs: dict


def columns_as_rows(columns):
    return list(map(list, zip(*columns, strict=True)))


def meter_phase_inputs(case, results):
    """Read the first-stage meter graph posterior without a reference clock."""
    if len(results) != len(case.models):
        raise ValueError("Baseline results do not match the mask")
    return engine.meter_marginals(case, results[-1]["posterior"])


def note_prior_and_transition(base, spec):
    gain = spec["attack_gain"]

    def tilt(masses, regime):
        return engine.normalize([masses[0], masses[1] * gain[regime], masses[2]])

    # Joint ordering is (own note state, regime), so probabilities can be
    # marginalized by summing adjacent regime entries.
    states = list(product(range(3), range(2)))
    tilted_prior = [tilt(base["prior"], r) for r in range(2)]
    prior = [tilted_prior[r][x] * spec["regime_prior"][r] for x, r in states]
    columns = []
    for previous, previous_regime in states:
        raw = [row[previous] for row in base["transition"]]
        tilted = [tilt(raw, r) for r in range(2)]
        columns.append([tilted[r][x] * spec["regime_transition"][r][previous_regime] for x, r in states])
    return states, prior, columns_as_rows(columns)


def onset_features(case, lanes):
    count = case.notes.size
    exposed = [0] * count
    attacks = [set() for _ in range(count)]
    for lane in lanes:
        for i, value in enumerate(case.cues[lane]):
            exposed[i] += value is not None
            if value == 1:
                attacks[i].add(lane)
    return exposed, attacks


def coattack_lift(target, cue, peer_attacks, spec):
    """Estimate cross-lane lift with shrinkage on paired visible cells."""
    available = sum(value is not None for value in cue)
    alpha, beta = spec["attack_rate_pseudocount"]
    base_rate = (sum(value == 1 for value in cue) + alpha) / (available + alpha + beta)
    coattacks = Counter()
    exposures = Counter()
    for value, peers in zip(cue, peer_attacks, strict=True):
        if value is None:
            continue
        exposures.update(lane for lane in peers if lane != target)
        if value == 1:
            coattacks.update(lane for lane in peers if lane != target)
    strength = {}
    pseudo = spec["coattack_prior_exposure"]
    for lane, count in coattacks.items():
        if count >= spec["coattack_min_examples"]:
            probability = (count + pseudo * base_rate) / (exposures[lane] + pseudo)
            strength[lane] = max(1, min(spec["coattack_max_gain"], probability / base_rate))
    return strength


def attack_packets(case, meter, spec, base):
    states, prior, transition = note_prior_and_transition(base, spec)
    exposed, attacks = onset_features(case, case.active_lanes)
    ratio = case.notes.steps // case.pulse.steps
    measure = [
        round(signature[0] * 4 * case.notes.steps / signature[1])
        for signature in (max(p, key=p.get) for p in meter)
    ]
    output = []
    for lane, baseline in zip(case.active_lanes, case.models[:-2], strict=True):
        cue = case.cues[lane]
        strength = coattack_lift(lane, cue, attacks, spec)
        likelihoods = []
        for i, (value, base_row) in enumerate(zip(cue, baseline["likelihoods"], strict=True)):
            peers = attacks[i] - {lane}
            peers_exposed = exposed[i] - (value is not None)
            motif_gain = 1.0
            if value is None:
                motif_gain = max((strength.get(other, 1.0) for other in peers), default=1.0)
                offsets = (sign * lag * measure[i // ratio] for sign in (-1, 1)
                           for lag in spec["repeat_lags_measures"])
                if any(0 <= i + offset < len(cue) and cue[i + offset] == 1 for offset in offsets):
                    motif_gain *= spec["repeat_attack_gain"]
            row = []
            for state, regime in states:
                p = spec["peer_cue_probability"][regime]
                peer = (p if peers else 1 - p) if peers_exposed else 1
                row.append(base_row[state] * peer * (motif_gain if state == 1 else 1))
            likelihoods.append(row)
        output.append(engine.packet(prior, transition, likelihoods))
    return output, exposed, attacks


def tempo_rates(case, spec, baseline):
    # Integer microseconds keep annotated anchors exactly expressible.
    visible = Counter(value for value, known in zip(case.tempo["truth"], case.tempo["visible"], strict=True) if known)
    ordered_anchors = sorted(visible, key=lambda us: (-visible[us], us))
    rates = dict.fromkeys(ordered_anchors + [round(60_000_000 / bpm) for bpm in baseline["bpm"]])
    return sorted(list(rates)[:spec["max_tempo_states"]], reverse=True)


def density_contrast(case, exposed, attacks, lookaround):
    ratio = case.notes.steps // case.pulse.steps
    emissions = []
    exposures = []
    for i in range(case.pulse.size):
        start, end = i * ratio, (i + 1) * ratio
        exposures.append(sum(exposed[start:end]))
        emissions.append(sum(len(value) for value in attacks[start:end]))

    def fraction(start, end):
        total = sum(exposures[start:end])
        return sum(emissions[start:end]) / total if total else None

    contrast = []
    for i in range(case.pulse.size):
        left = fraction(max(0, i - lookaround), i)
        right = fraction(i, i + lookaround)
        contrast.append(abs(left - right) / (left + right) if left is not None and right is not None
                        and left + right else 0.0)
    return contrast


def tempo_packet(case, meter, exposed, attacks, spec, baseline):
    rates = tempo_rates(case, spec, baseline)
    logs = [log(60_000_000 / value) for value in rates]
    quiet = spec["steady_identity"]
    jump = spec["change_jump_fraction"]
    floor = spec["likelihood_floor"]
    states = list(product(range(len(rates)), range(2)))
    prior_rate = engine.normalize(engine.log_weights(logs, log(baseline["prior_center_bpm"]),
                                                    baseline["prior_log_sd"], floor))
    prior = [prior_rate[rate] * spec["regime_prior"][regime] for rate, regime in states]
    columns = []
    kernels = [(engine.normalize(engine.log_weights(logs, center, spec["steady_log_sd"], floor)),
                engine.normalize(engine.log_weights(logs, center, spec["change_log_sd"], floor)))
               for center in logs]
    for previous, previous_regime in states:
        narrow, wide = kernels[previous]
        rate_mass = [[quiet * (i == previous) + (1 - quiet) * p for i, p in enumerate(narrow)],
                     [(1 - jump) * p + jump / len(rates) for p in wide]]
        columns.append([rate_mass[regime][i] * spec["regime_transition"][regime][previous_regime]
                        for i, regime in states])
    density = density_contrast(case, exposed, attacks, spec["density_lookaround_pulses"])
    rows = []
    for i, (value, visible) in enumerate(zip(case.tempo["truth"], case.tempo["visible"], strict=True)):
        # Meter total variation is bounded by one and depends only on
        # first-stage observations, including the surviving note cues.
        variation = 0.5 * sum(abs(v - meter[i - 1].get(label, 0)) for label, v in meter[i].items()) if i else 0
        f = min(1.0, spec["meter_boundary_gain"] * variation + spec["density_boundary_gain"] * density[i])
        anchor = engine.log_weights(logs, log(60_000_000 / value), spec["cue_log_sd"], floor) if visible else [1] * len(rates)
        # Soft likelihood has likelihood ratio 1 at neutral feature 0.5.
        # A modest cue is deliberately weak so expressive rhythm is not
        # treated as proof of a tempo event.
        soft = spec["boundary_soft_floor"] + (1 - spec["boundary_soft_floor"]) * f
        row = [anchor[rate] * (soft * spec["boundary_emission_probability"][regime]
                               + (1 - soft) * (1 - spec["boundary_emission_probability"][regime]))
               for rate, regime in states]
        rows.append(row)
    return rates, engine.packet(prior, columns_as_rows(columns), rows)


def prepare_pair(baseline_case, baseline_results, specs):
    meter = meter_phase_inputs(baseline_case, baseline_results)
    models, exposed, attacks = attack_packets(baseline_case, meter, specs["attack"], specs["polyphony"])
    rates, clock = tempo_packet(baseline_case, meter, exposed, attacks, specs["tempo_boundary"], specs["tempo"])
    models.append(clock)
    return CoupledCase(baseline_case, meter, rates, models, specs)


def collapse_regime(probabilities):
    return [a + b for a, b in zip(probabilities[::2], probabilities[1::2], strict=True)]


def decode_note(probabilities, spec):
    silent, attack, sustain = collapse_regime(probabilities)
    if (attack >= spec["decision_attack_probability"]
            and attack >= spec["decision_likelihood_ratio"] * max(silent, sustain)):
        return 1
    return engine.pick([silent, attack, sustain])


def masked_intervals(visible):
    begin = None
    for i, exposed in enumerate([*visible, True]):
        if not exposed and begin is None:
            begin = i
        if exposed and begin is not None:
            yield begin, i
            begin = None


def decode_tempo(coupled, posteriors):
    spec = coupled.specs["tempo_boundary"]
    rates = coupled.tempo_rates
    logarithms = [log(value) for value in rates]
    frames = coupled.baseline.tempo
    visible, known = frames["visible"], frames["truth"]
    projected = [round(exp(sum(p * z for p, z in zip(collapse_regime(row), logarithms, strict=True))))
                 for row in posteriors]
    change = [sum(row[1::2]) for row in posteriors]
    cuts = []
    tolerance = spec["anchor_stability_log_tolerance"]
    for begin, end in masked_intervals(visible):
        if begin < 2 or end + 1 >= len(known) or not visible[begin - 2] or not visible[end + 1]:
            continue
        left, right = known[begin - 1], known[end]
        if (abs(log(left / known[begin - 2])) > tolerance or abs(log(right / known[end + 1])) > tolerance
                or abs(log(left / right)) < spec["strong_anchor_log_span"]):
            continue
        # A boundary at the first newly visible cell is a valid outcome;
        # computing the posterior first avoids placing an event at an
        # arbitrary point selected from hidden change locations.
        cut = max(range(begin, end + 1), key=change.__getitem__)
        if change[cut] < spec["plateau_change_probability"]:
            continue
        projected[begin:end] = [left if i < cut else right for i in range(begin, end)]
        cuts.append({"begin_frame": begin, "end_frame": end, "cut_frame": cut,
                     "posterior_change_probability": change[cut],
                     "from_us_per_quarter": left, "to_us_per_quarter": right})
    return projected, change, cuts


def finish_pair(coupled, results):
    case = coupled.baseline
    posteriors = [result["posterior"] for result in results]
    errors = [posterior_check(model, p, tolerance=engine.AUDIT_TOLERANCE)
              for model, p in zip(coupled.models, posteriors, strict=True)]
    inferred = dict(zip(case.active_lanes, posteriors[:-1], strict=True))
    policy = coupled.specs["attack"]
    repaired = {
        lane: [state if state is not None else decode_note(inferred[lane][i], policy) if lane in inferred else 0
               for i, state in enumerate(values)]
        for lane, values in case.cues.items()
    }
    tempo, changes, cuts = decode_tempo(coupled, posteriors[-1])
    meter = [max(value, key=value.get) for value in coupled.meter]
    observed, recovered, details = engine.materialize(case, repaired, tempo, meter, max(errors))
    details["coupled"] = {
        "attack_gnn_sha256": policy["sha256"],
        "tempo_gnn_sha256": coupled.specs["tempo_boundary"]["sha256"],
        "tempo_candidates_us_per_quarter": coupled.tempo_rates,
        "posterior_tempo_change_probability": changes,
        "plateau_cuts": cuts,
    }
    return observed, recovered, details
