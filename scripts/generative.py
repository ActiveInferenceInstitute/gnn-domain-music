"""Independently switching tempo and leadership with delayed ensemble feedback."""

from dataclasses import dataclass
from math import fsum, log
from statistics import mean

from gnn_research.probability import posterior
from gnn_research.runtime import rng

SPEC = {
    "question": "Does dating observations at their emission beat improve bounded ensemble correction?",
    "finding": "Matched ensembles separate delayed inference, forecast quality, and physical recovery.",
    "limitation": "Synthetic score-aligned ensemble with independent tempo and leader chains and idealized broadcast observations.",
    "unit": "milliseconds of mean within-beat spread",
    "baseline": "delivery_control",
    "proposal": "emission_control",
    "direction": "min",
    "development": "delayed_duet",
    "heldout": "lossy_quartet",
    "roles": {
        "tempo": "HiddenState", "leader": "HiddenState", "timing": "Observation",
        "cue": "Observation", "correction": "Action", "beat": "Time",
    },
    "parameters": {
        "beats": 36, "initial_period": 500, "fast_period": 465, "tempo_refresh": 0.16,
        "leader_refresh": 0.24, "timing_accuracy": 0.86, "cue_accuracy": 0.91,
        "retention": 0.82, "gain": 0.48, "max_correction": 15,
        "impulse_beat": 12, "impulse_size": 65, "recovery_limit": 18,
    },
}
P = SPEC["parameters"]
CONDITIONS = {
    # Players, timing delay range, cue delay range, timing loss, cue loss.
    "delayed_duet": (2, (0, 1), (1, 3), 0.06, 0.08),
    "lossy_quartet": (4, (1, 3), (2, 5), 0.16, 0.22),
}
POLICIES = ("fixed_playback", "delivery_control", "emission_control")


def predict(belief, refresh):
    """Stay in the current category or refresh from the uniform prior."""
    uniform = refresh / len(belief)
    return tuple((1 - refresh) * mass + uniform for mass in belief)


def apply_channel(prior, signal, accuracy):
    incorrect = (1 - accuracy) / (len(prior) - 1)
    likelihood = tuple(accuracy if state == signal else incorrect for state in range(len(prior)))
    return posterior(prior, likelihood)


class Filter:
    """Insert delayed likelihoods at emission; recompute only the affected suffix."""

    def __init__(self, size, refresh, accuracy):
        self.prior = (1 / size,) * size
        self.refresh = refresh
        self.accuracy = accuracy
        self.signals = []
        self.filtered = []

    def advance(self, reports, date_at_emission):
        beat = len(self.filtered)
        reports = tuple(reports)
        for report in reports:
            if (not 0 <= report["emission"] <= report["delivery"] == beat
                    or type(report["signal"]) is not int
                    or not 0 <= report["signal"] < len(self.prior)):
                raise ValueError("Filter received an inadmissible report")
        self.signals.append([])
        self.filtered.append(self.prior)
        earliest = beat
        for report in reports:
            origin = report["emission"] if date_at_emission else beat
            self.signals[origin].append(report["signal"])
            earliest = min(earliest, origin)
        for origin in range(earliest, beat + 1):
            belief = self.prior if origin == 0 else predict(self.filtered[origin - 1], self.refresh)
            for signal in self.signals[origin]:
                belief = apply_channel(belief, signal, self.accuracy)
            self.filtered[origin] = belief
        return self.filtered[-1]


@dataclass(frozen=True)
class Beat:
    tempo: int
    leader: int
    pulse: int
    innovation: tuple
    timing_signal: int
    timing_delay: int | None
    cue_signal: int
    cue_delay: int | None


def generate(seed, scenario):
    voices, timing_delays, cue_delays, timing_loss, cue_loss = CONDITIONS[scenario]
    tempo = rng(seed, "tempo", "start").randrange(2)
    leader = rng(seed, "leader", "start").randrange(voices)
    pulse = 0
    periods = (P["initial_period"], P["fast_period"])
    for beat in range(P["beats"]):
        if beat:
            tempo = switch(seed, "tempo", beat, tempo, 2, P["tempo_refresh"])
            leader = switch(seed, "leader", beat, leader, voices, P["leader_refresh"])
            pulse += periods[tempo]
        yield Beat(
            tempo, leader, pulse,
            tuple(rng(seed, "phase", beat, player).uniform(-2, 2) for player in range(voices)),
            signal(seed, "timing", beat, tempo, 2, P["timing_accuracy"]),
            delay(seed, "timing", beat, timing_delays, timing_loss),
            signal(seed, "cue", beat, leader, voices, P["cue_accuracy"]),
            delay(seed, "cue", beat, cue_delays, cue_loss),
        )


def switch(seed, stream, beat, state, size, refresh):
    if rng(seed, stream, beat, "refresh").random() < refresh:
        return rng(seed, stream, beat, "category").randrange(size)
    return state


def signal(seed, stream, beat, state, size, accuracy):
    if rng(seed, stream, beat, "accuracy").random() < accuracy:
        return state
    return rng(seed, stream, beat, "error_label").choice([x for x in range(size) if x != state])


def delay(seed, stream, beat, interval, loss):
    if rng(seed, stream, beat, "loss").random() < loss:
        return None
    return rng(seed, stream, beat, "delay").randint(*interval)


def correction(onsets, leadership, gain, limit):
    """Move toward the expected leader onset, using only released timestamps."""
    center = fsum(time * weight for time, weight in zip(onsets, leadership, strict=True))
    return tuple(max(-limit, min(limit, gain * (center - time))) for time in onsets)


def phase_step(phases, action, disturbance, retention):
    return tuple(
        retention * (phase + adjustment) + noise
        for phase, adjustment, noise in zip(phases, action, disturbance, strict=True)
    )


def recovery_at(spreads, impulse, limit, run=3):
    return next(
        (beat - impulse for beat in range(impulse, len(spreads) - run + 1)
         if max(spreads[beat:beat + run]) <= limit),
        None,
    )


def play(beats, voices, policy):
    delayed = policy != "delivery_control"
    tempo = Filter(2, P["tempo_refresh"], P["timing_accuracy"])
    leader = Filter(voices, P["leader_refresh"], P["cue_accuracy"])
    phases = (0.0,) * voices
    action = phases
    zero = phases
    inbox = {}
    spreads, log_losses, forecasts, traces = [], [], [], []
    newest = None
    for beat, state in enumerate(beats):
        disturbance = list(state.innovation)
        if beat == P["impulse_beat"]:
            disturbance[1] += P["impulse_size"]
        phases = phase_step(phases, action, disturbance, P["retention"])
        onsets = tuple(state.pulse + phase for phase in phases)
        spreads.append(max(onsets) - min(onsets))
        for kind, latency, label in (
            ("timing", state.timing_delay, state.timing_signal),
            ("cue", state.cue_delay, state.cue_signal),
        ):
            if latency is None:
                continue
            report = {"kind": kind, "emission": beat, "delivery": beat + latency, "signal": label}
            if kind == "timing":
                report["onsets"] = onsets
            inbox.setdefault(beat + latency, []).append(report)

        due = inbox.pop(beat, [])
        timing = [item for item in due if item["kind"] == "timing"]
        cues = [item for item in due if item["kind"] == "cue"]
        if timing and (newest is None or timing[-1]["emission"] > newest["emission"]):
            newest = timing[-1]
        tempo_belief = tempo.advance(timing, delayed)
        leader_belief = leader.advance(cues, delayed)
        next_tempo = predict(tempo_belief, P["tempo_refresh"])
        expected_period = fsum(
            probability * period for probability, period in zip(
                next_tempo, (P["initial_period"], P["fast_period"]), strict=True,
            )
        )
        if beat < len(beats) - 1:
            forecasts.append(abs(expected_period - (beats[beat + 1].pulse - state.pulse)))
        action = zero
        if newest is not None and policy != "fixed_playback" and beat < len(beats) - 1:
            age = beat - newest["emission"]
            action = correction(
                newest["onsets"], leader_belief, P["gain"] * P["retention"] ** age,
                P["max_correction"] * expected_period / P["initial_period"],
            )
        log_losses.append(-log(tempo_belief[state.tempo]) - log(leader_belief[state.leader]))
        traces.append({
            "beat": beat, "released": due, "tempo_belief": tempo_belief,
            "leader_belief": leader_belief, "forecast_period_ms": expected_period, "correction_ms": action,
        })
    latency = recovery_at(spreads, P["impulse_beat"], P["recovery_limit"])
    return traces, {
        "spreads_ms": spreads, "state_log_loss_nats": mean(log_losses),
        "period_mae_ms": mean(forecasts),
        "recovery_beats": latency, "correction_effort_ms": fsum(
            abs(value) for row in traces for value in row["correction_ms"]
        ),
    }


def world(seed, scenario):
    if scenario not in CONDITIONS:
        raise ValueError(f"Unknown ensemble scenario {scenario!r}")
    voices = CONDITIONS[scenario][0]
    beats = tuple(generate(seed, scenario))
    results = {policy: play(beats, voices, policy) for policy in POLICIES}
    censor = P["beats"] - P["impulse_beat"] + 1
    recovery = {}
    for policy, (_, result) in results.items():
        latency = result["recovery_beats"]
        recovery[policy] = censor if latency is None else latency
    return {
        "scores": {policy: mean(result["spreads_ms"]) for policy, (_, result) in results.items()},
        "recovery": recovery,
        "public": {policy: traces for policy, (traces, _) in results.items()},
        "truth": {
            "tempo": [beat.tempo for beat in beats], "leader": [beat.leader for beat in beats],
            "pulse_ms": [beat.pulse for beat in beats],
            "outcomes": {policy: result for policy, (_, result) in results.items()},
        },
    }


def microcase():
    report = {"emission": 0, "delivery": 1, "signal": 0}
    emission, delivery = Filter(2, 0.25, 0.8), Filter(2, 0.25, 0.8)
    emission.advance((), True)
    delivery.advance((), False)
    phases = (-10.0, 10.0)
    action = correction(phases, (0.5, 0.5), 0.25, 15)
    after = phase_step(phases, action, (0.0, 0.0), 0.8)
    return {
        "emission_dated_probability": emission.advance((report,), True)[0],
        "delivery_dated_probability": delivery.advance((report,), False)[0],
        "corrected_spread_ms": max(after) - min(after),
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=SPEC["question"])
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--scenario", choices=(SPEC["development"], SPEC["heldout"]),
                        default=SPEC["development"])
    args = parser.parse_args()
    print(json.dumps(world(args.seed, args.scenario), indent=2, allow_nan=False))
