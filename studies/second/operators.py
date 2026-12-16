"""Tonal-center inference from pitch-class sets in a score with an unannounced modulation."""

from random import Random
from statistics import mean

SPEC = dict(
    name="Harmonic inference after modulation",
    question="Can discounting old pitch-class evidence improve tonal-center estimates after unannounced modulation?",
    unit="fraction of chord events assigned the wrong tonal center",
    direction="min",
    baseline="cumulative_key",
    proposal="adaptive_key",
    latent="tonal_center",
    observation="pitch_classes",
    action="key_estimate",
    mechanism="Discount older diatonic compatibility evidence to adapt to a modulation.",
    stress="Observe shared diatonic chords, chromatic corruption and competing modulation intervals.",
    recovery="Key misclassification fraction during the first eight chords after the modulation.",
    limitation="Major triads and unordered pitch classes simplify harmonic function and tonal ambiguity.",
    parameters=dict(bars=36, modulation=17, relative_move=0.72, tonic_rate=0.40,
                    note_error=0.13, detection=0.93, retention=0.76),
    settings=dict(development=dict(note_error=0.07, relative_move=0.56),
                  mechanism=dict(note_error=0.13, relative_move=0.72),
                  stress=dict(note_error=0.23, relative_move=0.91, detection=0.78)),
)

SCALE = (0, 2, 4, 5, 7, 9, 11)
TRIADS = ((0, 4, 7), (2, 5, 9), (4, 7, 11), (5, 9, 0), (7, 11, 2), (9, 0, 4))


def generate(seed, p):
    rng = Random(seed)
    start = rng.randrange(12)
    move = rng.choice((5, 7)) if rng.random() < p["relative_move"] else rng.choice((2, 10))
    key_path, observed = [], []
    for bar in range(p["bars"]):
        key = start if bar < p["modulation"] else (start + move) % 12
        alternate = rng.choice(TRIADS[1:])
        chord = TRIADS[0] if rng.random() < p["tonic_rate"] else alternate
        pitches = []
        for degree in chord:
            heard, bad, transposition = rng.random(), rng.random(), rng.choice((-1, 1))
            if heard < p["detection"]:
                pitches.append((key + degree + (transposition if bad < p["note_error"] else 0)) % 12)
        key_path.append(key)
        observed.append(sorted(set(pitches)))
    return dict(tonal_center=key_path, pitch_classes=observed)


def observe(world, p):
    return {"pitch_classes": world["pitch_classes"]}


def decide(obs, p, arm):
    memory = p["retention"] if arm == "adaptive_key" else 1
    evidence = [0.0] * 12
    keys = []
    for pitches in obs["pitch_classes"]:
        # A tonic triad receives a bonus beyond collection-level compatibility.
        for key in range(12):
            relative = {(pitch - key) % 12 for pitch in pitches}
            bonus = 2 if relative == set(TRIADS[0]) else 0
            fit = sum(1 if degree in SCALE else -2 for degree in relative)
            evidence[key] = memory * evidence[key] + fit + bonus
        previous = keys[-1] if keys else 0
        keys.append(max(range(12), key=lambda key: (evidence[key], key == previous)))
    return {"key_estimate": keys}


def score(world, decision, p):
    errors = [key != estimate for key, estimate in
              zip(world["tonal_center"], decision["key_estimate"], strict=True)]
    start = p["modulation"]
    return dict(score=mean(errors), recovery=mean(errors[start:start + 8] or errors))
