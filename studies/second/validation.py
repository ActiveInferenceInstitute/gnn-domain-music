"""Diatonic construction by stacked thirds and an independent transposition audit."""
from random import Random
from statistics import fmean

MAJOR = (0, 2, 4, 5, 7, 9, 11)


def generate(seed, p):
    key, harmony, reception, shift = [Random(f"scale/{i}/{seed}") for i in range(4)]
    first = key.randrange(12)
    interval = 5 if key.random() < p["relative_move"] else 2
    last = (first + interval * (1 - 2 * key.getrandbits(1))) % 12
    path = [first if i < p["modulation"] else last for i in range(p["bars"])]
    notes = []
    for tonic in path:
        alt = harmony.randrange(1, 6)
        root = 0 if harmony.random() < p["tonic_rate"] else alt
        pitch = set()
        for offset in (0, 2, 4):
            degree = MAJOR[(root + offset) % 7]
            sign = 1 - 2 * shift.getrandbits(1)
            corruption = sign if shift.random() < p["note_error"] else 0
            if reception.random() < p["detection"]:
                pitch.add((tonic + degree + corruption) % 12)
        notes.append(sorted(pitch))
    return dict(tonal_center=path, pitch_classes=notes)


def score(world, decision, p):
    distances = []
    for a,b in zip(world["tonal_center"],decision["key_estimate"],strict=True):
        if b not in range(12):
            raise ValueError("invalid tonic")
        distances.append(abs((a-b+6)%12-6))
    start = p["modulation"]
    post = distances[start:start+8] or distances
    return dict(score=1-distances.count(0)/len(distances), recovery=1-post.count(0)/len(post),
                semitones=fmean(distances))


def _fits(pitches):
    observed = set(pitches)
    values = []
    for k in range(12):
        outside = observed - {(k+d)%12 for d in MAJOR}
        tonic = {k,(k+4)%12,(k+7)%12}
        values.append(len(observed) - 3*len(outside) + 2*(observed == tonic))
    return values


def diagnostics(op):
    out = {}
    for move in (0,1):
        for noise in (0., .23):
            p = op.SPEC["parameters"] | dict(relative_move=move, note_error=noise)
            gains = []
            for seed in range(10000, 10032):
                w = generate(seed,p)
                obs = op.observe(w,p)
                choices = [op.decide(obs,p,op.SPEC[k]) for k in ("baseline","proposal")]
                a,b = [score(w,x,p)["recovery"] for x in choices]
                gains.append(a-b)
                posterior = [0.]*12
                for t,pitches in enumerate(w["pitch_classes"]):
                    fit = _fits(pitches)
                    rotated = _fits([(x+7)%12 for x in pitches])
                    if rotated != fit[-7:]+fit[:-7]:
                        raise ArithmeticError("pitch rotation mismatch")
                    posterior = [x*p["retention"]+y for x,y in zip(posterior,fit)]
                    if posterior[choices[1]["key_estimate"][t]] != max(posterior):
                        raise ArithmeticError("nonmaximal estimate")
            out[f"gain_fourth_or_fifth{move}_noise{round(noise*100)}"] = fmean(gains)
    return out
