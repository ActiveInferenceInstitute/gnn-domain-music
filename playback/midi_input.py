"""Extract bar-level cues from a score-aligned Standard MIDI File.

Read synchronous type 0/1 files with PPQ timing on the model's quarter-note
meter. MIDI channels 1, 2, 3 and 10 carry bass, keys, lead and drums. Cue
recognizers use only positive-velocity note onsets, starting at tick zero.
Tempo events do not change the bar grid. End-of-track ticks retain trailing
silent bars. Ties, missing parts and unrecognized cues return None.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from math import ceil


def _winner(labels, scores):
    """Return the uniquely strongest positive-evidence label."""
    best = max(scores)
    if best <= 0 or scores.count(best) != 1:
        return None
    return labels[scores.index(best)]


def _chord_cue(parts, model):
    playback = model["playback"]
    labels = model["parameters"]["labels"]
    scores = [Fraction(0) for _ in labels]
    for channel, voicings in ((0, playback["bass_pitches"]), (1, playback["key_pitches"])):
        observed = {pitch % 12 for _, pitch in parts.get(channel, ())}
        if not observed:
            continue
        for index, voicing in enumerate(voicings):
            expected = {pitch % 12 for pitch in voicing}
            # Each instrument contributes independently of its event density.
            scores[index] += Fraction(len(observed & expected), len(observed | expected))
    return _winner(labels, scores)


def _groove_cue(parts, model, ppq):
    labels = model["parameters"]["labels"]
    playback = model["playback"]
    drum_ticks = defaultdict(list)
    for tick, pitch, _, _ in playback["drum_pattern"]:
        drum_ticks[pitch].append(tick)
    recognized = [(tick, pitch) for tick, pitch in parts.get(9, ()) if pitch in drum_ticks]
    if not recognized:
        return None
    # Restrict matching to events within 1/12 quarter note of a modeled onset.
    # Beyond this distance a hit is outside the scope of this fixed template.
    tolerance = Fraction(ppq, 12)
    scores = []
    for clock, swing in zip(playback["clock_shift_ticks"], playback["offbeat_shift_ticks"], strict=True):
        error = sum(min(tolerance, min(
            abs(tick - base - clock - (swing if base % ppq == ppq // 2 else 0))
            for base in drum_ticks[pitch]
        )) for tick, pitch in recognized)
        scores.append(tolerance * len(recognized) - error)
    return _winner(labels, scores)


def _melody_cue(parts, model):
    counts = Counter(pitch for _, pitch in parts.get(2, ()))
    labels = model["parameters"]["labels"]
    return _winner(labels, [counts[pitch] for pitch in model["playback"]["pitches"]])


def read_cues(path, harmony_spec, groove_spec, melody_spec=None):
    """Read symbolic cues from MIDI and report the detected number of bars."""
    try:
        import mido
    except ModuleNotFoundError as exc:
        if exc.name != "mido":
            raise
        raise ValueError("MIDI input requires Mido. Install mido==1.3.3.") from exc

    try:
        source = mido.MidiFile(filename=path)
    except (OSError, EOFError, ValueError) as exc:
        raise ValueError(f"Could not read Standard MIDI File {path}: {exc}") from exc
    if source.type not in (0, 1):
        raise ValueError("MIDI cue extraction requires a synchronous SMF type 0 or 1")
    if source.ticks_per_beat <= 0:
        raise ValueError("MIDI cue extraction requires PPQ timing")
    beats = harmony_spec["playback"]["beats_per_bar"]
    ppq = harmony_spec["playback"]["ppq"]
    input_bar = beats * source.ticks_per_beat
    max_bars = 4096
    bars = defaultdict(lambda: defaultdict(list))
    end = 0
    meter_seen = False
    for track in source.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "time_signature":
                meter_seen = True
                if msg.numerator != beats or msg.denominator != 4:
                    raise ValueError(f"MIDI input must use fixed {beats}/4 meter")
            if msg.type != "note_on" or msg.velocity == 0 or msg.channel not in (0, 1, 2, 9):
                continue
            bar, offset = divmod(tick, input_bar)
            if bar >= max_bars:
                raise ValueError(f"MIDI input exceeds {max_bars} bars")
            bars[bar][msg.channel].append((Fraction(offset * ppq, source.ticks_per_beat), msg.note))
        end = max(end, tick)
    if not meter_seen and beats != 4:
        raise ValueError(f"MIDI input must declare its {beats}/4 meter")

    count = max(ceil(Fraction(end, input_bar)), max(bars, default=-1) + 1, 1)
    if count > max_bars:
        raise ValueError(f"MIDI input exceeds {max_bars} bars")
    parts = [bars.get(index, {}) for index in range(count)]
    result = {
        "harmony": [_chord_cue(part, harmony_spec) for part in parts],
        "groove": [_groove_cue(part, groove_spec, ppq) for part in parts],
    }
    if melody_spec is not None:
        result["melody"] = [_melody_cue(part, melody_spec) for part in parts]
    return result
