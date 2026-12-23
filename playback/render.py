"""Map bar states to a multitrack Standard MIDI File and a WAV preview."""
from array import array
from dataclasses import dataclass
from math import exp, pi, sin
import random
import struct
import sys
import wave


@dataclass(frozen=True)
class Note:
    start: int
    stop: int
    pitch: int
    velocity: int


@dataclass(frozen=True)
class Score:
    ppq: int
    tempo: int
    beats: int
    end: int
    tracks: dict


def arrange(harmony, groove, chords, pockets, melody=None, lead=None):
    ppq = harmony["ppq"]
    tempo = harmony["tempo_us_per_quarter"]
    beats = harmony["beats_per_bar"]
    bar_ticks = ppq * beats
    if not (2 <= ppq <= 32766 and ppq % 2 == 0 and 1 <= tempo <= 0xFFFFFF and 1 <= beats <= 255):
        raise ValueError("Invalid MIDI clock")
    tracks = {
        "Bass": (0, harmony["bass_program"], []),
        "Keys": (1, harmony["keys_program"], []),
        "Drums": (9, None, []),
    }
    if (melody is None) != (lead is None):
        raise ValueError("Melody settings and lead sequence must be supplied together")
    if melody is not None:
        tracks["Lead"] = (2, melody["program"], [])
    else:
        lead = [None] * len(chords)
    for bar, (chord, pocket, lead_note) in enumerate(zip(chords, pockets, lead, strict=True)):
        clock, swing, gain = (groove[key][pocket] if pocket is not None else 0 for key in
                              ("clock_shift_ticks", "offbeat_shift_ticks", "velocity_offset"))

        def add(part, tick, pitch, duration, velocity):
            onset = tick + clock + (swing if tick % ppq == ppq // 2 else 0)
            if not (0 <= tick < bar_ticks and 0 <= onset < bar_ticks and 0 <= pitch <= 127 and duration > 0):
                raise ValueError(f"Invalid {part} pattern event in bar {bar + 1}")
            offset = bar * bar_ticks
            end = min(onset + duration, bar_ticks)
            tracks[part][2].append(Note(offset + onset, offset + end, pitch, min(127, max(1, velocity + gain))))

        if chord is not None:
            for part, prefix in (("Bass", "bass"), ("Keys", "key")):
                pitches = harmony[f"{prefix}_pitches"][chord]
                for tick, index, duration, velocity in harmony[f"{prefix}_pattern"]:
                    add(part, tick, pitches[index], duration, velocity)
        if lead_note is not None:
            for tick, duration, velocity in melody["pattern"]:
                add("Lead", tick, melody["pitches"][lead_note], duration, velocity)
        if pocket is not None:
            for event in groove["drum_pattern"]:
                add("Drums", *event)
    return Score(ppq, tempo, beats, len(chords) * bar_ticks, tracks)


def vlq(value):
    """Encode a Standard MIDI File variable-length delta."""
    if not 0 <= value <= 0x0FFFFFFF:
        raise ValueError("MIDI delta out of range")
    result = [value & 127]
    while value > 127:
        value >>= 7
        result.append((value & 127) | 128)
    return bytes(reversed(result))


def track_chunk(events, end):
    body = bytearray()
    last = 0
    for tick, priority, data in sorted(events):
        body.extend(vlq(tick - last))
        body.extend(data)
        last = tick
    body.extend(vlq(end - last) + b"\xff\x2f\x00")
    return b"MTrk" + struct.pack(">I", len(body)) + body


def track_name(name):
    encoded = name.encode("ascii")
    return b"\xff\x03" + vlq(len(encoded)) + encoded


def write_midi(path, score):
    chunks = [track_chunk([
        (0, 0, track_name("Tempo and meter")),
        (0, 1, b"\xff\x51\x03" + score.tempo.to_bytes(3, "big")),
        (0, 2, bytes((0xff, 0x58, 4, score.beats, 2, 24, 8))),
    ], score.end)]
    for name, (channel, program, notes) in score.tracks.items():
        events = [(0, 0, track_name(name))]
        if program is not None:
            if not 0 <= program <= 127:
                raise ValueError("MIDI program out of range")
            events.append((0, 1, bytes((0xc0 | channel, program))))
        latest_off = {}
        for note in sorted(notes, key=lambda note: note.start):
            if latest_off.get(note.pitch, -1) > note.start:
                raise ValueError(f"Overlapping {name} notes on pitch {note.pitch}")
            latest_off[note.pitch] = note.stop
            events += [
                (note.stop, 2, bytes((0x80 | channel, note.pitch, 0))),
                (note.start, 3, bytes((0x90 | channel, note.pitch, note.velocity))),
            ]
        chunks.append(track_chunk(events, score.end))
    path.write_bytes(b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), score.ppq) + b"".join(chunks))


def write_wav(path, score, rate=22050):
    """Synthesize the exact note-event timeline with a small portable preview synth."""
    tick_samples = score.tempo * rate / (1e6 * score.ppq)
    frames = round(score.end * tick_samples) + rate // 8
    left = array("f", [0.0]) * frames
    right = array("f", [0.0]) * frames
    # One noise table indexed by absolute sample keeps identical events comparable.
    rng = random.Random(19)
    noise = array("f", (rng.uniform(-1.0, 1.0) for _ in range(frames)))
    gains = {"Bass": (0.26, 0.20), "Keys": (0.10, 0.13), "Drums": (0.18, 0.18), "Lead": (0.15, 0.15)}
    for name, (_, _, notes) in score.tracks.items():
        lgain, rgain = gains[name]
        for note in notes:
            first = round(note.start * tick_samples)
            held = round(note.stop * tick_samples) - first
            release = rate // 20
            omega = 2 * pi * 440 * 2 ** ((note.pitch - 69) / 12)
            velocity = (note.velocity / 127) ** 1.35
            for i in range(min(held + release, frames - first)):
                t = i / rate
                attack = min(1.0, t / 0.004)
                envelope = attack * min(1.0, 1 - (i - held) / release)
                phase = omega * t
                if name == "Bass":
                    voice = (sin(phase) + 0.28 * sin(2 * phase)) * exp(-2.8 * t)
                elif name == "Keys":
                    voice = (sin(phase + 0.95 * exp(-8 * t) * sin(2 * phase))
                             + 0.23 * sin(2.01 * phase)) * exp(-3.6 * t)
                elif name == "Lead":
                    vibrato = 0.12 * (1 - exp(-18 * t)) * sin(2 * pi * 5.4 * t)
                    voice = (sin(phase + vibrato) + 0.19 * sin(2 * phase + vibrato)
                             + 0.07 * sin(3 * phase)) * exp(-1.9 * t)
                elif note.pitch == 36:
                    voice = 1.6 * sin(2 * pi * (48 * t + 1.3 * (1 - exp(-45 * t)))) * exp(-24 * t)
                else:
                    frame = first + i
                    hiss = noise[frame] - noise[frame - 1] if frame else noise[0]
                    decay = {38: 30, 42: 78, 46: 28}.get(note.pitch, 42)
                    voice = 0.46 * hiss * exp(-decay * t)
                    if note.pitch == 38:
                        voice += 0.38 * sin(2 * pi * 178 * t) * exp(-43 * t)
                sample = voice * velocity * envelope
                left[first + i] += lgain * sample
                right[first + i] += rgain * sample
    pcm = array("h")
    for lsample, rsample in zip(left, right, strict=True):
        pcm.extend(round(max(-1.0, min(1.0, sample)) * 32767) for sample in (lsample, rsample))
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(str(path), "wb") as audio:
        audio.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        audio.writeframes(pcm.tobytes())
