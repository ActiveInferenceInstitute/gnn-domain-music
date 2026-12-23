"""Read, slice, and write fixed-PPQ polyphonic scores from Standard MIDI Files.

Tracks and channels remain distinct. Note-off events match repeated, active
pitches FIFO within one track and channel. A lingering note closes at its
track's terminal tick. Tempo and meter conflicts at one tick use the last
event in file track order. Program changes after a channel begins sounding,
controllers, SysEx, and pitch bends are outside this score representation.
"""

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Note:
    track: int
    channel: int
    pitch: int
    start: int
    stop: int
    velocity: int


@dataclass(frozen=True)
class Tempo:
    tick: int
    us_per_quarter: int


@dataclass(frozen=True)
class Meter:
    tick: int
    numerator: int
    denominator: int


@dataclass(frozen=True)
class Track:
    index: int
    name: str
    programs: dict[int, int]


@dataclass(frozen=True)
class Score:
    ppq: int
    end: int
    notes: tuple[Note, ...]
    tempos: tuple[Tempo, ...]
    meters: tuple[Meter, ...]
    tracks: tuple[Track, ...]


DEFAULT_TEMPO = Tempo(0, 500_000)
DEFAULT_METER = Meter(0, 4, 4)


def _mido():
    try:
        import mido
    except ModuleNotFoundError as exc:
        if exc.name != "mido":
            raise
        raise ValueError("Install the optional MIDI dependency mido==1.3.3") from exc
    return mido


def _note_order(note):
    return note.track, note.start, note.channel, note.pitch, note.stop, note.velocity


def read_score(path: Path) -> Score:
    """Read synchronous SMF 0/1 and retain exact source ticks."""
    mido = _mido()
    try:
        midi = mido.MidiFile(filename=path)
    except (OSError, EOFError, ValueError, KeyError, IndexError) as exc:
        raise ValueError(f"Could not read Standard MIDI File {path}: {exc}") from exc
    if midi.type not in (0, 1) or not 1 <= midi.ticks_per_beat <= 0x7FFF:
        raise ValueError("Expected a synchronous Standard MIDI File with PPQ timing")
    if not midi.tracks or midi.type == 0 and len(midi.tracks) != 1:
        raise ValueError("Invalid MIDI track count")

    notes = []
    tracks = []
    tempos = {0: DEFAULT_TEMPO}
    meters = {0: DEFAULT_METER}
    end = 0
    for index, part in enumerate(midi.tracks):
        tick = 0
        programs = {}
        sounded = set()
        active = defaultdict(deque)
        for message in part:
            tick += message.time
            if message.type == "set_tempo":
                if not 1 <= message.tempo <= 0xFFFFFF:
                    raise ValueError(f"Invalid MIDI tempo at tick {tick}")
                tempos[tick] = Tempo(tick, message.tempo)
            elif message.type == "time_signature":
                if message.numerator <= 0:
                    raise ValueError(f"Invalid MIDI time signature at tick {tick}")
                meters[tick] = Meter(tick, message.numerator, message.denominator)
            elif message.type == "program_change" and message.channel not in sounded:
                programs[message.channel] = message.program
            elif message.type == "note_on" and message.velocity > 0:
                sounded.add(message.channel)
                active[message.channel, message.note].append((tick, message.velocity))
            elif message.type in ("note_off", "note_on"):
                pending = active.get((message.channel, message.note))
                if pending:
                    start, velocity = pending.popleft()
                    if start < tick:
                        notes.append(Note(index, message.channel, message.note, start, tick, velocity))

        for (channel, pitch), pending in active.items():
            notes.extend(Note(index, channel, pitch, start, tick, velocity)
                         for start, velocity in pending if start < tick)
        tracks.append(Track(index, part.name, programs))
        end = max(end, tick)

    return Score(midi.ticks_per_beat, end, tuple(sorted(notes, key=_note_order)),
                 tuple(tempos[tick] for tick in sorted(tempos)),
                 tuple(meters[tick] for tick in sorted(meters)), tuple(tracks))


def _map_slice(events, default, start, stop):
    carried = default
    selected = []
    for event in events:
        if event.tick <= start:
            carried = event
        elif event.tick < stop:
            selected.append(replace(event, tick=event.tick - start))
    return (replace(carried, tick=0), *selected)


def excerpt(score: Score, start: int, stop: int) -> Score:
    """Slice an interval in source ticks and carry both active maps to zero."""
    if not 0 <= start < stop <= score.end:
        raise ValueError(f"Expected a positive excerpt within 0..{score.end} ticks")
    notes = tuple(sorted((
        replace(note, start=max(note.start, start) - start, stop=min(note.stop, stop) - start)
        for note in score.notes if note.start < stop and start < note.stop
    ), key=_note_order))
    return replace(score, end=stop - start, notes=notes,
                   tempos=_map_slice(score.tempos, DEFAULT_TEMPO, start, stop),
                   meters=_map_slice(score.meters, DEFAULT_METER, start, stop))


def _put_map(events, changes, default, end, message_for):
    # A map with no explicit tick zero always starts at the SMF default.
    ordered = {0: default}
    for change in changes:
        if not 0 <= change.tick <= end:
            raise ValueError(f"Map event outside score: {change.tick}")
        ordered[change.tick] = change
    events.extend((tick, 1, message_for(change)) for tick, change in ordered.items())


def write_score(path: Path, score: Score) -> None:
    """Write deterministic editable SMF type 1 without changing its PPQ."""
    mido = _mido()
    if not 1 <= score.ppq <= 0x7FFF or score.end < 0:
        raise ValueError("Score requires a positive PPQ and a nonnegative terminal tick")
    tracks = sorted(score.tracks, key=lambda part: part.index)
    if not tracks or [part.index for part in tracks] != list(range(len(tracks))):
        raise ValueError("Score requires contiguous zero-based track indices")

    event_tracks = [[] for _ in tracks]
    _put_map(event_tracks[0], score.tempos, DEFAULT_TEMPO, score.end,
             lambda item: mido.MetaMessage("set_tempo", tempo=item.us_per_quarter))
    _put_map(event_tracks[0], score.meters, DEFAULT_METER, score.end,
             lambda item: mido.MetaMessage("time_signature", numerator=item.numerator,
                                           denominator=item.denominator))
    for track in tracks:
        events = event_tracks[track.index]
        if track.name:
            events.append((0, 0, mido.MetaMessage("track_name", name=track.name)))
        for channel, program in sorted(track.programs.items()):
            events.append((0, 2, mido.Message("program_change", channel=channel, program=program)))

    last_stops = {}
    for note in sorted(score.notes, key=_note_order):
        if not 0 <= note.track < len(tracks) or not 0 <= note.start < note.stop <= score.end:
            raise ValueError(f"Note outside score: {note}")
        if not 1 <= note.velocity <= 127:
            raise ValueError(f"Invalid MIDI note-on velocity: {note.velocity}")
        key = note.track, note.channel, note.pitch
        if note.stop < last_stops.get(key, 0):
            raise ValueError(f"Nested same-track same-channel pitch cannot be encoded FIFO: {note}")
        last_stops[key] = note.stop
        events = event_tracks[note.track]
        events.append((note.start, 4, mido.Message("note_on", channel=note.channel, note=note.pitch,
                                                   velocity=note.velocity)))
        events.append((note.stop, 3, mido.Message("note_off", channel=note.channel, note=note.pitch)))

    midi = mido.MidiFile(type=1, ticks_per_beat=score.ppq)
    for events in event_tracks:
        track = midi.add_track()
        previous = 0
        # Sort by clock and priority. Python's stable sort preserves tie order.
        for tick, _, message in sorted(events, key=lambda event: event[:2]):
            track.append(message.copy(time=tick - previous))
            previous = tick
        track.append(mido.MetaMessage("end_of_track", time=score.end - previous))
    midi.save(filename=path)
