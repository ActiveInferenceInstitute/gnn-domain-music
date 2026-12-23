# Publisher-score off-quarter MIDI challenge

The corpus contains two previously unregistered compositions from public-domain Mutopia editions. The publisher MIDI tempo maps select the departure and subsequent cuts. The corresponding LilyPond playback voices independently supply the order of quarter-note rates, elapsed spacer durations and fractional quarter phase for the first hidden tempo directive. The complete prefix is used only to verify the phase modulo one quarter note. The placement model receives no whole-quarter offset or target cut ticks from that evidence.

| Work | Public-domain edition | MIDI rates in quarter-note BPM | Hidden cuts in source ticks | Literal dwell lengths |
| --- | --- | --- | --- | --- |
| Bach, *Passacaglia*, BWV 582 | C. F. Peters, plate 8656, typeset by Urs Metzger | 72 → 64 → 15 → 72 | 327360, 327552, 327744 | 0.5, 0.5 quarters |
| Schubert, *Schwanengesang*, D. 744 | Breitkopf & Härtel, typeset by Ph. Raynaud | 27 → 7 → 30 | 28224, 28416 | 0.5 quarter |

The first hidden cut is half a quarter past the quarter grid in both works. In BWV 582, the timing proof comes from the dedicated tempo staff at lines 1621–1627, including its opening quarter pickup and its two literal eighth-note dwells. The organ score’s publisher MIDI uses layered pan-flute and recorder programs. In D. 744, the proof comes from the piano playback voice at lines 425–448 and the independent silent preroll at line 511. Its literal score uses eighth-note rates of 55, 15 and 60. These are 27.5, 7.5 and 30 quarter-note BPM in the source. The pinned MIDI tempo events encode 27, 7 and 30 quarter-note BPM, and the manifest records both representations.

The paired masks hold PPQ, score excerpt, source bytes, observed clock and meter samples, and the score’s ordered tempo and duration cues fixed. In each title, one clock window extends one eighth note to the left of the first hidden cut, one extends an extra eighth to the right of the last hidden cut, and the third applies both extensions. Each window admits at least two onset positions when evaluated from duration and visible endpoints alone. Exactly one of those onset positions has the publisher’s half-quarter phase. The selected masks and true target positions are benchmark annotations. They are not native inference inputs.

The two scores extend the previous reversible two-cut test in different ways. BWV 582 uses a reversible three-cut sequence. D. 744 uses a two-cut sequence with different rates at the two ends. They are two fresh works with six paired mask trials. Repeated windows over the same work do not constitute independent compositions. Selection used source directives and clock geometry before any new scored inference.

The [provenance](provenance.json) records the MIDI and LilyPond hashes, publisher engraving links, tick windows and source cue locations. The [enrollment](enrollment.json) records each allowed onset set and its phase-compatible subset. [Mutopia edition for BWV 582](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=741) · [Mutopia edition for D. 744](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1586)
