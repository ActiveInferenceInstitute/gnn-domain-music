# Score-cycle timing challenge

The challenge uses publisher MIDI and LilyPond from two previously
unevaluated public-domain Schubert editions, [An den Mond, D. 296](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1581)
and [Im Frühling, D. 882](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1550).
D. 296 is a different setting from the earlier D. 259. Both editions are
typeset by Ph. Raynaud. The manifest pins original publisher bytes and
each work's license and engraving.

| Work | Notated meter | Tempo order in quarter BPM | Interior dwell | Original MIDI onset | Two-bar residue |
|---|---|---|---|---|---|
| D. 296 | 3/4 | 46 → 42 → 34 | 3 quarters | 87168 ticks | 5 quarters modulo 6 |
| D. 882 | 4/4 | 56 → 52 → 48 | 1 quarter | 61440 ticks | 0 quarters modulo 8 |

D. 296's literal MIDI playback voice concatenates A, B, B, and C.
The prefix through the first change includes all three completed
sections, the active C prefix and the notated MIDI preroll. D. 882 uses
one explicit MIDI spacer voice with the verified preceding 56 BPM
directive and preroll. The first and second target directives are on the
same source line, followed by a third directive outside the target
sequence, which bounds the eligible right witness.

The added cue is bar parity in the selected publisher MIDI clock,
computed as the verified score prefix modulo twice the fixed bar
duration. This does not encode absolute event position or assert an
independently annotated phrase or perceptual accent. Both native arms
receive the same ordered tempo values, durations, visible MIDI brackets,
and ordinary bar-phase support.

D. 296 has an early-one-bar window, a late-one-bar window and a
symmetric window admitting both adjacent-bar aliases. The surrounding
right witness in D. 882 does not allow a later alias, so its three
distinct windows all admit the preceding-bar alias. This variation
is within the same score passage and is not three independent works.
All six masks were enrolled without looking at native posteriors or
scores. Two or three entrances remain legal under ordinary bar phase
and a single entrance survives the two-bar residue. Other cases can
leave aliases that differ by one complete two-bar cycle.
