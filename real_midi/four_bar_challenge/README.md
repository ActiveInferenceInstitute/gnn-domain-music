# Fresh score-clock aliases two bars apart

Two previously unused public-domain Mutopia editions provide literal
tempo paths. Each registered MIDI mask leaves two or three legal starts
under the two-bar cue but only one under the four-bar source coordinate.
The periods are fixed by the two notated meters. The coordinate comes
from the publisher playback source and does not assert perceptual grouping.

| Work | Notated meter | MIDI rates in quarter BPM | Intermediate duration | Four-bar residue |
| --- | --- | --- | --- | --- |
| Mozart, K. 265 Variation V, guitar duet edition | 2/4 | 84 → 92 → 100 | 8 quarters | 0 modulo 8 quarters |
| Schubert, Psalm 23, D. 706 | 2/2 | 68 → 60 → 50 | 1 quarter | 6 modulo 16 quarters |

[The Mozart edition](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=2238)
marks the tempo directions immediately before the first, fifth and ninth
complete bars of the `varVA` MIDI part. The numbered bar checks label
the ends of bars. Counting them gives eight quarters before 92 BPM and
eight quarters between 92 and 100 BPM.

[The Schubert edition](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1135)
has an initial 68 BPM MIDI setting and explicit tempo directions
separated by one quarter near the end. Every spacer in the piano
playback voice is counted with exact rational duration, including
tuplets and the one-bar MIDI preroll. The result is 342 quarters
before 60 BPM. The native cue contains the repeating residue rather
than that absolute event location.

Each work uses three different masks registered before native
inference. The Mozart windows include an earlier alias, a later alias
and both aliases. The Schubert windows differ in width and admit the
same earlier alias eight quarters away. Within each work the reference
cuts are reused. The [enrollment receipt](enrollment.json) records the
visible brackets and the two supported onset sets. [Provenance](provenance.json)
pins edition links, raw MIDI, source files, excerpts and masks.
