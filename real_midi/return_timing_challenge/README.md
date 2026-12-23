# Fresh publisher MIDI return timing challenge

Three previously unused public-domain Mutopia editions provide score-assisted tempo
timing cases. Both tempo breaks are masked. The stable, matching clock samples on
each side are observed. The timing cue supplies the excursion's duration from a
single LilyPond voice passage, with no onset or return position.

| Work | Original MIDI excerpt, exclusive end | Target ticks | Quarter-note BPM | Score duration | LilyPond lines |
| --- | --- | --- | --- | --- | --- |
| *Der Wanderer*, D. 493 | 31872–37248 | 34560, 35136 | 63 → 42 → 63 | 1.5 quarters | 730 |
| *Zum Rundetanz*, D. 983B | 3072–8448 | 5760, 6912 | 110 → 90 → 110 | 3 quarters | 232–233 |
| *Lachen und Weinen*, D. 777 | 19584–25152 | 22464, 24384 | 120 → 100 → 120 | 5 quarters | 817–820 |

All inputs use 384 ticks per quarter. Excerpt starts fall on the quarter grid.
The first registered mask starts at the first hidden target and ends one
eighth-note pulse after the second. The second mask starts one pulse earlier.
The third mask ends one pulse later. This gives nine distinct masks. The D. 777
targets fall halfway between whole-quarter ticks, so the cohort also tests a
departure and return that are off the quarter grid.

The [manifest](provenance.json) pins MIDI and LilyPond source bytes and links the
published engravings. Literal skips from the middle directive to the returned
tempo directive establish the excursion lengths. D. 493 uses a dotted quarter,
D. 983B uses a half plus a quarter, and D. 777 uses two halves plus a quarter.
The D. 983B passage is in the first rendition of a repeated source voice.
The [enrollment record](enrollment.json) records mask geometry checked before
native inference or scoring.

[Der Wanderer](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1556) ·
[Zum Rundetanz](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1560) ·
[Lachen und Weinen](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1588)
