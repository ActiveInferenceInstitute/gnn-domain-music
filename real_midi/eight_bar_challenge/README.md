# Fresh public-domain score-clock starts four bars apart

The two Mutopia editions and their three half-open MIDI tempo masks per
work were enrolled before native inference. Every mask retains exactly
two first starts under the four-bar coordinate, separated by four
notated bars. The new eight-bar coordinate retains one. Both paired
arms use the same masked MIDI, ordered source rates and dwell,
quarter/beats, meter, and inherited transition.

| Work | Meter | Publisher MIDI quarter BPM | Intermediate dwell | Four-bar residue | Eight-bar residue |
| --- | --- | --- | --- | --- | --- |
| Schumann, *Du bist wie eine Blume*, Op. 25 No. 24 | 2/4 | 30 → 27 → 30 | 1 quarter | 1 quarter modulo 8 | 9 quarters modulo 16 |
| Schubert, *Erlkönig*, D. 328 | 4/4 | 152 → 154 → 156 | 4 quarters | 8 quarters modulo 16 | 24 quarters modulo 32 |

[The Schumann edition](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1813)
marks *ritard.* and *a tempo* across bars 13–14. Its LilyPond
`Melody` voice sets 30 BPM and 2/4 before twelve checked bars.
The 27 BPM command follows a quarter note within bar 13. One
quarter rest completes that bar, and the next bar begins at 30 BPM.
The absolute playback prefix of 25 quarters yields the eight-bar
residue 9. The excerpts use the original PPQ 384. The first candidates
are ticks 6528 and 9600, and the reference return occurs at 9984.

[The Schubert edition](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1030)
marks the start of the *accelerando* at bar 135. Its MIDI score sets
152 BPM and includes `meloDynMidi`. Counting its literal spacers up
to `tempoAccA` gives 536 quarters. The next macro, `tempoAccB`, follows a
one-bar spacer. Four timing-neutral macros specify only instruments,
and the two tempo macros specify 154 and 156 BPM. The aggregate clock
gives eight-bar residue 24. The first candidates are ticks 199680 and
205824, and the next reference cut occurs at 207360. The following
acceleration steps fall outside the registered excerpt.

The 11, 29 and 47 masks widen outward by one eighth-note pulse per
edge between seeds. Each work reuses the same two publisher
reference cuts, so the six masks provide sensitivity to the bracket
rather than six independent musical excerpts. No tempo edits or MIDI
regeneration were applied to the downloaded publisher inputs. The
absolute score prefixes above are source-proof quantities. Native
inference gets the periodic coordinates after the excerpt rebase and
the supported onset sets. An eight-bar alias can still survive.

[Provenance](provenance.json) pins the source links, license notices,
download digests, playback proof line numbers and exact tick windows.
[Enrollment](enrollment.json) records each visible bracket and the
four-bar and eight-bar onset sets.
