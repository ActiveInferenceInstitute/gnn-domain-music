# Tempo gate activation challenge

This challenge selects public-domain changes where the existing cue-only
detector finds a rest-to-attack witness inside a tempo plateau gap, while
visible meter anchors on the two sides disagree. Selection used source
event maps and masked observations before any inference or recovery scoring.
The resulting sample is deliberately enriched for meter-gate suppression.
It should not be used to estimate activation frequency or broad improvement.

| Work | Source excerpt, end exclusive | Joint change | Witnesses suppressed at seeds 11, 29, 47 |
| --- | --- | --- | --- |
| Mozart, Fantasia for piano four hands, K. 594 | 41472–50688, 24 quarters | At 44926, about 60→116 BPM and 3/4→4/4 | 44928, 44928, 44928 |
| Beethoven, Overture to Egmont, Op. 84 | 49920–61440, 30 quarters | At 55296, about 84→168 BPM and 3/2→3/4 | 55680, 55488, 55488 |

Mozart's archived MIDI repeats equivalent clock events across staves at
44926 and 44928. The source reader normalizes the clock map and the attack
is on the 44928 pulse. Mozart has roughly 2½ quarters of complete silence
before that re-entry. Egmont has a witness under the masked-note detector,
although the full-score note intervals are continuous nearby. This challenge
tests the gate under both kinds of observed witness. Neither selected excerpt
provides a stable-meter admission control.

The exact original bytes, original MIDI event positions, and publisher
metadata are pinned in [provenance.json](provenance.json). The two works
and byte identities are disjoint from the earlier corpus, heldout, fresh,
reserve, audit, and tempo_holdout collections. Both Mutopia editions are
explicitly labeled Public Domain. [Mozart edition](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=570) · [Beethoven edition](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=547) · [Mutopia licensing](https://www.mutopiaproject.org/legal.html)

Verify the MIDI pins and reproduce the [selection receipt](activation.json)
from the repository root in the normal Mido environment. The selection check
builds cases with the established asymmetric change-gap masks and computes
witness and meter-gate status from visible cues. It performs no inference.

```sh
python3 real_midi/gate_challenge/fetch.py --check
PYTHONPATH=.:playback python3 -m real_midi.gate_challenge.activation
```
