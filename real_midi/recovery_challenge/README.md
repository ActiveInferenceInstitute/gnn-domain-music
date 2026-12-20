# Stable-meter edge-recovery challenge

Two new Schubert excerpts were selected from publisher MIDI by inspecting
the source clock events and the masked, cue-only activation conditions.
The corpus and mask seeds were registered before inference and scoring.
The selection intentionally favors known edge-recovery activation.

| Work | Source ticks, end exclusive | Registered tempo step | Meter | Interior selector active |
| --- | --- | --- | --- | --- |
| Impromptu in G-flat major, D. 899 No. 3 | 261120–266496, 14 quarters | 90→60 BPM at 263424 | 4/2 | 11, 29, 47 |
| Impromptu in F minor, D. 935 No. 1 | 378624–383232, 12 quarters | 80→60 BPM at 382464 | 4/4 | 47 |

Both excerpts retain authentic closing tempo events. Earlier tempo changes
elsewhere in the excerpt are visible. Each activated masked interval contains
one isolated source tempo step between two distinct observed anchor plateaus
and has no admitted interior or terminal re-entry. The two inactive
work–seed cases remain in the registration. The source excerpts peak at six
simultaneous notes each.

The work IDs, Mutopia edition identifiers, and bytes are disjoint from all
earlier collections, including the gate and tempo challenges. The
[provenance manifest](provenance.json) pins the exact original MIDI files,
source change ticks, and excerpt bounds. Mutopia labels both editions
Public Domain. [D. 899 No. 3 edition](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1193) · [D. 935 No. 1 edition](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1194) · [Mutopia licensing](https://www.mutopiaproject.org/legal.html)

Verify the source bytes and regenerate the [activation receipt](activation.json)
from the repository root in the project's Mido environment. This check calls
the production interior-run selector with the masks and visible-cue derived
meter status and re-entry evidence. It calls no predictor.

```sh
python3 real_midi/recovery_challenge/fetch.py --check
PYTHONPATH=.:playback python3 -m real_midi.recovery_challenge.activation
```
