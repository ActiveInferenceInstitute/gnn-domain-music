# Single right tempo anchor challenge

Three source excerpts were registered before any inference or scoring.
Selection inspected the source MIDI event maps and the visibility of the
tempo and meter cues under the established asymmetric change-gap mask.
An eligible gap ends at the last modeled eighth-note pulse, has two
consistent immediately preceding visible tempo cues, and has a left–right
tempo span of at least 0.24 on the log scale. Two visible meter cues on the
left and the last visible meter cue on the right agree. This targeted
cohort measures activation under sparse support.

| Work | Source ticks, end exclusive | Target and geometry | Eligible seeds |
| --- | --- | --- | --- |
| Schubert, Impromptu D. 935 No. 2 | 269568–274752 | Final step at 274176. The eligible gap spans the intermediate 68 BPM step and has visible anchors 80→40 BPM in 3/4. | 47 |
| Schubert, Suleika II D. 717 | 159744–165504 | Final step at 164640. The eligible gaps have visible anchors 95→30 BPM in 3/4. | 11, 29 |
| Schubert, Quartettsatz D. 703 | 519936–524544 | Final step at 524160. The source ends one quarter later and all three masks leave no visible right tempo cue. | None, negative control |

The noneligible trials remain in the registration. For *Suleika II*
at seed 47 there are two available right tempo cues, so that gap does
not exercise the terminal-single-anchor condition. For D. 935 No. 2
at seeds 11 and 29, the masks leave no available right tempo cue.

The [provenance manifest](provenance.json) pins the source bytes, target
positions, and original Mutopia metadata. Each row links both to the
engraving PDF and to the LilyPond source that produced the publisher
edition. The three works, edition identities, and bytes are disjoint
from all prior collections. [Mutopia licensing](https://www.mutopiaproject.org/legal.html)

From the repository root, verify the source files and reproduce the
[cue-only activation receipt](activation.json) in the normal Mido
environment.

```sh
python3 real_midi/anchor_challenge/fetch.py --check
PYTHONPATH=.:playback python3 -m real_midi.anchor_challenge.activation
```
