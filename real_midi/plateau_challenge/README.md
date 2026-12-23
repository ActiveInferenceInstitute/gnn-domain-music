# Public-domain intermediate-tempo challenge

Three fresh Schubert works from the Mutopia Project were registered from their
public MIDI event maps, score playback directives and mask geometry before any
inference or scoring. Each case withholds both targeted MIDI tempo changes,
retains two stable left MIDI tempo pulses and at least one right pulse, and
holds meter constant. Printed engravings, original LilyPond and original MIDI
are siblings from the same publisher edition. Their rights metadata and file
identities are in [provenance.json](provenance.json). These tests measure
recovery from jointly available masked MIDI and symbolic score evidence.

| Work | Excerpt in original ticks, exclusive end | Targets | Source rates in quarter BPM | Role |
| --- | --- | --- | --- | --- |
| *Der Tod und das Mädchen*, D. 531 | 61440–66048 | 64512, 65280 | 100 → 92 → 36 | Monotone progression across two quarters |
| *Liebe*, D. 983A | 19392–24000 | 23424, 23616 | 70 → 60 → 40 | Two adjacent hidden eighth-note pulses |
| *An den Mond*, D. 259 | 28032–32640 | 30720, 31104 | 60 → 36 → 60 | Reversible control for the monotone gate |

D. 983A uses one fixed tempo mask for all three seeds. A wider interval
would remove either the second 70 BPM observation or the only visible 40
BPM observation. It is one distinct tempo geometry. D. 531 and D. 259
each have three different registered windows. The [enrollment
receipt](enrollment.json) lists the prospective observed and withheld
pulses. The same MIDI score is evaluated on both sides of each comparison.

The publisher LilyPond files specify the ordered rates in a MIDI playback
voice. The benchmark normalizes their note units to quarter-note BPM.
D. 531 directives use half notes, D. 983A uses eighth notes, and D. 259
uses quarter notes. The benchmark labels these as edition playback
instructions. [Mutopia licensing](https://www.mutopiaproject.org/legal.html)
