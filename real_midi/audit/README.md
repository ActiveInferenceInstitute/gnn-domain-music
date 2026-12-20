# Independent public-domain attack-decoder audit registration

These works are distinct from every earlier development, held-out, fresh,
and reserve piece. Candidate selection used publisher rights, exact MIDI
events, and measurable polyphonic note masking before any model scores
were inspected. The complete publisher files are unmodified.

| Mutopia work | Source tick interval | Registered changes |
| --- | --- | --- |
| [Debussy, Première Arabesque, L. 66 No. 1](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1777) | 138240–150528 | 4/4 → 2/4 → 4/4 at 142848 and 143616 with constant tempo |
| [Schubert, Impromptu in A-flat major, D. 899 No. 4](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1552) | 0–12288 | 60 → 130 BPM and 4/4 → 3/4 at 1152 |

Both source files use 384 PPQ. These 32-quarter excerpts contain 124 and
146 notes respectively, with peak overlap of four and six sounding notes.
The established mask verifier passed every registered event for seeds
11, 29, and 47. Under the registered asymmetric protocol, the concealed
ground-truth attacks by seed are 11, 9, and 13 for Debussy and 3, 11, and
4 for Schubert. These are input properties, not recovery scores.

Run `python real_midi/audit/fetch.py --check` to verify the pinned files.
Run the same fetch command with `--directory PATH` to download into an
empty directory and verify byte size and SHA-256. The manifest gives each
source page, the exact direct MIDI link and the edition attribution.
Both source pages explicitly label the edition Public Domain.
[Mutopia license details](https://www.mutopiaproject.org/legal.html)
