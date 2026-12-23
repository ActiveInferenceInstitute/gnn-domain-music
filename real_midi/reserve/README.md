# Reserve public-domain MIDI registration

This second held-out cohort was frozen before any model scoring. It uses
three works absent from the development, first holdout, and fresh
registrations. Selection used publisher rights and unmodified MIDI metadata.
Each excerpt is 32 quarter notes at 384 PPQ.

| Mutopia work | Source tick interval | Registered changes |
| --- | --- | --- |
| [Beethoven, Appassionata, Op. 57, III](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=937) | 374784–387072 | 134 → 140 → 148 → 157 → 166 BPM at 379392, 380160, 380928 and 381696, in 2/4 |
| [Schubert, Impromptu in C minor, D. 899/1](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1192) | 0–12288 | 88 → 44 → 88 BPM at 1536 and 2688, in 4/4 |
| [Liszt, Ballade No. 2 in B minor](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=236) | 37056–49344 | 6/4 → 4/4 at 41664 with constant tempo |

The excerpts contain 308, 70, and 63 notes respectively, with peak overlap
of 7, 4, and 5. The established asymmetric mask verifier passed all
registered changes for seeds 11, 29, and 47. The Liszt tempo is a visible
control channel. The four Appassionata target windows can touch or overlap;
that work measures recovery through a tempo ramp.

The repository carries each full publisher MIDI without modification or
re-encoding. Verify offline with `python real_midi/reserve/fetch.py --check`
or fetch into a new directory with
`python real_midi/reserve/fetch.py --directory PATH`. The provenance
manifest records exact URLs, byte sizes, SHA-256 identities, and edition
credits. Each individual source page explicitly lists Public Domain.
[Mutopia license details](https://www.mutopiaproject.org/legal.html)
