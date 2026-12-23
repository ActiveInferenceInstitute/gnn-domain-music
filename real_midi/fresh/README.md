# Fresh public-domain MIDI registration

These four works were registered before running the new recovery model on
their bytes. Selection used individual Mutopia publisher rights, the actual
MIDI metadata, simultaneous notes, and changes that can be fully hidden by
the established asymmetric mask. The musical works are separate from the
three development works and the four previous held-out works. Composers
may recur.

| Source | Source tick interval | Registered change |
| --- | --- | --- |
| [Beethoven, Piano Sonata No. 32/I, Op. 111](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1022) | 20736–33024 | 52 to 128 BPM at 25104, in 4/4 |
| [Schubert, Impromptu in E-flat major, D. 899/2](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1551) | 185856–198144 | 160 to 130 to 160 BPM at 190464 and 192768, in 3/4 |
| [Grieg, In the Hall of the Mountain King](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1888) | 70656–82944 | 138 to 154 BPM at 75264, in 4/4 |
| [Beethoven, Symphony No. 7/I, Op. 92](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=891) | 90624–102912 | 56 to 146 BPM and 4/4 to 6/8 at 95232 |

All four source MIDI files are 384 PPQ. The 32-quarter excerpts have peak
overlapping note counts of 5, 6, 6, and 15 in the order listed above. Op. 111's
tempo event is off the eighth-note grid. The existing mask verifier hides both
adjacent samples for every registered change at seeds 11, 29, and 47. The source
event itself remains at its original tick in the publisher MIDI.

The committed files contain the complete original publisher MIDI, without
editing or re-encoding. Check the pinned bytes offline with
`python real_midi/fresh/fetch.py --check`. To fetch into an empty directory,
use `python real_midi/fresh/fetch.py --directory PATH`. The manifest records
publisher URLs, MIDI sizes, SHA-256 hashes, and edition credits. Each source
page explicitly labels the edition Public Domain. [Mutopia license details](https://www.mutopiaproject.org/legal.html)
