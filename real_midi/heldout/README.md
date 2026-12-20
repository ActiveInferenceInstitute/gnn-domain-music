# Held-out Mutopia excerpts

The four publisher MIDI files are byte-for-byte copies. The provenance
manifest pins the original download, SHA-256, source edition, excerpt bounds
and scoring targets in source PPQ ticks. Mutopia explicitly labels every
selected edition Public Domain. [Mutopia licensing details](https://www.mutopiaproject.org/legal.html)

The selection was fixed before reviewing any baseline or candidate inference
output. It covers two distinct tempo-and-meter changes, a tempo-only
section boundary, and several changes within a continuously varying tempo
map. These are new works relative to the baseline development corpus
(Beethoven's *Pathétique*, Bach BWV 910 and Schumann's *Träumerei*).

| Edition | Excerpt span in source ticks | Selected targets |
| --- | --- | --- |
| [Mozart, Fantasy in D minor](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=2034) | 89088–101376 | 60 to 120 BPM and 2/2 to 2/4 at tick 93648 |
| [Mozart, guitar-duo variations](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=2236) | 190464–202752 | 120 to 84 BPM and 2/4 to 4/4 at tick 195072 |
| [Lutkin, The Lord Bless You and Keep You](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=2239) | 22656–35712 | Tempo changes at ticks 24960, 28032 and 32640 in fixed 4/4 |
| [Schubert, Impromptu in F minor](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1689) | 276480–290304 | 95 to 175 BPM at tick 281685 in fixed 3/8 |

The Mozart fantasy and Schubert tempo changes are off the eighth-note grid.
These MIDI files are symbolic transcriptions or arrangements. The changes
reported here are actual MIDI metadata in the selected editions.

Verify the shipped corpus offline with `python real_midi/heldout/fetch.py --check`.
