# Beyond eight-bar timing corpus

Four excerpts from three fresh CC0-1.0 / Public Domain Mutopia editions enrolled before native inference, with edition-family metadata and a complete screening registry of all 74 indexed `mutopia-broad` entries (`screening.json`). None overlap in SHA-256 or Mutopia ID with any of the 48 prior corpus works.

| Excerpt ID | Composer / Edition family | Meter | Publisher MIDI BPM | Dwells (q) | Role | 4b → 8b → 16b starts |
| --- | --- | --- | --- | --- | --- | --- |
| `bach-bwv651` | Bach · `bach-organ-takt-markers` (CC0-1.0, PID 633) | 4/4 | 72 → 68 → 64 | 0.5 | Unresolved 8-bar alias (off-quarter 417.5q) | 3 → 2 → 1 |
| `bach-bwv847` | Bach · `bach-keyboard-italiano-bar-markers` (CC0-1.0, PID 550) | 4/4 | 160 → 40 → 96 | 4.0 | Active 8-bar narrowing comparator | 2 → 1 → 1 |
| `chopin-op28-4` | Chopin · `chopin-midi-dynamics-pickup` (CC0-1.0, PID 921) | 2/2 (`\partial 4`) | 48 → 46 → 44 → 45 → 47 | 0.5, 0.5, 0.5 | Unresolved 8-bar alias (pickup + 4-cut) | 3 → 2 → 1 |
| `chopin-op28-4-return` | Chopin · `chopin-midi-dynamics-pickup` (CC0-1.0, PID 921) | 2/2 (`\partial 4`) | 42 → 36 → 42 | 2.0 | Return-tempo & dwell-stress test | 1 → 1 → 1 |

Every edition carries a dedicated exact-rational LilyPond playback-clock proof in `coupled_midi/beyond_eight_bar_source.py`. See `provenance.json`, `enrollment.json`, and `screening.json` for exact SHA-256 digests, line numbers, licenses, and excluded candidates (including Rachmaninoff Op. 23 No. 2 excluded for CC-BY-SA-4.0 license and Schubert Erlkönig alternate edition PID 1621 excluded as a duplicate work).
