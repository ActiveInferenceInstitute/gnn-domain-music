# Mutopia tempo-change holdout

Four new polyphonic excerpts were selected from publisher-provided MIDI using
the unmasked source event maps and note intervals. The registration was fixed
before scoring any recovery. No work, Mutopia identifier, or MIDI hash appears
in the earlier corpus, heldout, fresh, reserve, or audit collections. This
design intentionally samples tempo transitions.

| Work | Source tick bounds | Registered tempo changes | Meter evidence |
| --- | --- | --- | --- |
| Beethoven, Tempest I | 230400–244224 | 40→224 BPM at 235584 and 224→40 at 240576. The first jump coincides with re-entry after a full quarter-note rest. | Remains in 4/4 |
| Chopin, Fantaisie-Impromptu | 56832–69888 | 168→60 BPM at 61440 and 60→90 at 64512, over continuous note activity. | Remains in 4/4 |
| Schubert, Impromptu D. 935 No. 3 | 313344–326400 | 80→50 BPM at 317952, shortly after a full-score rest. | Remains in 2/2 |
| Beethoven, Kreutzer I | 15360–28032 | 32→284 BPM at 20352, with violin and piano. | 3/4→4/4 at 20352 |

All four files use 384 ticks per quarter. Registered excerpts contain 33–36
quarter notes and peak overlap ranges from three to seven notes. The
established `dropout` and `change_gap` masks were checked with seeds 11, 29,
and 47. Every target frame was hidden by the `change_gap` mask.

Each edition is labeled **Public Domain** by Mutopia. [Provenance](provenance.json)
records the publisher's per-work rights and download links, original byte
counts, SHA-256 pins, and exact half-open excerpt bounds. The original MIDI
bytes sit alongside the manifest.

```sh
python3 real_midi/tempo_holdout/fetch.py --check
```

To fetch a second copy, provide an empty `--directory`. The fetcher verifies
each original before writing it and checks any existing file against the same
pins. [Mutopia licensing](https://www.mutopiaproject.org/legal.html)
