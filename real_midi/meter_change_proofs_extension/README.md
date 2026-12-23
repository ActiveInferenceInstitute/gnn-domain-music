# Meter-change proof extension I

Additive proof-extension layer for the continuation program's LilyPond
playback-clock work. The frozen parent registry, proof engine and source
measurer under `real_midi/meter_change_proofs/` and `coupled_midi/` are
byte-identical and continue to verify 4 of 12 screening entries.

## Promoted tracked entry

`schubert-d828` (Mutopia PID 1549, `SchubertF-D828_DieJungeNonne.ly`,
CC0/Public Domain) is promoted from `still_unsupported_no_registered_proof`
to `verified_meter_change_proof_extension`:

- exact source SHA-256 `ca507bc64f9dae8ada33560df7d25318feb306755faf99ac436699ecfcf180f9`
- 12/8 constant meter with one `\partial 2.` pickup; `TEMPOBASE = \tempo 4=120`
  (line 76), `TEMPOFIN = \tempo 4=90` (line 77), and `SILENCE` dotted-half
  pickup (line 865, used by the three MIDI staves at lines 869–871)
- extended Italian-note and `\repeat tremolo 6` unfolding parser measures
  `chant`, `pianoHaut`, `pianoBas` and `dynMidiPiano` at exactly 564 quarters
  (94 whole 12/8 bars), with the `dynMidiPiano` prefix before `\TEMPOFIN` at
  558 quarters (93 bars); `SILENCE` is 3 quarters
- resulting clock: default 60 BPM at 0q, 120 BPM at 3q, 90 BPM at 561q, total
  567q; publisher MIDI `SchubertF-D828_DieJungeNonne.mid` matches all three
  tempo changes within 0.06q and 0.05 BPM (actual max errors 0q and 0.0001 BPM)

## Preserved screening blockers

All eight screening entries across Chopin Op. 10/5 (×2), Chopin Op. 25/2
(×4), Saint-Saëns Op. 94 and Schubert D. 965 remain
`still_unsupported_no_registered_proof`.

The four Chopin Op. 25/2 editions are shipped here only as read-only parser
probes: the extended grammar parses all linear voices to exactly 277 quarters
(German names, balanced Scheme removal, zero-duration grace notes, braced
sibling simultaneous voices), but the publisher MIDI places the `\tempo 2=10`
event at 268.578125q (coincident with a note onset) versus the source-modeled
806/3q = 268.666667q, a 0.088542q mismatch exceeding the 0.06q clock
cross-check tolerance. They remain blocked and are not proof entries.

## Files

- `registry-extension.json` — extension registry: promoted D.828 record plus
  four Chopin Op. 25/2 diagnostic probes; pins parent registry SHA-256.
- `SchubertF-D828_DieJungeNonne.ly` / `.mid` — locked source and publisher MIDI.
- `a4-PS-chopin-25-02-i.ly`, `a4-chopin-25-02-wfp.ly`,
  `letter-PS-chopin-25-02-i.ly`, `letter-chopin-25-02-wfp.ly`,
  `chopin-op25-02-publisher.mid` — read-only diagnostic probe inputs.

Verify with:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/vendor:$PWD" \
  python3.15 -m coupled_midi.meter_change_extension \
  --registry real_midi/meter_change_proofs_extension/registry-extension.json \
  --sources real_midi/meter_change_proofs_extension \
  --receipt /tmp/proof-verification.json \
  --diagnostics-receipt /tmp/parser-diagnostics.json
```
