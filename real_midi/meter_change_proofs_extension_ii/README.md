# Meter-change proof extension II

Additive proof layer promoting all four Chopin Op. 25/2 editions (PID 757)
while keeping the frozen parent registry, parent proof engine, and proof
extension I byte-identical.

## Verified entries (4)

- `a4-PS-chopin-25-02-i`
- `a4-chopin-25-02-wfp`
- `letter-PS-chopin-25-02-i`
- `letter-chopin-25-02-wfp`

Each source is locked by SHA-256 and the shared publisher MIDI has SHA-256
`5f48d26f027abf905958571865de36ea3e86a513ed6953b76a24f2af5397e041`.
Constant `2/2` with one `partial 4` pickup gives 277 quarters (1q pickup plus
69 full bars). Under the extended grammar all linear voices parse to exactly
277q for every edition (`global`, `rechts`, `keile`, `pedal` where present,
`links`; letter-wfp has no `pedal` macro).

## Grace-attached tempo event

The single `times 2/3` block carries an eighth-note `grace es` immediately
after the `tempo 2=10` directive. LilyPond's Notation Reference specifies that
each grace note in MIDI output has length 1/4 of its actual notated duration.
The grace note's actual duration is `1/2 * 2/3 = 1/3q`, so its performed MIDI
length is `1/12q`. The tempo event therefore sounds at `806/3 - 1/12 =
3223/12q`, within `0.005208q` of the publisher MIDI tick position `268.578125q`
(inside the 0.06q cross-check tolerance). All other 15 tempo events (initial
`2=112` at 0q plus 14 direct ramp marks and the `2=50` event at 269q) use
direct notated positions. All 16 events per edition match the publisher MIDI
clock within tolerance: max quarter error `0.005208`, max BPM error `0.0006`.

## Combined boundary

- Parent screening: 4/12 verified, 8 blocked (unchanged).
- Extension I: tracked Schubert D. 828 verified (unchanged).
- Extension II: 4 Chopin Op. 25/2 screening entries verified.
- Combined: **8/12 screening entries verified, 4/12 blocked** (Chopin Op.
  10/5 x2, Saint-Saens Op. 94, Schubert D. 965), plus tracked D. 828
  verified; **9 total verified proof entries**.
- Extension I's four Chopin diagnostic probes are superseded by these proofs
  but its registry and diagnostics remain untouched.

## Files

- `registry-extension-ii.json` — extension II proof records and frozen parent
  metadata.
- Four locked `.ly` sources and publisher MIDI `chopin-op25-02-publisher.mid`.
- Code: `coupled_midi/meter_change_extension2.py`,
  `coupled_midi/meter_change_extension2_benchmark.py`,
  `coupled_midi/test_meter_change_extension2.py`,
  `coupled_midi/meter-change-extension-ii-protocol.json`.
