# Meter-change proof extension III

Additive proof layer promoting both Chopin Op. 10/5 editions (PID 926) while
leaving parent, extension I, and extension II registries/engines unchanged.

- `chp-10-05-a4` and `chp-10-05-let` each have a 2/4 global of 85 full bars
  (170q), note voices `rechtsHAUPT` (166q) + `rechtsSCHLUSS` (4q) = 170q and
  `linksHAUPT` (166q) + `linksSCHLUSS` (4q) = 170q, with MIDI variants also
  170q.
- `MIDIdynamik` is a tempo-directive witness control voice (40 mid-piece
  tempo directives; total 2631/16q; not asserted bar-aligned). Its 40 marker
  positions plus the initial 116 BPM MIDI-block tempo match all 41 publisher
  MIDI tempo events (max quarter error 0.0, max BPM error 0.0002).
- Combined after extension III: 10/12 screening entries verified, 2/12 blocked
  (Saint-Saens Op. 94, Schubert D. 965), plus tracked Schubert D. 828
  verified; 11 total verified proof entries.

Files: `registry-extension-iii.json`, both locked `.ly` sources, shared
publisher MIDI `chopin-op10-05-publisher.mid`, and protocol/code in
`coupled_midi/meter_change_extension3*.py`, test
`coupled_midi/test_meter_change_extension3.py`.
