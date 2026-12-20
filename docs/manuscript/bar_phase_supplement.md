# Disambiguating tempo entrances that share a score phase

Quarter-note phase repeats. Two legal entrances can both start on the
quarter grid even after the publisher's tempo order and dwell lengths
are given. This extension of the frozen off-quarter study compares a
quarter-phase arm with a bar-cycle arm on fresh publisher MIDI.

## Cue and test

The [bar-phase GNN](../../coupled_midi/models/bar_phase.gnn.md) keeps the
ordered state space, deterministic dwell, MIDI mask, capped notes and
meter and native transition. The bar arm additionally restricts first
entry to a source-derived phase in the witnessed meter cycle.

The source verifier sums the registered explicit playback spacers and
preroll, checks the tempo directives and meter, and retains the remainder
modulo the verified cycle. For a sequence split across named LilyPond
voices, it checks the literal composition order before summing their
prefixes. The excerpt offset places the absolute MIDI-clock residue
on the local grid. Here bar phase refers to a recurring position in
that clock. It does not require a printed or perceived downbeat.

The fresh publisher editions are [Suleika I, D. 720](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1584)
and [Der Musensohn, D. 764](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1558).
The two notated meters are 3/4 and 6/8. Each yields a three-quarter
cycle. The six prospectively enrolled masks retain two or three
quarter-legal entrances. Their fixed dwells are not randomized.
See the [corpus receipt](../../real_midi/bar_phase_challenge/README.md) and
[frozen inputs](../../coupled_midi/bar-phase-protocol.json).

As in the earlier study, every selected mask leaves a single start
after the longer constraint. Full-bar-separated aliases can still
satisfy both phases. The non-native structural test retains two such
aliases. Repeated masks of a fixed score passage do not create
independent observations. See [Field and Welsh](https://doi.org/10.1111/j.1467-9868.2007.00593.x)
for the general clustering issue.

## Reproduction

Install the [playable environment](../../playback/README.md) and Mido.
From the repository root, compile the registered constraints, run the
native ablation and regenerate descriptive statistics.

```sh
python -m coupled_midi.bar_phase_benchmark /tmp/music-bar-check --preflight
python -m coupled_midi.bar_phase_benchmark /tmp/music-bar-fresh
python -m coupled_midi.offquarter_statistics /tmp/music-bar-fresh/benchmark.json /tmp/music-bar-fresh
```

Open `listen.html` to compare **Score-phase timing** and **Bar-phase
timing**. The manuscript release adds candidate and posterior plots,
cut residuals, score-level denominators and a playable panel. Every
take includes editable MIDI.

## References

- [LilyPond displays of rhythm, including pickup declarations](https://lilypond.org/doc/v2.27/Documentation/notation/displaying-rhythms.html).
- [RxInfer reactive message passing](https://doi.org/10.1155/2023/6601690).
- [Factor graphs and the sum-product algorithm](https://doi.org/10.1109/18.910572).
- [mir_eval and transparent MIR evaluation](https://archives.ismir.net/ismir2014/paper/000320.pdf).
