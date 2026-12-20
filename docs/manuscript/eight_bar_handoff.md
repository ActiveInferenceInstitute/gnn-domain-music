# Handoff for continuing the GNN music timing studies

Start with the eight-bar study receipt, the four-bar replay, and one playable trial. Reproduce the frozen comparison before choosing a new cue or opening a new held-out score. This handoff describes the contracts to preserve, the first verification steps, and experiments that can distinguish additional score information from better inference.

## Working context

| Item | Location |
| --- | --- |
| Maintained repository | `/Volumes/GitVault/Local/worktrees/ActiveInferenceInstitute-gnn-domain-music-playable-midi` |
| Work branch when the study began | `codex/playable-rxinfer-midi` |
| Four-bar baseline revision | `60d75d9` |
| Local study workspace | `/Users/4d/Documents/Codex/2026-12-19/rev` |
| Portable release | `outputs/gnn-domain-music-eight-bar-study.zip` in the study workspace |
| Generated study | `outputs/eight-bar-study/` in the study workspace |
| Working scripts and receipts | `work/` in the study workspace |

Record the exact eight-bar candidate revision from the delivered verification receipt. Keep candidate identity, frozen-input identity, and rendered artifact identity separate. A source commit can precede the printable PDF and archive, and an archive can contain an input-hash manifest alongside files generated afterward. Start with `git status --short --branch` and check the linked worktree before writing. Follow [repository instructions](../../AGENTS.md), the [contribution guide](../HANDOFF.md), and the [manuscript instructions](AGENTS.md). For writes to GitVault use the repository lease and restrict staging to the study's owned paths. Preserve the baseline revision and all public protocol receipts. Use the project's reviewed workflow for future integration, deployment or worktree retirement.

## Model and artifact map

| Path relative to the repository | What to inspect |
| --- | --- |
| `coupled_midi/models/eight_bar.gnn.md` | Graph, ordered tempo states, transition, source phase input, and first-entry emission constraint. |
| `coupled_midi/eight_bar.py` | GNN contract checks, publisher coordinate reduction, local phase conversion, gate, native packet, and trace metadata. Inspect `eight_bar_source.py` for edition-specific source validation. |
| `coupled_midi/eight_bar_benchmark.py` | Pair assembly, prospective geometry checks, frozen dependencies, native call, score extraction, MIDI export, and statistics. |
| `real_midi/eight_bar_challenge/` | Publisher provenance, MIDI and score-source bytes, excerpt clocks, proof lines, and mask enrollment. |
| `coupled_midi/eight-bar-protocol.json` | Frozen inputs, parent protocol identity, selection criteria, and held-out seeds. |
| `coupled_midi/eight_bar_infer.jl` | RxInfer rules for known matrix transitions and categorical products that preserve literal zeros. Both fresh arms use this worker. |
| `coupled_midi/four_bar.py`, `four_bar_benchmark.py` | Immediate comparator and its historical study receipt. Keep its frozen source bytes intact. |
| `coupled_midi/score_translation.py`, `score_matrix_view.py` | How score and observation metadata reach the matrix and notation views. The historical freeze pins `score_translation.py`. |
| `coupled_midi/matrix_dashboard.py`, `phase_evidence_dashboard.py` | Assembly of offline score, matrices, evidence view, synchronized players and downloads. |
| `real_midi/engine.py`, `vendor/gnn_research/validation_rx.py`, `vendor/gnn_research/rx/worker.jl` | Execution boundary for categorical chains and the independent numerical audit. |
| `real_midi/score.py`, `real_midi/audition.py` | Editable MIDI serialization and tempo-aware audio timeline. |

In the release, open `dashboard.html` alongside its media and evidence. Read the study's `benchmark.json`, ordered cut table, statistics and verification receipt together. The benchmark identifies the arm and source for each observation. The cut table preserves signed errors at every registered target, including tolerance misses. The verification receipt is the source for runtime, replay, browser checks and artifact digests. The editable manuscript and PDF summarize the same comparison. Use the archive manifest to identify exact file names and hashes.

## From score to matrix to MIDI

1. **Verify the edition.** Hash the publisher LilyPond file and the actual MIDI bytes. Follow the registered source proof to the tempo directives and audit the playback clock, including any skips, tuplets, initial partial bar, preroll or repeated material that is supported by that proof. Schumann Op. 25 No. 24 uses complete bar checks and a note/rest around the internal tempo directive. Schubert D. 328 uses literal MIDI-layer spacers, a global rate, and checked tempo and instrument macros. The two proofs are edition-specific. Reject an ambiguous directive, an unsupported construct, a wrong checksum, or a mismatch between witnessed meter and source meter.
2. **Derive a coordinate.** In meter `n/d`, a bar is `4n/d` quarters. Retain the entry offset modulo eight such bars. Check that the eight-bar residue reduces to the registered four-bar residue. Subtract the excerpt origin in quarters and reduce modulo the same period before testing candidate pulse indices. Use exact rational arithmetic until presentation. Source score time, source MIDI ticks, local ticks and pulse indices are different coordinate systems.
3. **Hold the comparison fixed.** Both arms receive the same excerpt, hidden-window plan, visible evidence, tempo levels, dwell lengths, capped polyphonic notes, and meter-gate output. The four-bar arm supplies the common legal starts. The eight-bar arm zeros only the first-entry categorical emission at starts with an incompatible residue. The transition, state labels, pulse grid and initial distribution must agree. When the cue is inactive, the native packet and exports should reproduce the parent arm.
4. **Run native inference.** Both arms pass through RxInfer's categorical chain. Compare marginals against the independent forward–backward oracle and verify support/posterior changes separately from changes in the chosen onset. Follow the first-crossing posterior, the decoded first onset and the dwell-prefix additions to each cut. The common dwell means the two ordered cuts in a window share one placement decision.
5. **Trace into playback.** Inspect the source line and score cursor, prior and retained candidate markers, entry likelihood, latent posterior and reconstructed tempo events at the selected pulse. Listen to the four-bar and eight-bar takes on the same score interval. Export either take as MIDI and check absolute tick notes, meter events, tempo changes and PPQ. A changed tempo changes the conversion to playback seconds even when the notes and score ticks are identical.

The eight-bar cue adds the half-cycle that distinguishes two adjacent legal four-bar starts. The full absolute target onset is used to check registration and score the output. The native arm consumes the repeating residue through a support mask. The experiment evaluates reconstruction conditional on a known publisher edition, ordered rates, dwell and score coordinate. Inference of those cues from audio and perceptual eight-bar hypermeter are separate questions. For windows that retain several starts eight bars apart, the longer residue still leaves ambiguity.

## Numerical finding and protocol amendment

The first freeze used the inherited Julia worker on the fresh corpus. Both Python launchers stopped on Schubert at a maximum absolute deviation of `2.27e-5` against normalized forward–backward, above the existing `1e-6` audit threshold. Both the usual known `DiscreteTransition` update and generic categorical product floor structural zeros. A late onset requires a long survival path, and small invalid-path weights can become material after conditioning. Keep the initial freeze and this failed run in the evidence history.

The amended study keeps every publisher MIDI, tempo mask, seed, prior, transition, dwell, likelihood and audit threshold. Both fresh tempo arms use the same alternative RxInfer message rules. For known matrix `A`, the forward and backward messages normalize `A m` and `Aᵀ m` respectively. Categorical products normalize elementwise products without assigning mass to zero entries. The Julia graph passes messages in RxInfer. Python’s independent recursion remains an audit, and the historic workers remain pinned to their original paths. A zero-mass or nonfinite message raises an error.

Before extending to wider masks, audit both arms against the archived packets, reject impossible evidence explicitly, and measure the smallest legitimate path mass. The new worker implements known categorical matrices in this finite chain. A migration to learned transition matrices, approximate rules, or a new RxInfer release requires fresh rule and numerical tests.

## Reproduce

Run from the repository root and use an unused output directory for each run. The workstation below has existing environments. On another machine use a Python 3.14 and 3.15 virtual environment with the optional MIDI requirements, and instantiate the pinned Julia environment once before running offline. The existing four-bar evidence used Julia 1.13.4 and RxInfer 6.2.0. Read the eight-bar receipt for the exact runtime that produced the delivered bytes.

```sh
repo=/Volumes/GitVault/Local/worktrees/ActiveInferenceInstitute-gnn-domain-music-playable-midi
workspace=/Users/4d/Documents/Codex/2026-12-19/rev
p314="$workspace/work/tempo-anchor-py314/bin/python"
p315="$workspace/work/tempo-source-env/bin/python"
cd "$repo"

# For a new environment only, install into the selected virtualenv first.
# python -m pip install -r playback/requirements-midi.txt
# julia --startup-file=no --project=vendor/gnn_research/rx -e 'using Pkg; Pkg.instantiate()'
export PYTHONPATH="$PWD/vendor:$PWD"
export PYTHONDONTWRITEBYTECODE=1

for py in "$p314" "$p315"; do
  PYTHON="$py" sh run.sh check || exit
  "$py" -m unittest discover -s coupled_midi -p 'test_*.py' || exit
done

scratch=$(mktemp -d /Volumes/GitVault/Local/tmp/eight-bar-verify.XXXXXX)
"$p315" -m coupled_midi.eight_bar_benchmark "$scratch/preflight" --preflight
"$p315" -m coupled_midi.eight_bar_benchmark "$scratch/eight315"
"$p314" -m coupled_midi.eight_bar_benchmark "$scratch/eight314"
"$p315" -m coupled_midi.four_bar_benchmark "$scratch/four315"
```

Use `--midi-only` for a faster model check. Use the default audio run when comparing full output bytes and confirming the audible deliverable. Read benchmark `--help` before running a subset. A development run or `--only-work` smoke is useful for debugging and carries less evidence than a complete frozen run. If a historical freeze fails, identify the altered input with the recorded SHA-256. Recreate the exact historical candidate in a governed worktree or restore its approved bytes. A regenerated historical digest would defeat the replay.

After the native runs, the portable `tools/audit-eight-bar.py` checks the final benchmark and representative A/B MIDI events. See the source variants, `native-audit.json`, `verification.json`, and the initial protocol in the release. Workstation browser QA uses `work/eight-bar-ui-qa/check.py` with Playwright and the installed Chrome. Select the rejected start and use **Inspect eight-bar first-entry emission** to show the conditioned observed-emission cell. The audio take remains independently selected.

For a full audit:

- Verify every frozen input from its bytes. Confirm that each fresh edition has no source identity, MIDI digest or study work overlap with the prior corpora. Use the publisher's actual edition license and provenance record. A public-domain composition can have a MIDI edition with different rights.
- Confirm all registered mask windows independently in source ticks. Check minimum visible left samples, right visibility, fixed pulse lattice, the source meter witness and each competing pair's separation of exactly four bars. Report the candidate cardinality before and after the cue. Compare any same-phase one-start or multiple-eight-bar-start controls separately.
- Compare reports across runtimes using scientific fields such as per-mask trials, ordinal errors, metrics, active counts, model digest and input hashes. Check generated matrix and MIDI digests. Check actual relative file bytes from a representative take as well as its report fields. WAV bytes may depend on an audio renderer or runtime change, so use the recorded toolchain when claiming byte identity. A hash mismatch deserves an explanation with the extent of the difference.
- Replace unseen tempo and meter truth with missing values in a copy of the case. Identical native packets confirm the masking boundary for those fields. Independently confirm that the phase input path carries only a residue. A packet test alone cannot establish that if the excerpt registration leaks the answer.
- Reproduce the immediately preceding four-bar results in full against the retained `work/four-bar-fresh/` or `work/four-bar-replay/` reference. Check byte identity of benchmark, MIDI and matrices where the toolchain matches. Attribute earlier cases to their recorded receipts unless you actually run them again. A regression test is narrower than a full native replay.
- Open the final offline dashboard in Chromium and serve the release over a local HTTP server as a second check. Disable networking for the offline smoke if practical. Play the two fresh works and both inference arms. Seek from a rejected marker, switch the playing take without losing the score position, then select another matrix trace while the audio take stays independent. Verify keyboard operation, focus and readable headings at narrow widths. Inspect browser console errors and verify downloaded MIDI opens with the advertised note, tempo and meter events.
- Print the final HTML manuscript and inspect each PDF page at full size. Confirm every figure caption names its comparison, units, sample size and displayed window. Check figure labels, stable references, links and page breaks. Archive only after the final assets exist. Open the resulting ZIP, test every entry, and compare the packaged dashboard, PDF, receipts and frozen sources with their release digests.

## Historical comparisons to protect

| Behavior | Existing lineage to consult |
| --- | --- |
| Long-gap attack recovery and active-note recall | `benchmark`, `refined_benchmark`, `guarded_benchmark`, `capped_benchmark`. Track false attacks separately from recall. |
| Schubert tempo failures and meter-sensitive gating | `tempo_gate_benchmark`, `tempo_recovery_benchmark`, `tempo_edge_challenge`, and `tempo_anchor_benchmark`. Retain meter-active and meter-inactive cases. |
| D.935 No. 2 intermediate tempo | `tempo_plateau_benchmark` and `real_midi/plateau_challenge/`. Check both cut positions and intervening rate. |
| D.259 return and early cuts | `tempo_return_benchmark`, `tempo_return_timing_benchmark`, and `tempo_return_phase_benchmark`. Check return-to-entry rate and the two separate cut positions. |
| D.777 off-quarter entrances | `offquarter_benchmark`. Preserve the publisher's fractional phase in the excerpt coordinate. |
| Legal starts within and across bars | `bar_phase_benchmark`, `score_cycle_benchmark`, `four_bar_benchmark`, then the eight-bar study. Preserve each parent freeze and comparator. |

Read full reports for the denominator. Ordered exact-cut count and mean absolute error include every target. Event matching within one quarter is a separate outcome. Common-matched paired MAE is conditional on matching under both arms, and can exclude precisely the alias misses the experiment addresses. Give per-mask and per-work results and put work count beside trial count. Resampling individual cuts as independent observations would overstate precision. Document whichever trials have identical rendered tempo despite changed marginals, and any regression even if the pooled score improves.

## Recommended next experiments

1. **Prove what eight-bar phase leaves unresolved.** Add or locate an independently defined case with legal starts eight bars apart, confirm they both survive, and expose both modes in the dashboard. Include a no-cue/mismatched-meter negative control and an active narrowing case with a fixed comparator. Record choice and abstention as separate results.
2. **Compare contextual evidence with another phase bit.** A sixteen-bar residue is an interpretable ordered control, but it supplies another coordinate bit from the publisher. A new inference question is whether score-aligned bass, harmonic arrivals, phrase repetition, or attack patterns distinguish remaining aliases without revealing the onset. Start with a small symbolic feature model and ablate one feature family at a time. Score-information and inference comparisons should have separate columns.
3. **Evaluate uncertain alignment and meter.** Add small controlled score-to-MIDI origin error, pickups, meter changes, and tempo-coordinate denominator changes. Prefer a learned or conservative soft emission with explicit fallback over silently adjusting an exact residue. Test whether genuine alternatives retain posterior mass when the source or meter witness is uncertain.
4. **Hold out edition families and preserve failures.** Build broader coverage with authors, meter types, tempo shapes and encoding idioms. Split by work and edition family before recording native outputs. Keep a registry of screening results, including pieces with no legal alias, sources with unsupported syntax, and enrolled windows that fail to improve. Report performance by distance and by work.
5. **Stress duration assumptions.** Compare the fixed dwell decoder with explicit uncertainty over intermediate dwell, where evidence supports it. Keep the GNN transition and all likelihoods declared, show the posterior over starts and cut durations, and check exported notes and meter independently. Include cases with a return to the original tempo and adjacent same-rate sections.
6. **Document the inference boundary in the UI.** Keep engraving, publisher source-clock proof, masked observation, native matrices and rendered MIDI linked at a common pulse. Explain zeros in entry-state support with the rule that produced them. Display uncertainty, exported tempo, and audibility on distinct scales. For every new study, test direct downloads and synchronized seeking after packaging.

Send a continuation packet containing the exact revision and archive hashes, current report and source license links, the newest frozen protocol and previous replay receipt, the shape of remaining ambiguities, and any incomplete tests. Include the precise command that first failed if verification is blocked. Keep raw publisher evidence and official reports alongside the analyzed tables so the next agent can verify the result without recovering conversation history.
