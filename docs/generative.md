# Switching ensemble with delayed evidence

The v2 study separates delayed filtering from physical timing control. Run one matched performance with `PYTHONPATH="$PWD/vendor:$PWD" python3.14 -m scripts.generative --seed 1000 --scenario delayed_duet`. Run `python3.14 -m unittest discover -s tests -p test_generative.py` with the same module path.

## Reproduction and scope

- Development uses seeds 1000–1063 in a two-player ensemble. The held-out comparison uses seeds 50000–50127 in a four-player ensemble with longer and less reliable timing and cue streams. Tempo and leadership use independent refresh chains. All policies share one exogenous score, disturbances, cues, accuracy draws, loss draws and packet schedules. Timestamp measurements are policy-specific when an actuator changes the onset trajectory.
- `fixed_playback` retains the natural oscillator and uses emission-dated inference for diagnostics. The `delivery_control` comparator dates a signal at receipt. The `emission_control` candidate instead inserts each report at its tagged historical beat and recomputes the affected likelihood suffix. The two controllers share the same phase rule and actuator limit; the controller only sees delivered evidence. The latest timing packet remains usable until replaced and its phase-correction gain decays with age.
- The outcome is mean within-beat onset spread in milliseconds. The first complete sequence of three beats at or below 18 ms determines recovery latency after the impulse at beat index 12. A performance without such a sequence is retained as censored, with numeric recovery set above every attainable latency for aggregate summaries. Joint latent log loss and conditional-mean period absolute error are evaluator diagnostics. The mean paired contrast subtracts receipt dating from emission dating, with standard error computed across performances.
- Lean verifies `delayed_update_identity` by direct normalization and propagation. It also verifies `no_delay_difference` and `stable_no_delay_contraction` for noise-free, same-beat, unclipped correction with a common target. The proof does not imply that clipped controls using stale packets contract every ensemble state. An independent finite path test checks the filter with out-of-order packets. Other tests check public release boundaries, actuator bounds, invariant trajectory prefixes and censored recovery.

## Independent microcase recipe

A binary state begins uniform. A signal emitted at beat zero matches state zero with likelihood 0.8 and state one with likelihood 0.2. Its posterior at emission is 0.8. When it arrives at the next beat and is backdated, mix this posterior with the uniform prior using refresh probability 0.25. The resulting `emission_dated_probability` is $0.75 \times 0.8 + 0.25 \times 0.5 = 0.725$. Dating the same observation at delivery gives `delivery_dated_probability` of 0.8.

Two voices start at phases −10 and +10 ms. Give them a uniform reference, gain 0.25, retention 0.8 and no disturbance. Correction adds +2.5 ms to the first and −2.5 ms to the second. The next phases are −6 and +6 ms, giving `corrected_spread_ms` equal to 12.
