## Harmonic inference after an unannounced modulation

An ensemble member who joins an ongoing phrase may have to infer its tonal center from chords that fit several keys. Evidence accumulated before a modulation can then favor the old key even as the new one gains support. We compare cumulative evidence with a leaky accumulator to ask when a shorter memory improves tonal-center identification. This cognitive task uses pitch content and locally inferred harmony, independent of the timing forecast in the preceding study.

The latent tonal center begins in one of twelve major keys. At an unannounced point it moves by a fourth, fifth or whole tone in either direction, according to the specified interval mixture. The model samples a diatonic triad at each chord event, giving the tonic its own probability. The resulting pitches can be dropped or shifted by a semitone. Both policies observe only the current and earlier pitch-class sets. They score an observed set $X_t$ by rewarding pitches in each candidate major scale, penalizing pitches outside it and adding support for an exact tonic triad. With compatibility score $c$, the update is

$$
E_t(k)=\lambda E_{t-1}(k)+c(X_t,k).

$$

The long-memory comparator uses $\lambda=1$. The adaptive policy uses $\lambda<1$. Each selects the highest-scoring key, retaining the previous key at a tie if it is among the candidates. We pair the policies on identical pitch observations and evaluate classification error over the full trial and over the first eight chords after modulation. Discounting should help when direct tonic evidence for the new key arrives after a lengthy opening in the old key. Severe corruption can make short-term evidence unstable and lead to premature reassignment.

This stimulus model excludes minor keys, voice leading, bass roles and expressive timing. For empirical validation, independent analysts would annotate key transitions and ambiguous spans in held-out ensemble passages. Performers would mark their perceived key at prespecified chord boundaries during a separate listening experiment with graded note masking. Comparison with those judgments would test whether an empirically estimated retention factor tracks adaptation latency and whether chord-order cues add predictive value beyond pitch-class compatibility.
