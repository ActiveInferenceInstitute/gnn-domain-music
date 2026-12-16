# Prospective paired replication

## Design

This is a fresh simulation experiment. It tests the published policies on new worlds from the existing independent generator. Reproducing an estimate under this generator does not establish a fit to field observations. The primary and second studies each specify a question, orientation, unit, baseline, proposed policy, recovery measure, stress manipulation and single-factor intervention in the matching protocol file.

The public registration commit precedes the first draw. After checking all twenty protocol commits on GitHub, draw 32 random bytes per study once using the operating system. Hash the study identifier, salt and index as specified by the runner. Use the first 64 bits as an unsigned label. Check for duplicate labels across studies and against the preceding experiment. Publish the complete draw record, including its registration commit and label digest. Development checks use labels 10001 through 10004. Stop and document a collision or implementation error. Never replace a draw after inspecting results.

## Analysis

Use 512 independent labels per study, with common labels across the mechanism, stress and restoration settings. Hold both policies to the same released observations. The registered primary estimate is the stress mean paired gain. The sign is positive for improvement, with proposal minus baseline for maximization and the reverse for minimization. Keep the mechanism estimate, stress minus mechanism and recovery difference (proposal minus baseline in the original recovery units) as secondary outcomes. Report sample standard deviations divided by the square root of 512 on within-label differences. Report wins, losses, exact ties, action changes, and changes with equal utility separately. No pooled effect across domains or significance screening. Use all generated labels, including zeros, and no stopping rule based on outcomes.

For the diagnostic intervention change only the designated factor of the stress model back to its mechanism value. Reuse the same label. Report restoration minus stress in paired gain units. This tests conditional sensitivity at the stressed values of the other factors. A new random path can follow a changed parameter. A null contrast does not establish model equivalence.

## Independent verification

GNN Execute checks the graph, settings, operator and file digests. One reference policy sees only the observation supplied to its competitor. The scorer must agree with a separate implementation to absolute tolerance 1e-9 or relative tolerance 1e-12. Recompute each score contrast before display rounding. For both symmetric beta prior shapes 0.5 and 1, fit the probability of a decisive outcome and the conditional probability of winning. Conditional wins on an all-tie sample are unidentified. Do not infer a change between settings from independent posterior draws.

Compare JAX policy outputs to the observation-matched reference. Check RxInfer paired probabilities against conjugate updates and controlled filters against direct enumeration where an explicit observation model exists. These are computational checks. Each model's assumptions and planned empirical tests appear in the manuscript. Audit failures and changes to the registration must be disclosed. A change in implementation after a draw cannot retroactively change that draw's original commitment.

Decision changes compare the full reference action records, including reported probabilities, before display rounding. This measures changes in the recorded output and can count small numerical changes. It does not imply a different terminal choice. JAX must reproduce discrete choices exactly and continuous outputs within absolute tolerance 1e-10 or relative tolerance 1e-12. Record action identities from the common reference after that check. Score the native outputs independently.
