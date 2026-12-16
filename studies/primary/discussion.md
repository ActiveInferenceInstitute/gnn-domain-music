## Cue delay, cue loss and tempo shock in ensemble forecasting

String quartet onset studies motivate models with feedback correction [@wing2014], and delayed coupling provides a way to describe the timing of interpersonal coordination [@demos2019]. Here we ask whether the age of the underlying cue improves forecasts of an externally evolving beat period when reports arrive late, are absent, or straddle a sudden tempo change. The model isolates forecast error before attributing any effect to the musicians' corrections.

A target beat period drifts gradually and may undergo a step change of random sign. Three sources issue noisy period reports per beat, and reports are independently subject to delivery delay and loss. Each report includes its emission beat. Both policies receive it at its delivery beat and use only reports delivered before issuing each forecast. The distinction is whether the elapsed beat count starts at delivery or emission. For delivered period estimates $r_j$, timestamp $s_j$, retention factor $\lambda$, and weight $\eta$ on the preceding forecast, the update is

$$
\widehat P_{t+1}=\frac{\eta\widehat P_t+\sum_{j:d_j\leq t}\lambda^{t-s_j}r_j}{\eta+\sum_{j:d_j\leq t}\lambda^{t-s_j}}.

$$

Delay, loss and shock are crossed within each matched seed. Each cell shares the period drift and report noise realizations, and missing reports contribute no term. The endpoint is absolute error for the next period, with early recovery averaged across six forecast targets starting at the shock or sham beat. The two weights coincide with immediate delivery. We expect the largest emission-aware advantage when delayed pre-shock reports compete with fresher post-shock reports. If loss eliminates fresh reports, the previous forecast may dominate and prolong the error.

Periods are synthetic, the sources share one target pulse, and forecasts never alter note onset. Validation would use the QUARTET performance dataset to estimate report noise and candidate smooth periods from annotated performances [@mtgquartet]. A controlled replay would independently impose auditory cue withholding, delivery delay and instructed accelerations or decelerations. Forecasts would be locked before the next target beat across held-out performances, and onset synchronization would be measured as a separate outcome if human performers acted on the feedback.
