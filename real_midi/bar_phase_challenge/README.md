# Bar-phase challenge registration

Two previously unused public-domain Mutopia editions supply fixed-duration
tempo excursions with several legal starts at the same quarter-note phase.
This registration was made before native inference or inspection of recovery
metrics. The source and MIDI files were fetched from the item-level publisher
links. All target positions in this registration are used for mask construction
and scoring. The model receives source rate order, authored dwell lengths, and
rhythmic remainders rather than reference cut positions.

| Work and publisher item | Meter | Ordered playback rates | Interior dwells | Verified source entrance phase |
| --- | --- | --- | --- | --- |
| Schubert, *Suleika I*, D. 720, [Mutopia 1584](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1584) | 3/4 | 110 → 100 → 70 → 110 BPM | 3 + 3 quarter notes | 0 quarters modulo 3 |
| Schubert, *Der Musensohn*, D. 764, [Mutopia 1558](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1558) | 6/8 | 160 → 120 → 160 BPM | 3 quarter notes | 0 quarters modulo 3 |

For D. 720, the piano playback voice begins at source line 970 and contains the
explicit entrance at line 976. Its nine-quarter skip prefix plus three-quarter
MIDI preroll gives a full-bar phase of zero (12 mod 3). For D. 764 the vocal
playback composition at line 355 concatenates its A, BA, BB and C blocks.
A establishes the incoming base tempo. The first three blocks have authored
lengths 21, 129 and 129 quarters, and the C prefix has 42. The three-quarter
MIDI preroll makes a full-bar phase of zero (324 mod 3). Written tempo directives
document the internal dwells in both cases. The bar cue is a repeated
position in each bar, with a three-quarter cycle in both 3/4 and 6/8.

The earlier-start, later-start and two-sided masks leave respectively two,
two and three quarter-phase-compatible starts in each work. Every mask
retains two stable left tempo pulses and one right tempo pulse in the same
meter. The viewport begins at a deliberately non-measure-aligned original
tick, so the clock origin matters when checking the bar residue. The
enrollment JSON records the feasible starts and bar-compatible subset.

These are six prospective windows nested in two publisher scores by the same
composer. A bar phase can leave several same-bar placements in a longer
window. This cohort tests discrimination between positions within a bar
cycle. The publisher PDF and LilyPond playback voice document complementary
representations of the score.
