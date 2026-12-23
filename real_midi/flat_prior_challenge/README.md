# Flat-prior and sub-grid pickup challenge corpus

Enrolls **Schumann, *Ich will meine Seele tauchen*, Op. 48 No. 5** (`Mutopia-2012/02/05-1827`, Public Domain, `2/4`, `\partial 16` pickup, `55 → 48 → 42 → 37` BPM, dwells `[1.0, 1.0]` quarters, exact onset `39.75q = 15264` ticks) alongside the updated 74-entry `mutopia-broad` screening registry (`screening.json`).

Verified by `coupled_midi/flat_prior_source.py` (`linear_bar_checks_with_pickup`: `\partial 16` + 19 checked bars + note-carry proof + `\barNumberCheck #23`). Evaluated natively on both the exact sixteenth-note grid (`steps=4`, 96 ticks/pulse; exact 8-bar alias `9120` vs `15264` ticks) and the sub-grid eighth-note stress (`steps=2`).
