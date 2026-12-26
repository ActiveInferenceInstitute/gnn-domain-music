# Blocked LilyPond entries — diagnostic attempt report

- **Registry SHA-256:** `9c8c262f6969f3b4efe7619e8f93d745a3f35dc5025cc20acfbc5f1ee2a518b5`
- **Frozen status:** parent registry 4/12 screening entries verified; 8/12 blocked. **Extension I update (2026-12-23):** tracked Schubert D. 828 (PID 1549) verified with exact publisher-MIDI clock. **Extension II update (2026-12-23):** all four Chopin Op. 25/2 editions (PID 757) verified with a grace-aware MIDI clock model. **Extension III update (2026-12-23):** both Chopin Op. 10/5 editions (PID 926) verified with split meter/tempo witnesses (85 full 2/4 bars =170q; 41/41 publisher MIDI tempo events matched). Combined: **10/12 screening entries verified, 2/12 blocked** (Saint-Saëns Op. 94, Schubert D. 965) plus tracked D. 828 verified; 11 total proofs. Parent and extension I/II/III registries/engines remain unchanged.
- **Policy:** diagnostic prototype only; frozen registry, proof engine (`coupled_midi/meter_change_proofs.py`, `meter_change_source.py`) and source artifacts remain unchanged. No entry was promoted. The two remaining blocked entries are explicit out-of-scope research limitations; see the [blocker table](#blocker-table-final-212-screening-entries) and the [structured diagnostic report](../continuation/data/evidence/meter-change-proofs/BLOCKED-ENTRY-DIAGNOSTICS.md) ([JSON](../continuation/data/evidence/meter-change-proofs/BLOCKED-ENTRY-DIAGNOSTICS.json)).
- **Mutopia source archive SHA-256:** `d31e813d068e71adceb688a8ef12a2b3b19f99decab97c257f51bedbe62d3533`

## Blocker table (final 2/12 screening entries)

Both remaining entries are explicitly marked as **out-of-scope research limitations** for the frozen continuation proof checker: resolving them requires registering evaluators the frozen engine intentionally does not implement. No proof is claimed and no entry is promoted.

| Entry | PID | Exact unsupported metric/tempo construct | Status | Diagnostic |
| --- | ---: | --- | --- | --- |
| Schubert D. 965 (`SchubertF-D965-DerHirtAufDemFelsen`) | 1554 | Six-file bundle (main + 5 included staff files; 3729 lines) with unresolved `\include` evaluation, Italian note names, 5 custom Scheme music-functions, 9 tempo macros invoked 13 times in the clarinet staff only, and cross-staff meter changes 3/4 → 2/1 at ~654.25q → 2/4 at ~662.25q. | Out-of-scope research limitation; `still_unsupported_no_registered_proof` | [entry diagnostic](#schubertf-d965-derhirtaufdemfelsen-pid-1554), [MD](../continuation/data/evidence/meter-change-proofs/BLOCKED-ENTRY-DIAGNOSTICS.md), [JSON](../continuation/data/evidence/meter-change-proofs/BLOCKED-ENTRY-DIAGNOSTICS.json) |
| Saint-Saëns Op. 94 (`morceau-de-concert`) | 27 | Concatenated `\themeAndVarations`/`\adagio`/`\finale` multi-voice score whose section order differs from definition order, with nested simultaneous voices; `\repeat unfold 2 \relative c { ... }` fails because the repeat expander expects an immediate brace; the publisher MIDI tempo map does not encode the source's marked 100 → 60 → 140 BPM timeline at every change. | Out-of-scope research limitation; `still_unsupported_no_registered_proof` | [entry diagnostic](#morceau-de-concert-pid-27), [MD](../continuation/data/evidence/meter-change-proofs/BLOCKED-ENTRY-DIAGNOSTICS.md), [JSON](../continuation/data/evidence/meter-change-proofs/BLOCKED-ENTRY-DIAGNOSTICS.json) |

## SchubertF-D965-DerHirtAufDemFelsen (PID 1554)

- Structured diagnostic: [BLOCKED-ENTRY-DIAGNOSTICS.md](../continuation/data/evidence/meter-change-proofs/BLOCKED-ENTRY-DIAGNOSTICS.md), [BLOCKED-ENTRY-DIAGNOSTICS.json](../continuation/data/evidence/meter-change-proofs/BLOCKED-ENTRY-DIAGNOSTICS.json).

- Source: `ftp/SchubertF/D965/SchubertF-D965-DerHirtAufDemFelsen/SchubertF-D965-DerHirtAufDemFelsen-lys/SchubertF-D965-DerHirtAufDemFelsen.ly` (371 lines, 14109 bytes, sha256 `698a115461fa3752…`)
- Registered blocker: Multi-section Schubert D. 965 with nine tempo macros and 3/4->2/1->2/4 meter changes across a dense song voice; macro-invocation timeline not yet registered.
- Publisher MIDI: 5 tracks, 14 merged tempo events; track ends (q): [922.375, 923.25, 903.25, 923.25, 923.25]
- Active `\tempo` directives in source: 9

**Finding:** Source is a six-file bundle (main + 5 included staff files; 3729 total lines) using Italian note names, 5 Scheme music-functions in the main file, and tempo macro calls in the clarinet staff only (13 calls at registered lines). The publisher MIDI control track records 14 tempo events (default 60 BPM at 0 plus 13 macro-driven changes) and meter changes 3/4 -> 2/1 at ~654.25q -> 2/4 at ~662.25q. The current generic tokenizer does not resolve include files, Italian note names, custom music-functions, or cross-staff meter segments, so no registered proof exists.

## morceau-de-concert (PID 27)

- Structured diagnostic: [BLOCKED-ENTRY-DIAGNOSTICS.md](../continuation/data/evidence/meter-change-proofs/BLOCKED-ENTRY-DIAGNOSTICS.md), [BLOCKED-ENTRY-DIAGNOSTICS.json](../continuation/data/evidence/meter-change-proofs/BLOCKED-ENTRY-DIAGNOSTICS.json).
- Source: `ftp/Saint-SaensC/O94/morceau-de-concert/morceau-de-concert.ly` (318 lines, 8068 bytes, sha256 `e3585003b05cffb6…`)
- Registered blocker: Concatenated \themeAndVarations/\adagio/\finale multi-voice score with section ordering differing from definition order and nested simultaneous voices; section-level proof not yet registered.
- Publisher MIDI: 10 tracks, 5 merged tempo events; track ends (q): [0.0, 0.0, 486.0, 509.0, 526.0, 600.0]
- Active `\tempo` directives in source: 3

**Finding:** The score orders themeAndVarations -> adagio -> finale while definitions are adagio -> themeAndVarations -> finale; finale fails at '\repeat unfold 2 \relative c { ... }' because the generic repeat expander expects an immediate brace. The publisher MIDI has 10 tracks with default 60 BPM set_tempo events duplicated across tracks 1-8; track 9 sets 100 BPM and 60 BPM at tick 0 (60 wins), repeats 60 BPM at tick 156666 (407.984375q), and 140 BPM at tick 230394 (599.984375q), while time_signature events occur at 407.984375q (4/4) and 535.984375q (2/2). This MIDI tempo map does not encode the source's marked 100 -> 60 -> 140 timeline at every change, so an exact source/publisher-MIDI clock cross-check cannot be registered for this edition.

## a4-PS-chopin-25-02-i (PID 757)

- Source: `ftp/ChopinFF/O25/PS-chopin-25-02/PS-chopin-25-02-lys/a4-PS-chopin-25-02-i.ly` (3206 lines, 71539 bytes, sha256 `daa37c3fd676ff62…`)
- Registered blocker: 16 mid-piece tempo marks in Chopin Op. 25/2 editions with \partial 4 pickup, grace/no-midi substitution blocks and custom scheme macros; edition-specific voice proof not yet registered.
- Publisher MIDI: 3 tracks, 16 merged tempo events; track ends (q): [0.0, 276.994792, 277.0]
- Active `\tempo` directives in source: 16

**Finding:** Current tokenizer fails in rechts at the Scheme boolean '#f' in '#(BogenKurve 5 #f)', which is tokenized as note f without a duration carry. After a diagnostic pre-pass stripping #(...) Scheme expressions and #t/#f, global and pedal (where present; the letter-wfp edition has no pedal macro) both measure 277 quarters (matching the 277-quarter MIDI track), but rechts=261.5, links=276.333333, keile=281 remain non-exact; each edition also carries an active '\tempo 2=50' inside an annotated no-midi substitution block, 14 mid-piece tempo ramp marks, \partial 4, grace/substitution blocks, German note names and custom macros. Edition-specific linear proofs are still required.

## a4-chopin-25-02-wfp (PID 757)

- Source: `ftp/ChopinFF/O25/PS-chopin-25-02/PS-chopin-25-02-lys/a4-chopin-25-02-wfp.ly` (1311 lines, 57600 bytes, sha256 `106f971674a40ad9…`)
- Registered blocker: 16 mid-piece tempo marks in Chopin Op. 25/2 editions with \partial 4 pickup and custom scheme macros; edition-specific voice proof not yet registered.
- Publisher MIDI: 3 tracks, 16 merged tempo events; track ends (q): [0.0, 276.994792, 277.0]
- Active `\tempo` directives in source: 16

**Finding:** Current tokenizer fails in rechts at the Scheme boolean '#f' in '#(BogenKurve 5 #f)', which is tokenized as note f without a duration carry. After a diagnostic pre-pass stripping #(...) Scheme expressions and #t/#f, global and pedal (where present; the letter-wfp edition has no pedal macro) both measure 277 quarters (matching the 277-quarter MIDI track), but rechts=261.5, links=276.333333, keile=281 remain non-exact; each edition also carries an active '\tempo 2=50' inside an annotated no-midi substitution block, 14 mid-piece tempo ramp marks, \partial 4, grace/substitution blocks, German note names and custom macros. Edition-specific linear proofs are still required.

## letter-PS-chopin-25-02-i (PID 757)

- Source: `ftp/ChopinFF/O25/PS-chopin-25-02/PS-chopin-25-02-lys/letter-PS-chopin-25-02-i.ly` (3201 lines, 71384 bytes, sha256 `fd56bb4710e6c8dc…`)
- Registered blocker: 16 mid-piece tempo marks in Chopin Op. 25/2 editions with \partial 4 pickup, grace/no-midi substitution blocks and custom scheme macros; edition-specific voice proof not yet registered.
- Publisher MIDI: 3 tracks, 16 merged tempo events; track ends (q): [0.0, 276.994792, 277.0]
- Active `\tempo` directives in source: 16

**Finding:** Current tokenizer fails in rechts at the Scheme boolean '#f' in '#(BogenKurve 5 #f)', which is tokenized as note f without a duration carry. After a diagnostic pre-pass stripping #(...) Scheme expressions and #t/#f, global and pedal (where present; the letter-wfp edition has no pedal macro) both measure 277 quarters (matching the 277-quarter MIDI track), but rechts=261.5, links=276.333333, keile=281 remain non-exact; each edition also carries an active '\tempo 2=50' inside an annotated no-midi substitution block, 14 mid-piece tempo ramp marks, \partial 4, grace/substitution blocks, German note names and custom macros. Edition-specific linear proofs are still required.

## letter-chopin-25-02-wfp (PID 757)

- Source: `ftp/ChopinFF/O25/PS-chopin-25-02/PS-chopin-25-02-lys/letter-chopin-25-02-wfp.ly` (1177 lines, 52247 bytes, sha256 `33ac64aa410870bb…`)
- Registered blocker: 16 mid-piece tempo marks in Chopin Op. 25/2 editions with \partial 4 pickup and custom scheme macros; edition-specific voice proof not yet registered.
- Publisher MIDI: 3 tracks, 16 merged tempo events; track ends (q): [0.0, 276.994792, 277.0]
- Active `\tempo` directives in source: 16

**Finding:** Current tokenizer fails in rechts at the Scheme boolean '#f' in '#(BogenKurve 5 #f)', which is tokenized as note f without a duration carry. After a diagnostic pre-pass stripping #(...) Scheme expressions and #t/#f, global and pedal (where present; the letter-wfp edition has no pedal macro) both measure 277 quarters (matching the 277-quarter MIDI track), but rechts=261.5, links=276.333333, keile=281 remain non-exact; each edition also carries an active '\tempo 2=50' inside an annotated no-midi substitution block, 14 mid-piece tempo ramp marks, \partial 4, grace/substitution blocks, German note names and custom macros. Edition-specific linear proofs are still required.

## chp-10-05-a4 (PID 926)

- Source: `ftp/ChopinFF/O10/chp-10-05/chp-10-05-lys/chp-10-05-a4.ly` (4011 lines, 98734 bytes, sha256 `854bd327c53fce5c…`)
- Registered blocker: 40 tempo directives interleaved with literal spacers in dense multi-voice Chopin Op. 10/5 source with edition macros; no linear single-voice proof registered yet.
- Publisher MIDI: 3 tracks, 41 merged tempo events; track ends (q): [133.0625, 170.0, 170.0]
- Active `\tempo` directives in source: 40

**Finding:** All 40 non-initial publisher MIDI tempo events (115 down to 84 BPM in two ramps plus 40/80/60/90/100/109/116 BPM around bars 64-66) match the isolated MIDIdynamik spacer clock positions and rates exactly; initial 116 BPM comes from the MIDI block tempoWholesPerMinute = 116 4. However the isolated dynamics voice sums to 2631/16 quarter notes versus 170 quarters declared by global s2*85 (85 bars of 2/4), the note-voice definitions measure 167.5 and 176 quarters while the combined MIDI voices are one-line macro references, and the source uses German note names (deutsch.ly), custom Scheme dynamics, and layout macros. A complete bar-checked linear note-voice clock proof is therefore still not registered; the existing blocker is narrowed to full-voice clock reconciliation.

## chp-10-05-let (PID 926)

- Source: `ftp/ChopinFF/O10/chp-10-05/chp-10-05-lys/chp-10-05-let.ly` (4011 lines, 98865 bytes, sha256 `7327005ee90677d0…`)
- Registered blocker: 40 tempo directives interleaved with literal spacers in dense multi-voice Chopin Op. 10/5 source (letter edition); no linear single-voice proof registered yet.
- Publisher MIDI: 3 tracks, 41 merged tempo events; track ends (q): [133.0625, 170.0, 170.0]
- Active `\tempo` directives in source: 40

**Finding:** All 40 non-initial publisher MIDI tempo events (115 down to 84 BPM in two ramps plus 40/80/60/90/100/109/116 BPM around bars 64-66) match the isolated MIDIdynamik spacer clock positions and rates exactly; initial 116 BPM comes from the MIDI block tempoWholesPerMinute = 116 4. However the isolated dynamics voice sums to 2631/16 quarter notes versus 170 quarters declared by global s2*85 (85 bars of 2/4), the note-voice definitions measure 167.5 and 176 quarters while the combined MIDI voices are one-line macro references, and the source uses German note names (deutsch.ly), custom Scheme dynamics, and layout macros. A complete bar-checked linear note-voice clock proof is therefore still not registered; the existing blocker is narrowed to full-voice clock reconciliation.

## Additional tracked: schubert-d828 (PID 1549)

- Source: `ftp/SchubertF/D828/SchubertF-D828_DieJungeNonne/SchubertF-D828_DieJungeNonne.ly` (885 lines, sha256 `ca507bc64f9dae8a…`)
- Registered blocker: 12/8 with 110+ \repeat tremolo blocks, partial 2. pickup, macro tempo definitions and 558-quarter middle dwell; tremolo unfolding proof not registered.
- **Finding:** Single 885-line file uses Italian note names, 12/8 meter, 165 literal \repeat tremolo blocks (not unfolded by the current tokenizer), two tempo macros (TEMPOBASE 4=120 line 76, TEMPOFIN 4=90 line 77; calls at 695 and 780), and a \partial 2. silence pickup in SILENCE (line 865). Voice measurements disagree (chant 425.5q, pianoHaut 112q, pianoBas 515q, dynMidiPiano 564q), so no proof is promoted; the existing blocker stands with the tremolo count corrected to 165.


## Proof extension I update (2026-12-23)

- **Additive layer:** `coupled_midi/meter_change_extension.py` + `coupled_midi/meter_change_source_ext.py`; registry `real_midi/meter_change_proofs_extension/registry-extension.json`; protocol `coupled_midi/meter-change-extension-protocol.json`. Parent registry/proof engine/source measurer remain unchanged.
- **Promoted tracked entry:** `schubert-d828` (PID 1549) — verified `12/8`, 94 full body bars (564q) plus 3q `\partial 2.` silent pickup; four body voices each 564q; 165 `\repeat tremolo 6` blocks unfolded; `TEMPOBASE` at 3q=120 BPM and `TEMPOFIN` at 561q=90 BPM after default 60 BPM at 0q; total 567q. Publisher MIDI tempo changes `(0q,60.0)`, `(3q,120.0)`, `(561q,90.0001)` match with max quarter error 0.0 and max BPM error 0.0001.
- **Remaining blocked screening entries:** 8/12 unchanged. Chopin Op. 25/2 (×4) narrowed: all voices exact 277q, but source-modeled `2=10` at `806/3` q versus MIDI `268.578125` q (delta `-0.088542q`, coincident with a MIDI note onset) exceeds the 0.06q tolerance. Chopin Op. 10/5 (×2), Saint-Saëns Op. 94 and Schubert D. 965 remain documented as before.

## Proof extension II update (2026-12-23)

- **Additive layer:** `coupled_midi/meter_change_extension2.py`, `meter_change_extension2_benchmark.py`, `test_meter_change_extension2.py`, protocol `meter-change-extension-ii-protocol.json`; registry `real_midi/meter_change_proofs_extension_ii/registry-extension-ii.json`. Parent registry, extension I registry and engines remain unchanged.
- **Promoted screening entries:** all four Chopin Op. 25/2 editions (`a4-PS-chopin-25-02-i`, `a4-chopin-25-02-wfp`, `letter-PS-chopin-25-02-i`, `letter-chopin-25-02-wfp`) — each 277 quarters (1q pickup + 69 full 2/2 bars), all linear voices 277q, 16/16 publisher-MIDI tempo events matched, max quarter error 0.005208, max BPM error 0.0006.
- **Grace-attached 2=10 event:** `tempo 2=10` immediately precedes `grace es` inside the single 2/3 tuplet block; LilyPond MIDI grace length = 1/4 of actual duration; actual grace = 1/3q; MIDI length = 1/12q; performed position `806/3 - 1/12 = 3223/12q = 268.583333q`, within 0.005208q of publisher MIDI `268.578125q`.
- **Remaining blocked screening entries:** 4/12 — Chopin Op. 10/5 ×2 (PID 926), Saint-Saëns Op. 94 (PID 27), Schubert D. 965 (PID 1554). No other screening entry was promoted.

## Proof extension III update (2026-12-23)

- **Additive layer:** `coupled_midi/meter_change_extension3.py`, `meter_change_extension3_benchmark.py`, `test_meter_change_extension3.py`, protocol `meter-change-extension-iii-protocol.json`; registry `real_midi/meter_change_proofs_extension_iii/registry-extension-iii.json`.
- **Promoted screening entries:** both Chopin Op. 10/5 editions (`chp-10-05-a4`, `chp-10-05-let`, PID 926). Score/bar witnesses: global `s2*85` = 170q (85 full 2/4 bars), combined note/MIDI voices each 170q. Tempo witness: `MIDIdynamik` 40 directives + initial 116 BPM match all 41 publisher MIDI events (max quarter error 0.0, max BPM error 0.0002).
- **Remaining blocked screening entries:** 2/12 — Saint-Saëns Op. 94 (PID 27) and Schubert D. 965 (PID 1554).

## Deferred protocol-pinned source fixes (2026-12-24)

The following semantic corrections were identified during review but are withheld from this revision. Each changes a source or test file whose bytes are currently pinned by existing frozen protocols in `coupled_midi/` and repeated in `continuation/data/evidence/`. Editing those bytes requires a new dated protocol and regeneration of the dependent evidence; the existing registrations and evidence are preserved unchanged here, and no new hashes are claimed.

- **LilyPond simultaneous branch duration:** `coupled_midi/meter_change_source.py` and `coupled_midi/meter_change_source_ext.py` advance a `<< ... >>` simultaneous expression by `branches[0]`, while LilyPond advances it by the longest branch; `coupled_midi/test_meter_change_extension.py` asserts the first-branch value. Blocked by the long-dwell and meter-change-extension I/II/III protocol pins until a new protocol and proof/evidence regeneration are registered.
- **Eight-bar application flag:** `coupled_midi/conditioned_dwell.py` sets `eight_bar_applied` by comparing selected support with the pre-four-bar bracket candidates, so it can report applied eight-bar filtering when eight-bar support is redundant. Blocked by the conditioned-dwell protocol pin and continuation evidence until re-registration.
- **Rebuilt meter-truth normalization:** `coupled_midi/flat_prior_benchmark.py` writes rebuilt meter truth as lists while `real_midi.engine.meter_packet` compares against tuples, leaving visible-meter evidence unseen for rebuilt cases. Blocked by the flat-prior protocol pin and continuation evidence until re-registration.
