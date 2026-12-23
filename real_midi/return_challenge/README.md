# Public-domain return-tempo challenge

Three previously unused publisher MIDI excerpts were registered from their
tempo and meter event maps and LilyPond playback directives before native
inference or scoring. Both score rates are expressed as quarter-note BPM.
The ordered sequence comes from the score source without directive timing.

| Work | Original MIDI ticks, exclusive end | Masked targets | Quarter-note BPM | Meter |
| --- | --- | --- | --- | --- |
| *Die Nacht*, D. 983C | 19968–24576 | 22656, 23040 | 34 → 20 → 34 | 6/8 |
| *Jünglingswonne*, D. 983 No. 1 | 13440–18048 | 16128, 16512 | 120 → 40 → 120 | 4/4 |
| *Trost in Thränen*, D. 120 | 6528–11136 | 9216, 9792 | 120 → 80 → 120 | 6/8 |

All files use 384 ticks per quarter. For each excerpt the first registered
mask starts on the first target and ends one eighth-note pulse after the
second. The second mask starts one pulse earlier. The third mask ends one
pulse later. Both target samples are hidden in all nine cases. Two stable
left tempo samples and the first right tempo sample agree, and all three
have the same visible meter. D. 120 keeps its intermediate rate for three
pulses. The other two passages keep it for two.

The [provenance manifest](provenance.json) pins the source MIDI and
LilyPond bytes and links their sibling public-domain engravings. The
[enrollment receipt](enrollment.json) lists the absolute mask pulses
and the source-order evidence. *Die Nacht* and *Jünglingswonne* have
repeated return cues elsewhere in their source. Each excerpt has one
compatible intermediate rate for its observed endpoints.

[Mutopia licensing](https://www.mutopiaproject.org/legal.html) ·
[Die Nacht](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1561) ·
[Jünglingswonne](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1562) ·
[Trost in Thränen](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1578)
