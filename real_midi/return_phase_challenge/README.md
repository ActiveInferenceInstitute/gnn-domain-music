# Fresh phase-control registration

Two publisher MIDI files and their original LilyPond playback sources
were registered before timing inference. These passages start their
tempo excursions on a quarter boundary. D. 751 returns off the
quarter grid. The off-quarter onset correction is evaluated in the
separate D. 777 regression.

| Work | Tempo sequence | Source duration | Source onset phase | MIDI targets |
| --- | --- | --- | --- | --- |
| *Die Liebe hat gelogen*, D. 751 | 40 → 20 → 40 BPM | 0.5 quarter note | 0 | 20352, 20544 |
| *Heidenröslein*, D. 257 | 35 → 69 → 35 BPM | 3 quarter notes | 0 | 8448, 9600 |

The phase is the sum of the publisher voice's explicit spacer durations
before the excursion directive, plus the edition's MIDI preroll, modulo
one quarter note. The cue records identify the exact voice opening,
excursion and preroll source lines. The graph receives no absolute
positions through the phase cue. D. 751 uses three distinct clock masks.
D. 257 repeats one clock mask across the three seeds because the two
left samples and first right sample provide the only compatible clock
brackets for this particular passage.

The [manifest](provenance.json) pins the publisher assets and the
[enrollment receipt](enrollment.json) records the prospective masks.
[Mutopia licensing](https://www.mutopiaproject.org/legal.html) ·
[Die Liebe hat gelogen](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1587) ·
[Heidenröslein](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1555)
