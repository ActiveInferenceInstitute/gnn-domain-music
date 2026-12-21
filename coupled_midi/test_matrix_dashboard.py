"""Check dashboard matrices, score alignment, and offline data encoding."""

import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from coupled_midi.matrix_dashboard import PAGE, TAKES, write_dashboard


def entry():
    return {
        "title": "<script>Test & score",
        "attribution": "Author",
        "source_url": "https://example.test/edition",
        "summary": "Synthetic test only",
        "variants": {
            key: {"audio": f"score excerpt/{key}.mp3", "midi": f"score excerpt/{key}.mid",
                  "pulse_seconds": [0, 0.5 + i / 10, 1.25 + i / 10]}
            for i, key in enumerate(TAKES) if key not in ("recovery", "anchor", "plateau", "return", "timing", "phase", "bar", "cycle", "four_bar", "eight_bar", "sixteen_bar", "contextual", "soft_eight_bar", "uncertain_dwell", "flat_eight_bar", "flat_contextual", "flat_soft_eight_bar", "calibrated_dwell")
        },
        "matrix_trace": {
            "ticks": [0, 480, 960],
            "state_labels": ["60 steady", "90 steady", "60 changing", "90 changing"],
            "rate_labels": ["60 BPM", "90 BPM"],
            "regimes": ["Steady", "Changing"],
            "transition": [[0.1, 0.2, 0.3, 0.4]] * 4,
            "emission": [[[0.8, 0.3, 0.4, 0.9], [0.2, 0.7, 0.6, 0.1]]] * 3,
            "posterior": [[[0.2, 0.3], [0.4, 0.1]]] * 3,
            "gate": [False, True, False],
            "reentry": [False, True, True],
            "reentry_applied": [False, False, True],
            "change_probability": [0.2, 0.6, 0.3],
            "observed_row": [0, 0, 1],
        },
    }


def payload(html):
    content = re.search(r'id="matrix-data" type="application/json">(.*?)</script>', html).group(1)
    return json.loads(content)


class MatrixDashboardTests(unittest.TestCase):
    def test_inlines_exact_trace_and_escaped_local_media(self):
        sample = entry()
        with TemporaryDirectory() as temp:
            path = Path(temp) / "dashboard.html"
            write_dashboard(path, [sample])
            html = path.read_text()
        output = payload(html)["works"][0]
        self.assertEqual(output["title"], sample["title"])
        self.assertNotIn("<script>Test", html)
        self.assertEqual(output["trace"], sample["matrix_trace"])
        self.assertEqual(output["variants"]["gate"]["audio"], "score%20excerpt/gate.mp3")
        self.assertEqual(output["variants"]["gate"]["midi"], "score%20excerpt/gate.mid")
        self.assertEqual(output["variants"]["gate"]["pulse_seconds"], [0, 0.9, 1.65])
        self.assertEqual(html.count('role="tab" type="button"'), 4)

    def test_external_trace_is_inlined(self):
        with TemporaryDirectory() as temp:
            sample = entry()
            folder = Path(temp)
            trace = sample["matrix_trace"]
            (folder / "trace.json").write_text(json.dumps(trace))
            sample["matrix_trace"] = "trace.json"
            path = folder / "dashboard.html"
            write_dashboard(path, [sample])
            self.assertEqual(payload(path.read_text())["works"][0]["trace"], trace)

    def test_rejects_bad_synchronization_and_remote_assets(self):
        cases = [
            ("pulse_seconds", [0, 0.5, 0.5]),
            ("pulse_seconds", [0, 0.5]),
            ("midi", "../hidden.mid"),
            ("audio", "https://example.test/remote.mp3"),
        ]
        for key, value in cases:
            with self.subTest(key=key, value=value), TemporaryDirectory() as temp:
                sample = entry()
                sample["variants"]["observed"][key] = value
                with self.assertRaises(ValueError):
                    write_dashboard(Path(temp) / "dashboard.html", [sample])

    def test_keeps_legacy_five_take_input_and_labels(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "dashboard.html"
            write_dashboard(path, [entry()])
            output = payload(path.read_text())
        self.assertEqual(list(output["takes"]), ["original", "observed", "coupled", "capped", "gate"])
        self.assertNotIn("matrix_variants", output["works"][0])

    def test_inlines_both_model_traces_and_accepts_distinct_axes(self):
        with TemporaryDirectory() as temp:
            sample = entry()
            folder = Path(temp)
            gate = sample.pop("matrix_trace")
            recovery = gate | {
                "state_labels": ["60 steady", "60 changing"],
                "rate_labels": ["60 BPM"],
                "transition": [[0.8, 0.2], [0.2, 0.8]],
                "emission": [[[0.2, 0.7], [0.8, 0.3]]] * 3,
                "posterior": [[[0.8], [0.2]]] * 3,
                "summary": "Native recovery",
            }
            (folder / "recovery.json").write_text(json.dumps(recovery))
            sample["matrix_variants"] = {"gate": gate, "recovery": "recovery.json"}
            sample["variants"]["recovery"] = {
                "midi": "recovery.mid", "audio": "recovery.mp3", "pulse_seconds": [0, 1.2, 2.4],
            }
            path = folder / "dashboard.html"
            write_dashboard(path, [sample, entry()])
            output = payload(path.read_text())
            self.assertEqual(output["takes"]["recovery"], "Tempo recovery")
            self.assertEqual(output["works"][0]["trace"], gate)
            self.assertEqual(output["works"][0]["matrix_variants"]["recovery"], recovery)
            self.assertEqual(output["works"][0]["variants"]["recovery"]["pulse_seconds"], [0, 1.2, 2.4])
            self.assertNotIn("recovery", output["works"][1]["variants"])

    def test_return_take_keeps_repeated_rates_and_distinct_ordered_stages(self):
        with TemporaryDirectory() as temp:
            sample = entry()
            gate = sample["matrix_trace"]
            labels = ["Initial 60 BPM", "36 BPM", "Returned 60 BPM"]
            returned = gate | {
                "rate_labels": labels,
                "state_labels": [f"{label} · {regime}" for label in labels for regime in gate["regimes"]],
                "transition": [[float(row == column) for column in range(6)] for row in range(6)],
                "emission": [[[0.6] * 6, [0.4] * 6]] * 3,
                "posterior": [[[0.2, 0.4, 0.3], [0.01, 0.04, 0.05]]] * 3,
                "score_rate_order": [60, 36, 60],
                "score_rate_gap": [480, 1440],
            }
            sample["matrix_variants"] = {"gate": gate, "return": returned}
            sample["variants"]["return"] = {
                "midi": "return.mid", "audio": "return.mp3", "pulse_seconds": [0, 1.0, 2.7],
            }
            path = Path(temp) / "dashboard.html"
            write_dashboard(path, [sample, entry()])
            output = payload(path.read_text())
        first, second = output["works"]
        self.assertEqual(output["takes"]["return"], "Return-tempo recovery")
        self.assertEqual(output["models"]["return"], "Return-tempo recovery")
        self.assertEqual(first["matrix_variants"]["return"], returned)
        self.assertEqual(first["variants"]["return"]["midi"], "return.mid")
        self.assertNotIn("return", second["variants"])
        self.assertNotIn("matrix_variants", second)

    def test_timing_take_inlines_excursion_duration_and_expanded_axes(self):
        with TemporaryDirectory() as temp:
            sample = entry()
            gate = sample["matrix_trace"]
            labels = ["Initial 60 BPM", "36 BPM · first pulse", "36 BPM · second pulse", "Returned 60 BPM"]
            timing = gate | {
                "rate_labels": labels,
                "state_labels": [f"{label} · {regime}" for label in labels for regime in gate["regimes"]],
                "transition": [[float(row == column) for column in range(8)] for row in range(8)],
                "emission": [[[0.6] * 8, [0.4] * 8]] * 3,
                "posterior": [[[0.2, 0.4, 0.3, 0.04], [0.01, 0.01, 0.01, 0.03]]] * 3,
                "score_rate_order": [60, 36, 60],
                "score_excursion_quarters": 1,
            }
            sample["matrix_variants"] = {"gate": gate, "timing": timing}
            sample["variants"]["timing"] = {
                "midi": "timing.mid", "audio": "timing.mp3", "pulse_seconds": [0, 1.0, 2.7],
            }
            path = Path(temp) / "dashboard.html"
            write_dashboard(path, [sample, entry()])
            output = payload(path.read_text())
        first, second = output["works"]
        self.assertEqual(output["takes"]["timing"], "Return timing")
        self.assertEqual(output["models"]["timing"], "Return timing")
        self.assertEqual(first["matrix_variants"]["timing"], timing)
        self.assertEqual(first["variants"]["timing"]["midi"], "timing.mid")
        self.assertNotIn("timing", second["variants"])
        self.assertNotIn("matrix_variants", second)

    def test_phase_take_retains_cue_only_on_its_matrix(self):
        for phase in (0, 0.5):
            with self.subTest(phase=phase), TemporaryDirectory() as temp:
                sample = entry()
                gate = sample["matrix_trace"]
                timing = gate | {"score_rate_order": [60, 36, 60], "score_excursion_quarters": 1}
                phased = timing | {"score_excursion_phase": phase}
                sample["matrix_variants"] = {"gate": gate, "timing": timing, "phase": phased}
                for take in ("timing", "phase"):
                    sample["variants"][take] = {
                        "midi": f"{take}.mid", "audio": f"{take}.mp3", "pulse_seconds": [0, 1.0, 2.7],
                    }
                path = Path(temp) / "dashboard.html"
                write_dashboard(path, [sample, entry()])
                output = payload(path.read_text())
                first, second = output["works"]
                self.assertEqual(output["takes"]["phase"], "Score-phase timing")
                self.assertEqual(output["models"]["phase"], "Score-phase timing")
                self.assertEqual(first["matrix_variants"]["phase"], phased)
                self.assertEqual(first["matrix_variants"]["timing"], timing)
                self.assertEqual(first["variants"]["phase"]["midi"], "phase.mid")
                self.assertNotIn("phase", second["variants"])

    def test_bar_take_retains_cue_only_on_its_matrix(self):
        sample = entry()
        trace = sample["matrix_trace"] | {"score_rate_order": [60, 36, 60], "score_excursion_phase": .5}
        bar = trace | {"score_bar_phase_quarters": 2.5, "score_bar_cycle_quarters": 4}
        sample["matrix_variants"] = {"phase": trace, "bar": bar}
        for role in ("phase", "bar"):
            sample["variants"][role] = {"audio": role + ".mp3", "midi": role + ".mid",
                                        "pulse_seconds": [0, .5, 1]}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "dashboard.html"
            write_dashboard(path, [sample, entry()])
            result = payload(path.read_text())
            self.assertEqual(result["takes"]["bar"], "Bar-phase timing")
            self.assertEqual(result["models"]["bar"], "Bar-phase timing")
            self.assertEqual(result["works"][0]["matrix_variants"]["phase"], trace)
            self.assertEqual(result["works"][0]["matrix_variants"]["bar"], bar)
            self.assertNotIn("bar", result["works"][1]["variants"])
            for phase, cycle in [(-.5, 3), (3, 3), (.5, 0), (.5, None), (.5, float("inf"))]:
                with self.subTest(phase=phase, cycle=cycle), self.assertRaisesRegex(ValueError, "bar phase"):
                    sample["matrix_variants"]["bar"] |= {"score_bar_phase_quarters": phase,
                                                         "score_bar_cycle_quarters": cycle}
                    write_dashboard(path, [sample])

    def test_cycle_take_retains_cue_only_on_its_matrix(self):
        sample = entry()
        trace = sample["matrix_trace"] | {"score_rate_order": [60, 36, 60], "score_excursion_phase": .5}
        cycle_trace = trace | {"score_cycle_phase_quarters": 2.5, "score_cycle_length_quarters": 4}
        sample["matrix_variants"] = {"bar": trace, "cycle": cycle_trace}
        for role in ("bar", "cycle"):
            sample["variants"][role] = {"audio": role + ".mp3", "midi": role + ".mid",
                                        "pulse_seconds": [0, .5, 1]}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "dashboard.html"
            write_dashboard(path, [sample, entry()])
            result = payload(path.read_text())
            self.assertEqual(result["takes"]["cycle"], "Two-bar timing")
            self.assertEqual(result["models"]["cycle"], "Two-bar timing")
            self.assertEqual(result["works"][0]["matrix_variants"]["bar"], trace)
            self.assertEqual(result["works"][0]["matrix_variants"]["cycle"], cycle_trace)
            self.assertNotIn("cycle", result["works"][1]["variants"])
            for phase, cycle in [(-.5, 3), (3, 3), (.5, 0), (.5, None), (.5, float("inf"))]:
                with self.subTest(phase=phase, cycle=cycle), self.assertRaisesRegex(ValueError, "two-bar phase"):
                    sample["matrix_variants"]["cycle"] |= {"score_cycle_phase_quarters": phase,
                                                         "score_cycle_length_quarters": cycle}
                    write_dashboard(path, [sample])

    def test_four_bar_take_retains_cue_only_on_its_matrix(self):
        sample = entry()
        trace = sample["matrix_trace"] | {"score_rate_order": [60, 36, 60], "score_excursion_phase": .5}
        four_bar_trace = trace | {"score_four_bar_phase_quarters": 2.5, "score_four_bar_length_quarters": 4}
        sample["matrix_variants"] = {"cycle": trace, "four_bar": four_bar_trace}
        for role in ("cycle", "four_bar"):
            sample["variants"][role] = {"audio": role + ".mp3", "midi": role + ".mid",
                                        "pulse_seconds": [0, .5, 1]}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "dashboard.html"
            write_dashboard(path, [sample, entry()])
            result = payload(path.read_text())
            self.assertEqual(result["takes"]["four_bar"], "Four-bar timing")
            self.assertEqual(result["models"]["four_bar"], "Four-bar timing")
            self.assertEqual(result["works"][0]["matrix_variants"]["cycle"], trace)
            self.assertEqual(result["works"][0]["matrix_variants"]["four_bar"], four_bar_trace)
            self.assertNotIn("four_bar", result["works"][1]["variants"])
            for phase, cycle in [(-.5, 3), (3, 3), (.5, 0), (.5, None), (.5, float("inf"))]:
                with self.subTest(phase=phase, cycle=cycle), self.assertRaisesRegex(ValueError, "four-bar phase"):
                    sample["matrix_variants"]["four_bar"] |= {"score_four_bar_phase_quarters": phase,
                                                         "score_four_bar_length_quarters": cycle}
                    write_dashboard(path, [sample])

    def test_eight_bar_take_preserves_the_conditioned_matrix_and_its_audio_mapping(self):
        sample = entry()
        four_bar = sample["matrix_trace"] | {"score_rate_order": [60, 50, 40],
                                             "score_four_bar_phase_quarters": 1,
                                             "score_four_bar_length_quarters": 8}
        eight_bar = four_bar | {"score_eight_bar_phase_quarters": 9,
                               "score_eight_bar_length_quarters": 16}
        sample["matrix_variants"] = {"four_bar": four_bar, "eight_bar": eight_bar}
        for role, seconds in (("four_bar", [0, .5, 1]), ("eight_bar", [0, .6, 1.2])):
            sample["variants"][role] = {"audio": role + ".mp3", "midi": role + ".mid",
                                        "pulse_seconds": seconds}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "dashboard.html"
            write_dashboard(path, [sample, entry()])
            result = payload(path.read_text())
            self.assertEqual(result["takes"]["eight_bar"], "Eight-bar timing")
            self.assertEqual(result["models"]["eight_bar"], "Eight-bar timing")
            self.assertEqual(result["works"][0]["matrix_variants"], sample["matrix_variants"])
            self.assertEqual(result["works"][0]["variants"]["eight_bar"], sample["variants"]["eight_bar"])
            self.assertNotIn("eight_bar", result["works"][1]["variants"])
            eight_bar["score_eight_bar_phase_quarters"] = 16
            with self.assertRaisesRegex(ValueError, "eight-bar phase"):
                write_dashboard(path, [sample])

    def test_rejects_invalid_publisher_excursion_phase(self):
        for phase in (-0.01, 1, "0.5", float("nan"), float("inf"), False):
            with self.subTest(phase=phase), TemporaryDirectory() as temp:
                sample = entry()
                sample["matrix_trace"].update(score_rate_order=[60, 36, 60],
                                              score_excursion_quarters=1, score_excursion_phase=phase)
                with self.assertRaisesRegex(ValueError, "excursion phase"):
                    write_dashboard(Path(temp) / "dashboard.html", [sample])

    def test_rejects_invalid_publisher_excursion_length(self):
        for duration in (0, -1, "1", float("inf"), True):
            with self.subTest(duration=duration), TemporaryDirectory() as temp:
                sample = entry()
                sample["matrix_trace"].update(score_rate_order=[60, 36, 60],
                                              score_excursion_quarters=duration)
                with self.assertRaisesRegex(ValueError, "excursion duration"):
                    write_dashboard(Path(temp) / "dashboard.html", [sample])

    def test_inlines_optional_capped_model_with_its_own_native_trace(self):
        with TemporaryDirectory() as temp:
            sample = entry()
            folder = Path(temp)
            gate = sample["matrix_trace"]
            capped = gate | {
                "posterior": [[[0.05, 0.85], [0.05, 0.05]]] * 3,
                "summary": "Previous capped graph",
            }
            (folder / "capped.json").write_text(json.dumps(capped))
            sample["matrix_variants"] = {"capped": "capped.json", "gate": gate}
            path = folder / "dashboard.html"
            write_dashboard(path, [sample, entry()])
            output = payload(path.read_text())
            self.assertEqual(output["models"]["capped"], "Previous capped model")
            self.assertEqual(output["works"][0]["matrix_variants"]["capped"], capped)
            self.assertNotIn("matrix_variants", output["works"][1])

    def test_refuses_model_comparison_across_different_pulse_ticks(self):
        for model in ("capped", "recovery"):
            with self.subTest(model=model), TemporaryDirectory() as temp:
                sample = entry()
                sample["matrix_variants"] = {model: sample["matrix_trace"] | {"ticks": [0, 500, 960]}}
                with self.assertRaisesRegex(ValueError, "share score pulse ticks"):
                    write_dashboard(Path(temp) / "dashboard.html", [sample])

    @unittest.skipUnless(shutil.which("node"), "Node is required for the transport behavior check")
    def test_browser_seek_rounding_does_not_drop_to_previous_pulse(self):
        script = re.search(r"^function periodAt\(seconds, time\) \{.*?^\}", PAGE, re.M | re.S).group()
        output = subprocess.check_output(["node", "-e", script + """
          const pulses = [0, 0.3571425, 0.714285, 1.0714275, 1.42857];
          console.log(JSON.stringify([periodAt(pulses, 1.071427), periodAt(pulses, 1.071),
            periodAt([0, 0.000004], 0.000002)]));
        """], text=True)
        self.assertEqual(json.loads(output), [3, 2, 0])

    def test_reentry_admission_validates_witnesses_and_length(self):
        for bad in ([True, True, True], [False, False], [False, False, 1]):
            with self.subTest(bad=bad), TemporaryDirectory() as temp:
                sample = entry()
                sample["matrix_trace"]["reentry_applied"] = bad
                with self.assertRaisesRegex(ValueError, "re-entry|reentry"):
                    write_dashboard(Path(temp) / "dashboard.html", [sample])

    def test_rejects_mismatched_matrix_axes(self):
        with TemporaryDirectory() as temp:
            sample = entry()
            sample["matrix_trace"]["emission"][2] = [[0.5], [0.5]]
            with self.assertRaisesRegex(ValueError, "emission"):
                write_dashboard(Path(temp) / "dashboard.html", [sample])


if __name__ == "__main__":
    unittest.main()
