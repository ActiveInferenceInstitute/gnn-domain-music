"""Run shared protocol checks in a subprocess with the integrated Execute import."""

import json, os, subprocess, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PublicRound(unittest.TestCase):
    def run_command(self, *args, ok=True):
        p = subprocess.run(
            args,
            cwd=ROOT,
            text=True,
            capture_output=True,
            env={
                **os.environ,
                "PYTHON": sys.executable,
                "PYTHONPATH": "public_core:vendor:.",
                "PYTHONDONTWRITEBYTECODE": "1",
            },
        )
        self.assertEqual(p.returncode == 0, ok, p.stderr[-550:])
        return p.stdout

    def test_reference(self):
        out = self.run_command(
            sys.executable, "-B", "-m", "unittest", "gnn_round.test_round"
        )
        self.assertEqual(out, "")

    def test_native_records(self):
        out = self.run_command("sh", "run.sh", "round", "nativecheck", "--all")
        self.assertEqual(
            [json.loads(s)["verified"] for s in out.splitlines()], [True, True]
        )

    def test_explicit_sample(self):
        self.run_command("sh", "run.sh", "inference", "primary", ok=False)
        values = [
            json.loads(
                self.run_command("sh", "run.sh", "inference", "primary", "--sample", s)
            )
            for s in ["registered", "historical", "validation"]
        ]
        self.assertEqual(len({r["ledger"] for r in values}), 3)

    def test_intervention(self):
        out = self.run_command("sh", "run.sh", "round", "smoke", "--all")
        self.assertTrue(
            all(json.loads(line)["development"] for line in out.splitlines())
        )

    def test_kernel_bindings(self):
        import hashlib

        for key in ("primary", "second"):
            x = json.loads((ROOT / "evidence" / f"jax-{key}.json").read_bytes())
            self.assertEqual(
                x["kernel"],
                hashlib.sha256(
                    (ROOT / "studies" / key / "jax_policy.py").read_bytes()
                ).hexdigest(),
            )
