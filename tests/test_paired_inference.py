"""Compatibility entry point for gnn_research.test_paired_inference."""
from pathlib import Path
import sys

base = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(base / "vendor"), str(base)]
if __name__ == "__main__":
    import runpy
    runpy.run_module("gnn_research.test_paired_inference", run_name="__main__")
else:
    from gnn_research.test_paired_inference import *  # noqa: F403
