"""Local CPU, elapsed time and peak resident memory for the full generative replay."""

import json
import os
import sys
import time
from .runtime import project_root
from .simulation import evaluate


def main():
    import resource
    from scripts import generative

    root = project_root()
    start = time.perf_counter()
    cpu = time.process_time()
    data = evaluate(generative, root)
    elapsed = time.perf_counter() - start
    used = time.process_time() - cpu
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if any(raw != (root / "evidence" / name).read_bytes() for name, raw in data.items()):
        raise ValueError("profile run is inconsistent")
    print(
        json.dumps(
            dict(
                python=sys.version.split()[0],
                wall_s=elapsed,
                cpu_s=used,
                peak_rss_bytes=peak if sys.platform == "darwin" else peak * 1024,
                evidence_bytes=sum(map(len, data.values())),
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
