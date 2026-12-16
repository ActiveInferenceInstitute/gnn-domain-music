import argparse, json
from pathlib import Path
from .experiment import KEYS, run, verify, registration, ancestry, encode


def main():
    p = argparse.ArgumentParser(description="Run a precommitted paired experiment")
    p.add_argument(
        "operation",
        choices=[
            "smoke",
            "plan",
            "generate",
            "verify",
            "jax",
            "ancestry",
            "nativecheck",
        ],
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--key", choices=KEYS)
    g.add_argument("--all", action="store_true")
    args = p.parse_args()
    root = Path.cwd()
    for key in KEYS if args.all else [args.key]:
        if args.operation == "smoke":
            data = run(root, key, smoke=True)
            out = dict(study=data["study"], development=True, shift=data["shift"])
        elif args.operation == "plan":
            out = registration(root, key)
        elif args.operation == "ancestry":
            out = {"labels": len(ancestry(root, key))}
        elif args.operation == "generate":
            ancestry(root, key)
            target = root / "evidence" / f"public-{key}.json"
            data = encode(run(root, key))
            if target.exists():
                if target.read_bytes() != data:
                    raise ValueError("different ledger already exists")
            else:
                with target.open("xb") as f:
                    f.write(data)
            out = dict(study=key, sha256=__import__("hashlib").sha256(data).hexdigest())
        elif args.operation == "nativecheck":
            from .native import check_stored

            out = check_stored(root, key)
        else:
            out = verify(root, key, "jax" if args.operation == "jax" else "reference")
        print(json.dumps(out, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
