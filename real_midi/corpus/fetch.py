"""Fetch or verify the three pinned Mutopia public-domain MIDI files."""

import argparse
import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path


def verify(data, record):
    """Check the whole-file identity, including the Standard MIDI header."""
    if (
        len(data) != record["bytes"]
        or hashlib.sha256(data).hexdigest() != record["sha256"]
        or not data.startswith(b"MThd")
    ):
        raise ValueError(f"File differs from pinned Mutopia MIDI: {record['file']}")


def sync_file(target, record, check):
    if target.is_file():
        with target.open("rb") as source:
            verify(source.read(record["bytes"] + 1), record)
        print(f"Verified {target}")
        return

    if check:
        raise ValueError(f"Missing pinned MIDI: {target}")

    with urllib.request.urlopen(record["midi_url"], timeout=30) as response:
        data = response.read(record["bytes"] + 1)
    verify(data, record)
    # Commit the downloaded bytes only after validation. Use exclusive
    # creation so concurrent fetches cannot overwrite a local MIDI file.
    with tempfile.NamedTemporaryFile(dir=target.parent) as staging:
        staging.write(data)
        staging.flush()
        try:
            target.hardlink_to(staging.name)
        except FileExistsError:
            with target.open("rb") as source:
                verify(source.read(record["bytes"] + 1), record)
    print(f"Verified {target}")


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=script_dir,
                        help="Corpus file location (default: beside this script)")
    parser.add_argument("--check", action="store_true",
                        help="Check existing inputs without network access")
    args = parser.parse_args()
    try:
        manifest = json.loads((script_dir / "provenance.json").read_text())
        if not args.check:
            args.directory.mkdir(parents=True, exist_ok=True)
        for rec in manifest["works"]:
            sync_file(args.directory / rec["file"], rec, args.check)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
