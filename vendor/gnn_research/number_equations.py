"""Maintain stable cross-reference IDs. The typesetters assign numbers in reading order."""
import argparse
import hashlib
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[2] / "docs/manuscript"
DISPLAY = re.compile(
    r"^\$\$[ \t]*\n(?P<body>.+?)\n\$\$(?:[ \t]*\{#eq:(?P<key>[\w-]+)\})?[ \t]*$",
    re.M | re.S,
)


def label(text, known):
    def tagged(match):
        body = match["body"].strip()
        if "$$" in body or re.search(r"\\(?:tag|label|nonumber|notag)\b", body):
            raise ValueError("Use one automatic number per display, without manual tags")
        key = match["key"] or "m" + hashlib.sha256(body.encode()).hexdigest()[:12]
        if key in known:
            raise ValueError("Duplicate equation ID. Give repeated equations distinct keys.")
        known.append(key)
        return "$$\n" + body + "\n$$ {#eq:" + key + "}"

    result = DISPLAY.sub(tagged, text)
    if text.count("$$") != 2 * len(DISPLAY.findall(text)):
        raise ValueError("Each display must open and close on separate lines")
    return result


def prepare(check=True):
    keys = []
    for path in sorted(PAPER.glob("[0-9][0-9]_*.md")):
        source = path.read_text(encoding="utf-8")
        updated = label(source, keys)
        if source != updated:
            if check:
                raise ValueError(f"Run scripts/number_equations.py to label {path.name}")
            path.write_text(updated, encoding="utf-8")
    return keys


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    print(len(prepare(parser.parse_args().check)), "numbered displays")
