"""Keep the final two blocked LilyPond entries documented as out-of-scope limitations."""

import json
import re
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DIAGNOSTICS = (
    ROOT
    / "continuation"
    / "data"
    / "evidence"
    / "meter-change-proofs"
    / "BLOCKED-ENTRY-DIAGNOSTICS"
)


def relative_links(path: Path) -> list[str]:
    links = re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8"))
    return [
        link.split("#", 1)[0]
        for link in links
        if not link.startswith(("http://", "https://", "mailto:", "#"))
        and not link.startswith("#")
    ]


class ContinuationBlockerTests(unittest.TestCase):
    def test_final_blockers_are_explicit_out_of_scope_limitations(self):
        continuation = (DOCS / "continuation.md").read_text(encoding="utf-8")
        blockers = (DOCS / "continuation-blockers.md").read_text(encoding="utf-8")
        self.assertIn("10/12 screening entries verified, 2/12 blocked", blockers)
        self.assertIn("## Blocker table (final 2/12 screening entries)", blockers)
        self.assertIn("out-of-scope research limitation", blockers)
        self.assertIn("out-of-scope research limitations", continuation)
        for pid, work_id in (("1554", "SchubertF-D965-DerHirtAufDemFelsen"), ("27", "morceau-de-concert")):
            with self.subTest(pid=pid):
                self.assertIn(work_id, blockers)
                self.assertIn(f"| {pid} |", blockers)

    def test_final_blocker_diagnostics_cover_both_entries(self):
        report = json.loads(DIAGNOSTICS.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(report["schema"], "gnn-domain-music/blocked-meter-change-diagnostics-v1")
        self.assertIn("frozen registry", report["policy"])
        entries = {entry["mutopia_pid"]: entry for entry in report["blocked"]}
        d965 = entries["1554"]
        self.assertEqual(d965["work_id"], "SchubertF-D965-DerHirtAufDemFelsen")
        self.assertEqual(len(d965["diagnostic"]["tempo_macro_definitions"]), 9)
        self.assertEqual(len(d965["diagnostic"]["tempo_macro_invocations"]), 13)
        self.assertEqual(len(d965["diagnostic"]["included_files"]), 5)
        self.assertIn("Italian note names", d965["diagnostic"]["include_declaration"])
        op94 = entries["27"]
        self.assertEqual(op94["work_id"], "morceau-de-concert")
        self.assertTrue(op94["diagnostic"]["finding"])
        self.assertTrue(op94["diagnostic"]["section_attempts"])
        markdown = DIAGNOSTICS.with_suffix(".md").read_text(encoding="utf-8")
        for entry in (d965, op94):
            self.assertIn(entry["work_id"], markdown)
            self.assertIn(entry["diagnostic"]["finding"], markdown)

    def test_blocker_documents_link_to_existing_files(self):
        for name in ("continuation.md", "continuation-blockers.md"):
            document = DOCS / name
            links = relative_links(document)
            self.assertTrue(links)
            self.assertIn(
                "../continuation/data/evidence/meter-change-proofs/BLOCKED-ENTRY-DIAGNOSTICS.md",
                links,
            )
            self.assertIn(
                "../continuation/data/evidence/meter-change-proofs/BLOCKED-ENTRY-DIAGNOSTICS.json",
                links,
            )
            for link in links:
                with self.subTest(document=name, link=link):
                    self.assertTrue((document.parent / link).exists(), link)


if __name__ == "__main__":
    unittest.main()
