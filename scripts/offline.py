"""Create a script-free, portable edition without modifying Template's sealed HTML."""

from __future__ import annotations
import base64
import hashlib
import html
import json
import re
import subprocess
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "output/web"
REPORTS = ROOT / "output/reports"
PAPER = ROOT / "docs/manuscript"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mathml(m: re.Match[str]) -> str:
    kind, contents = m.groups()
    s = html.unescape(contents).strip()
    if (s[:2], s[-2:]) not in {("\\(", "\\)"), ("\\[", "\\]")}:
        raise ValueError(f"Unrecognized math wrapper: {s[:50]}")
    delim = "$$" if kind == "display" else "$"
    item = delim + s[2:-2].strip() + delim
    p = subprocess.run(
        [
            "pandoc",
            "-f",
            "markdown+tex_math_dollars",
            "-t",
            "html5",
            "--mathml",
            "--wrap=none",
        ],
        input=item,
        text=True,
        check=True,
        capture_output=True,
    )
    v = p.stdout.strip().removeprefix("<p>").removesuffix("</p>")
    if "<math" not in v:
        raise ValueError(f"Failed to convert {s} to MathML. {p.stderr[:300]}")
    return v


class Audit(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.figures = 0
        self.labels: set[str] = set()
        self.links: set[str] = set()
        self.maths = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in {"script", "iframe", "link", "object", "embed"}:
            raise ValueError(f"External element {tag}")
        if "src" in a and not a["src"].startswith("data:image/"):
            raise ValueError(f"Unembedded {tag}")
        if tag == "img":
            if not a.get("alt"):
                raise ValueError("Missing illustration description")
            self.figures += 1
        if "id" in a:
            if a["id"] in self.labels:
                raise ValueError(f"Duplicate ID {a['id']}")
            self.labels.add(a["id"])
        if tag == "math":
            self.maths += 1
        if tag == "a" and a.get("href"):
            href = a["href"]
            if href.startswith("#"):
                self.links.add(href[1:])
            elif not href.startswith(("https://", "http://", "mailto:", "doi:")):
                raise ValueError(f"Nonportable link {href}")


def create() -> None:
    source = WEB / "index.html"
    body = source.read_text()
    body = re.sub(r"<script\b.*?</script>|<link\b[^>]*>", "", body, flags=re.S | re.I)
    body = re.sub(
        r'<a class="figure-full-size-link"[^>]*>(<img\b.*?/>)<span[^>]*>.*?</span></a>',
        r"\1",
        body,
        flags=re.S,
    )

    def png(m):
        src = (WEB / html.unescape(m[1])).resolve()
        if not src.is_relative_to(ROOT / "output") or src.suffix != ".png":
            raise ValueError(src.name)
        return (
            'src="data:image/png;base64,'
            + base64.b64encode(src.read_bytes()).decode()
            + '"'
        )

    body = re.sub(r'src="([^"]+)"', png, body)
    body = re.sub(
        r'<span\s+class="math (inline|display)">(.*?)</span>', mathml, body, flags=re.S
    )
    body = body.replace(
        "</head>",
        """<style>
    body {max-width: 54rem; margin:auto; padding:clamp(1rem,4vw,3rem); line-height:1.6}
    .paper-frontmatter-page,figure{break-inside:avoid}
    #paper-frontmatter{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,22rem),1fr));gap:2rem;}
    #paper-frontmatter h1 {font-size:1.12rem; min-height:3em}
    #paper-frontmatter figure {margin:0}
    figcaption {font-size:.94rem;line-height:1.45;margin:.7rem 0}
    math[display=block],pre,table{max-width:100%;overflow:auto}table{display:block}
    .paper-cover img{width:100%} img {height:auto}
    .series{font:600 .8rem/1.5 system-ui;letter-spacing:.1em;color:#0a7164}
    :root{--ink:#102942;--teal:#00655e}
    body{color:var(--ink);background:#fff;font-family:Georgia,serif;font-size:1.12rem;line-height:1.65}
    h1,h2,h3{font-family:system-ui,sans-serif;letter-spacing:-.025em;line-height:1.22}
    h1:not(.title){margin-top:2.4rem;border-top:1px solid #c7d5dd;padding-top:1.2rem}
    h2{color:var(--teal)} a{color:var(--teal);text-underline-offset:.18em}
    img{max-width:100%} td,th{font: .93rem/1.4 system-ui;padding:.55rem}
    th{background:var(--ink);color:white} .definition,.proposition,.example,.lemma,.theorem{margin:1.4em 0;padding:.1em 1em;border-left:3px solid var(--teal)} .definition strong,.proposition strong,.example strong{color:var(--teal)} tbody tr:nth-child(even){background:#eff5f4}
    figcaption{color:#384e63;font-family:system-ui}
    pre{padding:1em;background:#eef4f4}code{overflow-wrap:anywhere}
    @media print {#paper-frontmatter{display:block}.paper-frontmatter-page{break-before:page}}
    </style></head>""",
    )
    import yaml
    from number_equations import prepare

    cfg = yaml.safe_load((PAPER / "config.yaml").read_text())
    author = cfg["authors"][0]
    contact = html.escape(author["email"])
    orcid = html.escape(author["orcid"])
    publication = cfg["publication"]
    status = html.escape(publication.get("doi") or publication["doi_status"])
    byline = '<p class="author">Daniel Ari Friedman</p>'
    if body.count(byline) != 1:
        raise ValueError("Unexpected byline structure")
    body = body.replace(
        byline,
        '<div class="author" style="font:1rem/1.4 system-ui;text-align:center;margin:.65rem auto">'
        '<strong>Daniel Ari Friedman</strong> · Active Inference Institute<br>'
        f'<a href="mailto:{contact}">{contact}</a><br>'
        f'<a href="https://orcid.org/{orcid}">ORCID {orcid}</a> · DOI {status}</div>'
        '<p class="series" style="text-align:center">RESEARCH PREPRINT &nbsp; / &nbsp; OFFLINE EDITION</p>',
    )
    labels = prepare()
    aux = (ROOT / "output/pdf/_combined_manuscript.aux").read_text()
    pdf_order = re.findall(r"\\newlabel\{eq:([^}]+)\}\{\{(\d+)\}", aux)
    html_order = re.findall(r'<span id="eq:([^"]+)">\s*<math\b[^>]*display="block"[^>]*>.*?\\qquad\{\((\d+)\)\}</annotation>', body, re.S)
    expected = [(key, str(index)) for index, key in enumerate(labels, 1)]
    if pdf_order != expected or html_order != expected or not labels:
        raise ValueError(("Display numbering disagreement", expected, pdf_order, html_order))
    pdf = ROOT / "output/pdf" / (ROOT.name + "_combined.pdf")
    printed = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True)
    cover = printed.split("\f")[0]
    for field in (author["name"], author["affiliation"], contact, orcid, "DOI: " + status):
        if field not in cover:
            raise ValueError("Missing cover field " + field)
    for _, number in expected:
        if not re.search(r"\(" + number + r"\)\s*$", printed, re.M):
            raise ValueError("Missing printed equation " + number)

    counts, numbers = {}, {}
    for file in sorted(PAPER.glob("0*.md")):
        for key in re.findall(r"\#((?:def|prop|lem|ex|claim|ax|cor|thm|rem):[\w-]+)", file.read_text()):
            kind = {"def":"Definition","prop":"Proposition","lem":"Lemma","ex":"Example","thm":"Theorem","ax":"Axiom","claim":"Claim","cor":"Corollary","rem":"Remark"}[key.split(":")[0]]
            counts[kind] = counts.get(kind,0)+1
            numbers[key] = f"{kind} {counts[kind]}"
            if f'id="{key}"' not in body or numbers[key] not in " ".join(body.split()) or numbers[key] not in " ".join(printed.split()):
                raise ValueError(("Unresolved formal block",key,numbers[key]))
    if not numbers or "[?]" in printed or re.search(r"@(?:eq|def|prop|thm|lem|ex|fig):",printed):
        raise ValueError("Unresolved reference or absent formalisms")
    from PIL import Image
    for path in (PAPER / "figures").glob("*.png"):
        with Image.open(path) as img:
            if img.mode!="RGB" or img.getpixel((0,0))!=(255,255,255) or sum(n for n,v in img.getcolors(250000) if v==(255,255,255)) < .55*img.height*img.width:
                raise ValueError("Nonwhite background " + path.name)
    # Rewrite repository-relative links in supplemental chapters to portable GitHub URLs.
    repo_blob = "https://github.com/ActiveInferenceInstitute/gnn-domain-music/blob/main/"
    def _portable_href(match):
        quote, href = match.group(1), html.unescape(match.group(2))
        if href.startswith(("#", "https://", "http://", "mailto:", "doi:")):
            return match.group(0)
        target = (PAPER / href).resolve()
        try:
            relative = target.relative_to(ROOT).as_posix()
        except ValueError:
            return match.group(0)
        if not target.exists():
            return match.group(0)
        return f"href={quote}{repo_blob}{relative}{quote}"

    body = re.sub(r"href=([\"'])(.*?)\\1", _portable_href, body)
    a = Audit()
    a.feed(body)
    missing = a.links - a.labels - {""}
    if (
        missing
        or a.figures != (12 if (ROOT / "domain.json").is_file() else 8)
        or re.search(r'@import|url\(\s*["\x27]?https?://', body)
    ):
        raise ValueError((missing, a.figures))
    path = ROOT / "output/offline.html"
    path.write_text(body)
    data = {
        "source_sha256": digest(source),
        "formal_blocks": numbers,
        "extension_sha256": digest(ROOT / "evidence/extension.json"),
        "generative_sha256": digest(ROOT / "evidence/generative.json"),
        "domain_check_sha256": digest(ROOT / "evidence/domain-check.json"),
        "domain_proof_sha256": digest(ROOT / "formal/Domain.lean"),
        "market_sha256": digest(ROOT / "evidence/report-market.json")
        if (ROOT / "scripts/report_market.py").is_file() else None,
        "integration_sha256": digest(ROOT / "evidence/integration.json"),
        "offline_sha256": digest(path),
        "figures": a.figures,
        "pages": len([block for block in printed.split("\f") if block.strip()]),
        "unresolved_references": printed.count("[?]"),
        "mathml": a.maths,
        "numbered_equations": dict(expected),
        "contact": contact,
        "doi_status": status,
        "manuscript_doi": json.loads((PAPER / "reservation.json").read_bytes())["doi"],
        "model_study_sha256": digest(ROOT / "evidence/model-study.json"),
        "acquisition_sha256": digest(ROOT / "evidence/acquisition.json")
        if (ROOT / "models/acquisition.gnn.md").is_file() else None,
        "internal_links": len(a.links),
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "pdf_sha256": digest(ROOT / "output/pdf" / (ROOT.name + "_combined.pdf")),
        "pilot_sha256": digest(ROOT / "evidence/pilot.json"),
        "robustness_sha256": digest(ROOT / "evidence/robustness.json"),
    }
    (REPORTS / "offline-edition.json").write_text(json.dumps(data, indent=2) + "\n")
    print(
        "Offline edition",
        data["offline_sha256"][:16],
        a.figures,
        "illustrations,",
        a.maths,
        "equations",
    )


if __name__ == "__main__":
    create()
