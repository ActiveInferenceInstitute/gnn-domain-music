#!/bin/sh
# Render the continuation manuscript from continuation/ with a pinned Template checkout.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd -P)
project="$root/continuation"
: "${TEMPLATE_ROOT:?Set TEMPLATE_ROOT to the pinned Template checkout as documented in continuation/README.md}"
core=$(cd "$TEMPLATE_ROOT" && pwd -P)
name=gnn-domain-music-continuation
pin=30248e8722ff73227b3c090829a57e913ef517f6
test "$(git -C "$core" rev-parse HEAD^{tree})" = "$pin" || { echo "Use the qualified Template tree" >&2; exit 2; }
git -C "$core" diff --quiet HEAD -- infrastructure scripts/pipeline pyproject.toml uv.lock || { echo "Modified renderer" >&2; exit 2; }
python="${TEMPLATE_PYTHON:-$core/.venv/bin/python}"
test -x "$python" || { echo "Install the locked renderer first (or set TEMPLATE_PYTHON)" >&2; exit 2; }
mkdir -p "$core/projects/working"
slot="$core/projects/working/$name"
if [ ! -e "$slot" ] && [ ! -L "$slot" ]; then
    ln -s "$project" "$slot"
    trap 'if [ -L "$slot" ] && [ "$(readlink "$slot")" = "$project" ]; then unlink "$slot"; fi' EXIT
fi
test "$(cd "$slot" && pwd -P)" = "$project" || { echo "Template project name is already in use" >&2; exit 2; }
if [ -n "$(git status --porcelain --untracked-files=normal)" ]; then
    echo "Build from a clean, committed revision so the receipt identifies the paper." >&2
    exit 2
fi
export ENABLE_PDF=1 ENABLE_HTML=1 ENABLE_SLIDES=0 ENABLE_DOCX=0 ENABLE_EPUB=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-$(git log -1 --format=%ct)}
export SOURCE_DATE_EPOCH
mkdir -p "$project/output/figures"
cp "$project/docs/manuscript/figures/"*.png "$project/docs/manuscript/figures/figure_registry.json" "$project/output/figures/"
cd "$core"
"$python" scripts/pipeline/stage_03_render.py --project "working/$name" --skip-manuscript-hydration
"$python" scripts/pipeline/stage_04_validate.py --project "working/$name"
for art in "pdf/${name}_combined.pdf" web/index.html reports/validation_report.md reports/rendered_provenance.json; do
    test -s "$project/output/$art" || { echo "Missing $art" >&2; exit 1; }
done
echo "Rendered continuation manuscript under $project/output"
