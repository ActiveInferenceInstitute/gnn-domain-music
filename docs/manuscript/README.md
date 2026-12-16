# Rendering the manuscript

[Read the paper](../../paper/gnn-domain-music.pdf) · [Project](../../README.md) · [Reproduction notes](../release.md)

**Timing and tonal inference in changing musical ensembles**

Daniel Ari Friedman · Active Inference Institute · [ORCID 0000-0001-6232-9096](https://orcid.org/0000-0001-6232-9096) · [daniel@activeinference.institute](mailto:daniel@activeinference.institute)

## Read the source

[Abstract](00_abstract.md) · [Introduction](01_introduction.md) · [Methods](02_methods.md) · [Results](03_results.md) · [Discussion](04_discussion.md) · [Reproduction](05_reproducibility.md)

The [configuration](config.yaml) defines the cover and byline. The [bibliography](references.bib) and [figure inventory](figures/figure_registry.json) are part of the manuscript source. Keep the public protocol, held-out measurements and earlier controls distinguishable in text and figures.

## Build from a clean revision

Use a separate checkout of [the reviewed manuscript rendering source](https://github.com/docxology/template/tree/0fe518f39b79bd35e257d4f6ff518053d563a88a) at commit `0fe518f39b79bd35e257d4f6ff518053d563a88a` or a merge containing the identical Git tree `30248e8722ff73227b3c090829a57e913ef517f6`. The patch at `scripts/validation.patch` documents the historical renderer. Leave it unapplied for this build.

Install Python 3.14 for the renderer, Python 3.14 or 3.15 for the experiments, Git, uv, Pandoc 3, pandoc-crossref, Poppler and TeX Live with XeLaTeX, BibTeX and kpsewhich. Prepare the locked environment before going offline.

From the root of a clean study checkout, point `TEMPLATE_ROOT` to the dedicated Template checkout. Use a directory named `gnn-domain-music` for the study.

```sh
export TEMPLATE_ROOT="/absolute/path/to/dedicated/template"
test "$(git -C "$TEMPLATE_ROOT" rev-parse 'HEAD^{tree}')" = "30248e8722ff73227b3c090829a57e913ef517f6"
(cd "$TEMPLATE_ROOT" && uv sync --locked --no-default-groups --group rendering)
export PYTHON=python3.15
sh run.sh check
sh run.sh paper
```

The wrapper verifies the tree, registers the local project for rendering and rejects a conflicting registration. Use a fresh checkout to prevent older hydrated chapters from taking precedence. The build checks the committed evidence and regenerates the figures before composing the paper. Review any discrepancy at its source.

Inspect `output/pdf/gnn-domain-music_combined.pdf`, `output/offline.html` and the reports in `output/reports/`. The repository copy is `paper/gnn-domain-music.pdf`. Check the PDF digest against the build record before updating the tracked copy.

## Verify the cover and equation sequence

Confirm the author, contact and reserved manuscript DOI `10.5281/zenodo.25247867` on the cover. A reserved identifier may remain inactive until Zenodo publication. The software revision has a separate [citation record](../../CITATION.cff).

Give each display a stable key and refer to it with `@eq:` followed by that key. Use one pair of `$$` delimiters per display and an aligned environment for related lines that share a number. The renderer assigns numbers in reading order. After changing a display, run `python3.15 scripts/number_equations.py`, review the labels and commit the source before rendering. Check that both the PDF and portable HTML resolve every reference.

## Revise a measurement

Start with the implementation and its tests. Preserve earlier [measurements](../../evidence/) and create a new protocol for changes to fixed inputs. Keep the direction of improvement, units, pairing and realized sample visible with every estimate. For a control, run `sh run.sh model` and check the result against [the model evidence](../../evidence/model-study.json). Run `sh run.sh evidence` in a clean working copy and inspect `git diff -- evidence` before proposing any replacement.

[Claim register](../claims.md) · [Analysis code](../../scripts/model_study.py) · [Integration sources and licenses](../../integration/sources.json) · [Assumption checks](../../formal/README.md)
