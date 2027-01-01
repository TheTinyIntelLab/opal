# Opal v2 research preprint

The manuscript is LaTeX. [`paper/main.tex`](../paper/main.tex) is the source, [`paper/references.bib`](../paper/references.bib) holds the twenty references, [`paper/arxiv.sty`](../paper/arxiv.sty) is the style file, and [`paper/main.pdf`](../paper/main.pdf) is the built document. It runs to 51 pages and carries 43 tables, the five-track schematic, and a run-by-run appendix covering every assay.

Rebuild the PDF with any TeX distribution that ships `latexmk` and `bibtex`:

```bash
cd paper
latexmk -pdf main.tex
```

`latexmk` runs pdflatex, bibtex, and two more pdflatex passes, which is what the cross-references and the bibliography need. A single pdflatex run leaves every citation and table number unresolved.

## Links from the earlier preprint

These anchors are kept so links written against the earlier Markdown manuscript still resolve. Most name a section the PDF still carries, reachable through the bookmark panel of a PDF reader. A few name material the restructured manuscript dropped: the Opal-Bench scopes moved out to the benchmark's own repository, and the per-cycle headings lost their dates when the chronology was folded into the appendix.

<a id="abstract"></a>

- Abstract

<a id="study-protocol"></a>

- Study protocol

<a id="2-origins-the-pre-registered-negative-benchmark-november-2026-pilots-19"></a>

- 2. Origins: The Pre-Registered Negative Benchmark (November 2026, Pilots 1–9)

<a id="3-the-9-feature-baseline"></a>

- 3. The 9-feature baseline

<a id="4-complete-chronological-record-cycles-1-through-8"></a>

- 4. Complete Chronological Record: Cycles 1 through 8

<a id="cycle-1-2026-12-26--linear-oracle-analysis-07-pass"></a>

- Cycle 1 (2026-12-26) — Linear oracle analysis (`0/7 PASS`)

<a id="cycle-2-2026-12-26--orthogonalized-epistasis-target-06-pass"></a>

- Cycle 2 (2026-12-26) — Orthogonalized epistasis target (`0/6 PASS`)

<a id="cycle-3-26-december-2026--earlier-ensemble-and-the-gse290153-miss"></a>

- Cycle 3 (26 December 2026) — Earlier ensemble and the GSE290153 miss

<a id="cycle-4-2026-12-26--7884-features--the-gse343308-external-failure-do-not-promote"></a>

- Cycle 4 (2026-12-26) — 78–84 Features & The `GSE343308` External Failure (`DO NOT PROMOTE`)

<a id="cycle-5-2026-12-26--covariance-collapse-autopsy-20252026-frontier-benchmark--ford23-do-not-promote"></a>

- Cycle 5 (2026-12-26) — Covariance-Collapse Autopsy, 2025–2026 Frontier Benchmark & `FORD23` (`DO NOT PROMOTE`)

<a id="cycle-6-2026-12-26--9-block-heterogeneous-dof-bma-113-on-primary-human-car-t-gse272884--catching-the-1-line-k--0-bug-do-not-promote"></a>

- Cycle 6 (2026-12-26) — 9-Block Heterogeneous-DOF BMA, #1/13 on Primary Human CAR-T `GSE272884`, & Catching the 1-Line `k = 0` Bug (`DO NOT PROMOTE`)

<a id="cycle-7-2026-12-2627--zero-shot-gate-and-grid-sensitivity-on-gse215347-do-not-promote"></a>

- Cycle 7 (2026-12-26/27) — Zero-shot gate and grid sensitivity on `GSE215347` (`DO NOT PROMOTE`)

<a id="cycle-8-2026-12-27--bounded-grid-and-zero-shot-gate-promote"></a>

- Cycle 8 (2026-12-27) — Bounded grid and zero-shot gate: `PROMOTE`

<a id="5-registered-results-for-the-default-weights"></a>

- 5. Registered results for the default weights

<a id="51-internal-gates"></a>

- 5.1 Internal gates

<a id="52-one-shot-sealed-external-confirmation-gse154112-spent-10--3--3-pass"></a>

- 5.2 One-Shot Sealed External Confirmation: `GSE154112` (SPENT #10) — 3 / 3 PASS

<a id="53-one-shot-confirmation-and-spent-holdout-diagnostic"></a>

- 5.3 One-shot confirmation and spent-holdout diagnostic

<a id="feature-availability-ablation"></a>

- Feature availability ablation

<a id="opal-bench-evaluation"></a>

- Opal-Bench evaluation

<a id="standard-scope"></a>

- Standard scope

<a id="public-only-scope"></a>

- Public-only scope

<a id="7-spent-holdouts"></a>

- 7. Spent holdouts

<a id="8-honest-limitations--open-problems"></a>

- 8. Honest Limitations & Open Problems

<a id="retrospective-follow-up-on-low-data-calibration"></a>

- Retrospective follow-up on low-data calibration

<a id="9-the-research-tracks"></a>

- 9. The research tracks

<a id="91-opal-norman--expression-response-of-a-crispra-gene-pair"></a>

- 9.1 `Opal-Norman` — expression response of a CRISPRa gene pair

<a id="92-opal-emeraldbay--expression-response-of-a-compound-pair"></a>

- 9.2 `Opal-EmeraldBay` — expression response of a compound pair

<a id="93-opal-growth--fitness-of-a-digenic-yeast-sga-pair"></a>

- 9.3 `Opal-Growth` — fitness of a digenic yeast SGA pair

<a id="94-opal-chem--percent-growth-of-a-two-drug-dose-matrix-row"></a>

- 9.4 `Opal-Chem` — percent growth of a two-drug dose-matrix row

<a id="10-reproducibility-engineering"></a>

- 10. Reproducibility engineering

<a id="11-reproduction-and-licence"></a>

- 11. Reproduction and licence
