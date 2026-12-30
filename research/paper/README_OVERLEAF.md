# EchoLang — IEEE Access Overleaf Package

This folder contains the complete Overleaf-ready LaTeX manuscript for **IEEE Access**:

- `main.tex` — Two-column IEEE manuscript (`IEEEtran`, compiles out-of-the-box on Overleaf with **pdfLaTeX**, zero missing proprietary `.cls` files, safe Unicode handling for Igbo subdots `ị, ọ, ụ, ṅ`).
- `references.bib` — 26 verified BibTeX references (0 orphan citations, 0 missing keys).
- `figures/` — 5 vector PDF + 300-DPI PNG figures generated directly from verified Tier 2 (`n = 969` full FLEURS) and Phase B2 + native `whisper.cpp` physical mobile JSONs:
  - `fig1_asr_pareto_tier2.pdf`
  - `fig2_nmt_baselines_truecaser.pdf`
  - `fig3_cascade_taxonomy_tier2.pdf`
  - `fig4_mobile_cross_platform.pdf`
  - `fig5_native_bottleneck_waterfall.pdf`
- `echolang_ieee_access_overleaf.zip` — Single drag-and-drop zip for Overleaf.

## How to Open & Compile on Overleaf (30 Seconds)
1. Go to [Overleaf](https://www.overleaf.com/) → **New Project** → **Upload Project**.
2. Upload `echolang_ieee_access_overleaf.zip`.
3. Click **Recompile** (default `pdfLaTeX` compiler works cleanly).

## Switching to Official `ieeeaccess.cls` Right Before Submission
When ready to submit to IEEE Access:
1. Download the official **IEEE Access LaTeX Template** from IEEE Author Center (which bundles `ieeeaccess.cls` and IEEE Access logo assets).
2. Replace `\documentclass[journal,twoside]{IEEEtran}` with `\documentclass{ieeeaccess}`, copy the `\history{}`, `\doi{}`, `\address{}`, and `\EOD` wrapper macros from the IEEE Access sample, replace the two placeholder `\fbox{Photo}` boxes in `\begin{IEEEbiography}` with author headshots, and update author emails/affiliations after Dr Sneha Verma's review.
