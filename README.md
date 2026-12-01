# Specdata_bache

Visible-range spectra of 26 thin-film samples, measured with a Seeman fibre-optic spectrometer.
Two measurement modes of the same sample set are stored: **reflection** and **transmission**.

## Layout

```
reflection/           reflectance spectra, one folder per sample
  A1/  A1.txt  A1.xp
  ...
  XX1_purple/  XX1.txt  XX1.xp
  XX2_green/   XX2.txt  XX2.xp
transmission/         transmittance spectra, one folder per sample
  A1/ ... XX2_green/
  analysis.csv                per-sample features and classes
  transmission_spectra_analysis.md / .pdf   analysis report
  figs/                       figures used by the report
  scripts/                    analysis code (analyze.py, quality.py, make_pdf.py)
```

Samples: `A1–A6`, `B1–B6`, `C1–C6`, `D1–D6`, plus `XX1_purple` and `XX2_green` (26 in total).
The A/B/C/D prefix is a batch or position label, **not** a material class — see the report.

## File formats

| Extension | Content |
|---|---|
| `.txt` | two tab-separated columns: wavelength (nm), signal (%) |
| `.xp`  | XML from the spectrometer software; the two data arrays are float32 encoded as hex |

`.txt` and `.xp` are two storage formats of the *same* measurement, not independent repeats.

## Measurement

| Item | Value |
|---|---|
| Spectrometer | Seeman fibre-optic, model/SN `250902X15` |
| Integration time | 50 ms |
| Wavelength | 200.18–1056.95 nm, 1963 points, step 0.52 nm |
| Acquisition | 2026-10-09, single scan per sample, no averaging |

## Trusted window

* Below 300 nm every sample is fully absorbing (shared UV cut-off near 350 nm).
* 700–860 nm shows a dip common to all samples — a likely second-order diffraction artefact.
* 1000–1050 nm has an end-of-scan artefact (points dropping to 0).
* The classification in the report therefore uses **400–580 nm** only.

## Reproducing the analysis

```bash
cd transmission
pip install numpy scipy matplotlib markdown
python scripts/analyze.py     # writes analysis.csv and figs/*.png
python scripts/quality.py     # noise, repeatability, label-consistency stats
python scripts/make_pdf.py    # renders the Markdown report to PDF
```
