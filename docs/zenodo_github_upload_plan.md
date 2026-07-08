# Zenodo and GitHub upload plan

This note defines the upload package for the revised five-GCM nonstationary GEV workflow. It separates citable data products for Zenodo from reproducible code for GitHub, so the manuscript can cite a stable data DOI and a tagged code release.

## Recommended upload strategy

Use two public records:

1. **Zenodo data record** for derived data, source tables, manuscript figure data, diagnostics, and final figure products.
2. **GitHub code repository** for scripts, tests, documentation, and manuscript source. Create a tagged release, then archive that release on Zenodo or link it from the Zenodo data record.

Reason: the revised raster outputs are about 15.5 GB, which is appropriate for Zenodo but not GitHub. GitHub warns above 50 MiB per file, blocks files above 100 MiB, and recommends repositories remain under 1 GB when possible. Zenodo currently gives each record a default storage quota of 50 GB, so the current revised data package fits in one record.

## Zenodo data record

Suggested record title:

`Derived data for global screening of climate-driven erosion in precipitation return periods for low- and medium-voltage electrical infrastructure`

Suggested resource type:

`Dataset`

Suggested version:

`v1.0.0`

Suggested licence:

Use `CC-BY-4.0` or `CC0-1.0` only if all derived rasters and tables can legally be redistributed. If the infrastructure or income-group inputs impose reuse limits, use a more restrictive rights statement and cite those source datasets instead of relicensing them.

### Upload as separate archives

Upload separate zip files rather than one opaque archive. This makes review and reuse easier.

| Archive | Local source | Approx. size | Include | Purpose |
|---|---:|---:|---|---|
| `source_tables_and_plot_data_v1.zip` | `cmip6/revision_full_period_nonstationary/tables/`; `cmip6/revision_full_period_nonstationary/plot_data/` | 6.2 MB | CSV summaries, supplementary table source data, annual spatial summaries, annual threshold summaries, heatmap source data | Reproduce manuscript tables, Figure 5--7 source data, and supplementary tables |
| `indicator_rasters_rpei_capf_v1.zip` | `cmip6/revision_full_period_nonstationary/results_for_rpei/`; `cmip6/revision_full_period_nonstationary/results_for_capf/` | 3.56 GB | P25/P50/P75 RPEI and CAPF GeoTIFF outputs by asset, SSP, period, and GCM | Reproduce spatial RPEI/CAPF maps and grid-cell distributions |
| `gev_outputs_and_reference_rasters_v1.zip` | `cmip6/revision_full_period_nonstationary/results_for_gev/` | 11.73 GB | fitted nonstationary outputs, near-current reference rasters, equivalent return-period rasters, diagnostics CSVs | Audit fitted GEV outputs and derived indicators |
| `trend_and_supplementary_rasters_v1.zip` | `cmip6/revision_full_period_nonstationary/results_for_slopes/` | 158 MB | slope/trend raster products | Reproduce supplementary temporal-change maps |
| `figure_outputs_v1.zip` | `cmip6/revision_full_period_nonstationary/figures_manuscript/`; selected `PaperShell/Source/fig/` | 42-60 MB | final PDF/JPEG figure products, including maps, violin plots, annual curves, Supplementary Figure S1 | Reviewer inspection and figure reproduction |
| `grid_and_infrastructure_weights_v1.zip` | `cmip6/data/`; `cmip6/MV.tif`; `cmip6/LV.tif` | 80 MB | project reference grid, country/income rasters, MV/LV gridded line-length weights | Reproduce grid overlay and length-weighted summaries |
| `workflow_logs_v1.zip` | `cmip6/revision_full_period_nonstationary/*.log` | <1 MB | prepare, verify, fit, download logs | Reproducibility audit trail |

### Add these files to the Zenodo record root

- `README.md`: describe datasets, files, units, model list, SSP list, time windows, and how each archive maps to manuscript figures/tables.
- `manifest.csv`: one row per archive/file with `filename`, `description`, `format`, `size_bytes`, `supports_figure_or_table`, `generated_by_script`, `license_or_source`.
- `checksums_sha256.txt`: checksum for every uploaded archive.
- `metadata.json`: optional machine-readable metadata with creators, title, version, related identifiers, and funding.

### Zenodo README content

Include these sections:

```text
# Derived data for global precipitation return-period screening

## Summary
Derived data supporting the manuscript on climate-driven erosion of precipitation return periods for global low- and medium-voltage electrical infrastructure.

## Models and scenarios
GCMs: ACCESS-CM2, ACCESS-ESM1-5, MPI-ESM1-2-HR, MRI-ESM2-0, NorESM2-MM.
SSPs: SSP1-2.6, SSP2-4.5, SSP3-7.0, SSP5-8.5.
Reference period: 1985-2025.
Future windows: 2026-2050, 2051-2075, 2076-2100.

## Files
[Use the archive table above.]

## Variables and units
RPEI: dimensionless return-period erosion index.
CAPF: dimensionless climate-adjusted precipitation factor.
Pwin: cumulative exceedance probability over a 25-year window.
Line length: metres, derived before gridded aggregation.
Rasters: GeoTIFF on the project WGS84 reference grid.

## Provenance
Inputs were derived from NASA NEX-GDDP-CMIP6 daily precipitation, global electrical infrastructure data, and country/income-group screening attributes. Continuous nonstationary GEV models were fitted over 1985-2100 for each GCM-SSP pair.

## Code
The code repository is [GitHub URL to be inserted]. The archived code release is [Zenodo code DOI to be inserted].

## Citation
[Creator list] (2026). Derived data for global screening of climate-driven erosion in precipitation return periods for low- and medium-voltage electrical infrastructure, version v1.0.0. Zenodo. [DOI to be inserted].
```

## GitHub code repository

Suggested repository name:

`global-power-grid-precipitation-screening`

Suggested root structure:

```text
README.md
LICENSE
CITATION.cff
environment.yml
requirements.txt
.gitignore
cmip6/
  model_config.py
  download_nex_gddp_cmip6.py
  download_nex_gddp_cmip6.ps1
  prepare_full_period_rx1d.py
  nonstationary_gev.py
  fit_gev_by_model.py
  indicators.py
  derive_revision_indicators.py
  full_period_plot_data.py
  build_annual_model_thresholds.py
  build_threshold_sensitivity.py
  build_construction_recommendations.py
  build_supplementary_tables.py
  summarize_model_sensitivity.py
  plot_revision_model_sensitivity.py
  plot_full_period_figures.py
  plot_gev_diagnostics.py
  raster_utils.py
  run_full_period_nonstationary.cmd
  tests/
  docs/
    full_period_nonstationary_gev_calculation.md
    zenodo_github_upload_plan.md
PaperShell/
  Source/
    paper.tex
    abstract.tex
    preamble.inc.tex
    includes.tex
    appendices.tex
    supplementary_tables.tex
    paper.bib
    fig/
```

### Do not put these in GitHub

- `cmip6/revision_full_period_nonstationary/results_for_gev/`
- `cmip6/revision_full_period_nonstationary/results_for_rpei/`
- `cmip6/revision_full_period_nonstationary/results_for_capf/`
- `cmip6/revision_full_period_nonstationary/results_for_slopes/`
- `cmip6/revision_full_period_nonstationary/figures_manuscript/` if you want to keep GitHub small
- `cmip6/revision_nonstationary/` and older intermediate result folders
- old notebook backups such as `* 2024-*.ipynb` and `* 2023-*.ipynb`
- `cmip6/__pycache__/`, `.idea/`, `.vscode/`, `.deps/`
- `PaperShell/Source/layout_check*/`, `render_check*/`, and LaTeX auxiliary outputs (`*.aux`, `*.log`, `*.out`, `*.fls`, `*.fdb_latexmk`, `*.blg`)
- raw downloaded CMIP6 files from `D:\QQ\PhD\cmip6_split`; cite NASA instead of uploading those files

### GitHub README should include

```text
# Global precipitation return-period screening for electrical infrastructure

## Overview
This repository contains the code used to produce the revised five-GCM continuous nonstationary GEV analysis.

## Data
Large derived data are archived on Zenodo: [data DOI].
Raw NEX-GDDP-CMIP6 data are available from NASA and are not redistributed here.

## Reproduction workflow
1. Prepare annual Rx1d inputs.
2. Fit continuous nonstationary GEV models over 1985-2100.
3. Derive RPEI, CAPF, Pwin, and reference sensitivity outputs.
4. Build source tables and figure-ready plot data.
5. Generate manuscript figures and compile the LaTeX manuscript.

## Required software
Python 3.11/3.12, NumPy, pandas, SciPy, matplotlib, rasterio or GDAL, and a LaTeX installation for manuscript compilation. The local workflow used QGIS Python/GDAL for raster IO.

## Citation
Please cite the manuscript, the Zenodo data record, and this code release.
```

## Suggested `.gitignore`

```gitignore
__pycache__/
*.pyc
.idea/
.vscode/
.deps/
tmp/

# Large generated outputs
cmip6/revision_full_period_nonstationary/results_for_gev/
cmip6/revision_full_period_nonstationary/results_for_rpei/
cmip6/revision_full_period_nonstationary/results_for_capf/
cmip6/revision_full_period_nonstationary/results_for_slopes/
cmip6/revision_nonstationary/
cmip6/revision_model_sensitivity/
cmip6/out/

# Old notebook backups and local exploratory files
cmip6/* 2023-*.ipynb
cmip6/* 2024-*.ipynb
cmip6/test*.ipynb
cmip6/wind_dust.ipynb

# Manuscript build and visual QA outputs
PaperShell/Source/*.aux
PaperShell/Source/*.blg
PaperShell/Source/*.fdb_latexmk
PaperShell/Source/*.fls
PaperShell/Source/*.log
PaperShell/Source/*.out
PaperShell/Source/layout_check*/
PaperShell/Source/render_check*/
```

## Upload order

1. Clean GitHub repository and add the code, tests, docs, manuscript source, `.gitignore`, `README.md`, `LICENSE`, `CITATION.cff`, and environment files.
2. Push to GitHub.
3. Create a tagged GitHub release, e.g. `v1.0.0`.
4. Archive the code release on Zenodo or enable GitHub-Zenodo release archiving.
5. Create the Zenodo data record and upload the data archives, `README.md`, `manifest.csv`, and `checksums_sha256.txt`.
6. Add related identifiers in Zenodo:
   - Is supplement to / is referenced by: manuscript DOI, once available.
   - Is supplemented by: GitHub repository URL.
   - Is documented by: code release DOI.
7. Reserve/publish DOI, then replace placeholders in `PaperShell/Source/paper.tex`:
   - `[Zenodo DOI for revised replication data to be inserted before submission]`
   - `[revised reproducibility repository URL to be inserted before submission]`

## Risk flags to resolve before upload

- Confirm whether `cmip6/data/income_group.tif` and derived income-group products can be redistributed, because the manuscript traces them to Liu et al. supplementary country classification.
- Confirm the licence of global electrical infrastructure inputs before uploading derived MV/LV line-length rasters. If redistribution is uncertain, upload only derived aggregate tables and point users to the original source.
- Add a software licence for GitHub. Use MIT/BSD-3-Clause for code only if the authors agree.
- Add a data licence for Zenodo. Use CC-BY-4.0 or CC0 only if third-party rights permit it.
- Generate checksums after the final archives are created.
- Test a clean clone workflow with the Zenodo data downloaded into the expected directory.

## Manuscript availability text after DOI/URL are known

```text
Data Availability
NEX-GDDP-CMIP6 precipitation projections are publicly available from NASA, and global low- and medium-voltage infrastructure data are available from the referenced open power-system mapping dataset. Derived data supporting the revised analysis, including source tables, figure-ready data, fitted-output rasters, indicator rasters, valid-cell masks, diagnostic summaries, reference-sensitivity summaries, threshold-sensitivity summaries, and planning-review class tables, are available at Zenodo: [DOI].

Code Availability
The code used for Rx1d preprocessing, continuous nonstationary GEV fitting, indicator derivation, annual summary generation, supplementary-table generation, threshold-sensitivity analysis, figure production, and LaTeX manuscript compilation is available at [GitHub URL] and archived at [code DOI].
```
