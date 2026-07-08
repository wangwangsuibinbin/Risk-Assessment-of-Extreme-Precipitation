# Map Readability And Construction Recommendations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Improve full-period manuscript maps and add concrete 25-year construction-screening recommendations using the existing RPEI, CAPF, and exposed-ratio indicators.

**Architecture:** Keep the numerical pipeline unchanged. Add a small recommendation builder that consumes the existing P50 summary table, update full-period plotting layout/colors, and update the manuscript to report the new visual and recommendation outputs.

**Tech Stack:** Python standard library, NumPy, Matplotlib, existing raster helpers, LaTeX/PDF rendering with Poppler.

---

### Task 1: Test The New Plotting Contract

**Files:**
- Modify: `cmip6/tests/test_full_period_plotting.py`

- [ ] **Step 1: Add failing tests**

Add tests that import `spatial_panel_specs` from `plot_full_period_figures` and verify this order:

```python
[
    ("2026_2050", "MV"),
    ("2026_2050", "LV"),
    ("2051_2075", "MV"),
    ("2051_2075", "LV"),
    ("2076_2100", "MV"),
    ("2076_2100", "LV"),
]
```

Also assert that `map_style("rpei")` and `map_style("capf")` use darker high-end colors than the old pale map palette.

- [ ] **Step 2: Run the targeted test**

Run:

```powershell
python -m unittest tests.test_full_period_plotting -v
```

Expected: fail because `spatial_panel_specs` does not exist and the palette has not been changed.

### Task 2: Implement 3 By 2 Spatial Maps And Stronger Colors

**Files:**
- Modify: `cmip6/plot_full_period_figures.py`
- Modify: `cmip6/plot_revision_model_sensitivity.py`

- [ ] **Step 1: Add spatial panel order helper**

Create `spatial_panel_specs()` returning period-row and asset-column order.

- [ ] **Step 2: Update `draw_spatial_maps`**

Change the figure from 2 by 3 to 3 by 2, using rows for periods and columns for assets. Keep one horizontal color bar.

- [ ] **Step 3: Update median map colors**

Replace the old pale median RPEI and CAPF color lists with higher-contrast discrete colors while keeping current level thresholds.

- [ ] **Step 4: Run plotting tests**

Run:

```powershell
python -m unittest tests.test_full_period_plotting -v
```

Expected: pass.

### Task 3: Add Construction Recommendation Builder

**Files:**
- Create: `cmip6/build_construction_recommendations.py`
- Create: `cmip6/tests/test_construction_recommendations.py`

- [ ] **Step 1: Add failing recommendation tests**

Test that the conservative upper bound of model ranges controls class assignment:

- low values produce `Monitor and review`
- elevated exposed ratio or RPEI produces `Planning reserve`
- elevated RPEI with CAPF above 1.2 or exposed ratio at least 0.85 produces `Priority reinforcement`

- [ ] **Step 2: Run the targeted test**

Run:

```powershell
python -m unittest tests.test_construction_recommendations -v
```

Expected: fail because the module does not exist.

- [ ] **Step 3: Implement the builder**

Read `revision_full_period_nonstationary/tables/model_sensitivity_global_summary.csv`, filter `quantile == "p50"`, group by asset, scenario, and period, calculate min/max ranges for exposed ratio, RPEI median, and CAPF median, classify recommendations, and write `revision_full_period_nonstationary/tables/construction_recommendations.csv`.

- [ ] **Step 4: Run recommendation tests**

Run:

```powershell
python -m unittest tests.test_construction_recommendations -v
```

Expected: pass.

### Task 4: Regenerate Outputs And Update Manuscript

**Files:**
- Modify: `PaperShell/Source/paper.tex`
- Modify: `PaperShell/Source/abstract.tex`
- Generated: `cmip6/revision_full_period_nonstationary/tables/construction_recommendations.csv`
- Generated: `PaperShell/Source/fig/FullPeriod_RPEI_ssp245_p50.pdf`
- Generated: `PaperShell/Source/fig/FullPeriod_CAPF_ssp245_p50.pdf`

- [ ] **Step 1: Regenerate figures**

Run:

```powershell
& 'D:\QGIS 3.40.11\bin\python-qgis-ltr.bat' .\plot_full_period_figures.py --root '.\revision_full_period_nonstationary' --plot-data-dir '.\revision_full_period_nonstationary\plot_data' --output-dir '.\revision_full_period_nonstationary\figures_manuscript' --supplementary --also-jpeg
```

- [ ] **Step 2: Build recommendation CSV**

Run:

```powershell
python .\build_construction_recommendations.py --root '.\revision_full_period_nonstationary'
```

- [ ] **Step 3: Copy revised manuscript figures**

Copy the revised `RPEI_ssp245_p50.pdf` and `CAPF_ssp245_p50.pdf` into `PaperShell/Source/fig/` using the existing `FullPeriod_*.pdf` names.

- [ ] **Step 4: Update manuscript**

Update text to say spatial-map rows are future windows and columns are voltage classes. Add a compact recommendation matrix with rows for asset/scenario and columns for the three future windows.

### Task 5: Final Verification

**Files:**
- Verify: `PaperShell/Source/paper.pdf`

- [ ] **Step 1: Run all tests**

Run:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

Expected: all tests pass.

- [ ] **Step 2: Compile paper**

Run from `PaperShell/Source`:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
bibtex paper
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
```

Expected: `paper.pdf` builds without undefined references.

- [ ] **Step 3: Render and inspect PDF pages**

Run:

```powershell
pdftoppm -png -r 110 paper.pdf ..\..\tmp\pdfs_recommendations\paper
```

Inspect pages containing the spatial maps and recommendation table for legibility, no blank pages, no overlap, and no stale text.
