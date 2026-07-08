# Map Readability And Construction Recommendations Design

## Goal

Revise the full-period nonstationary GEV outputs so the manuscript provides clearer spatial maps and concrete construction-screening recommendations for each 25-year future window.

## Requirements

- Spatial maps must use a 3 row by 2 column layout so each map panel is larger in the paper.
- Rows represent the three 25-year windows: 2026-2050, 2051-2075, and 2076-2100.
- Columns represent medium-voltage and low-voltage infrastructure.
- Each spatial figure keeps one shared color bar.
- Median-map colors must be stronger than the current pale palette while preserving the original RPEI and CAPF thresholds.
- Construction recommendations must use the existing screening indicators: median RPEI, median CAPF, and infrastructure-length exposed ratio.
- Recommendation classes must be reported by asset type, SSP, and future window.
- The manuscript must describe the classes as screening guidance, not as direct failure probabilities or universal engineering safety factors.

## Recommendation Classes

- `Monitor and review`: exposed ratio is below 0.5, median RPEI is below 0.25, and median CAPF is not above 1.2.
- `Planning reserve`: at least one original indicator is elevated: exposed ratio is at least 0.5, median RPEI is at least 0.25, or median CAPF is above 1.2.
- `Priority reinforcement`: median RPEI is elevated and either median CAPF is above 1.2 or exposed ratio is at least 0.85.

For model ranges, the upper bound is used as the conservative trigger. The output table retains the numeric ranges so readers can see the underlying values.

## Files

- `cmip6/plot_full_period_figures.py`: add reusable spatial panel ordering and switch full-period spatial maps to 3 by 2.
- `cmip6/plot_revision_model_sensitivity.py`: strengthen median-map palettes.
- `cmip6/build_construction_recommendations.py`: create recommendation CSV from the existing P50 summary table.
- `cmip6/tests/test_full_period_plotting.py`: cover layout ordering and palette contrast.
- `cmip6/tests/test_construction_recommendations.py`: cover recommendation classification and table shaping.
- `PaperShell/Source/paper.tex`: update spatial-map wording and add construction recommendation table.
- `PaperShell/Source/abstract.tex`: mention the recommendation matrix.

## Verification

- Run targeted tests for plotting and recommendations.
- Run the full `unittest` suite.
- Regenerate full-period figures.
- Copy revised manuscript figures to the PaperShell figure folder.
- Generate construction recommendation CSV.
- Compile `paper.pdf` with LaTeX and render pages with `pdftoppm`.
- Visually inspect the revised figure pages and recommendation table page.
