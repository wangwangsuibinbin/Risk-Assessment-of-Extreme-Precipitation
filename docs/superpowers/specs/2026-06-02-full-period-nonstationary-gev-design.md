# Full-Period Nonstationary GEV Design

## Objective

Replace the current gap-separated nonstationary GEV workflow with a continuous
1985-2100 workflow. For each CMIP6 model, SSP scenario, and grid cell, fit one
nonstationary GEV model to all available annual maximum daily precipitation
(Rx1d) values. Use 1985-2025 as the historical reference period and summarize
future changes over three 25-year windows with P25, P50, and P75 maps.

## Time Periods

All documented year ranges include both endpoints. Python configuration uses
half-open intervals.

| Purpose | Documented years | Python interval | Year count |
| --- | --- | --- | --- |
| Full fitting period | 1985-2100 | `(1985, 2101)` | 116 |
| Historical reference | 1985-2025 | `(1985, 2026)` | 41 |
| Future window 1 | 2026-2050 | `(2026, 2051)` | 25 |
| Future window 2 | 2051-2075 | `(2051, 2076)` | 25 |
| Future window 3 | 2076-2100 | `(2076, 2101)` | 25 |

## Data Assembly

Each SSP scenario is fitted independently. The input sequence is continuous:

- Read 1985-2014 Rx1d from the model's `historical` directory.
- Read 2015-2100 Rx1d from the selected SSP directory.
- Concatenate the arrays in chronological order.
- Require one raster for every year from 1985 through 2100. Missing years are
  reported as an error instead of being silently skipped.

Each fitted sample therefore contains 116 annual Rx1d values for one model,
one SSP scenario, and one grid cell.

## Nonstationary GEV Model

Keep the current parameterization:

\[
\mu(t)=\beta_0+\beta_1 c(t)
\]

\[
\sigma(t)=\exp(\alpha_0+\alpha_1 c(t))
\]

\[
\xi(t)=\xi
\]

where \(c(t)\) is the standardized year covariate. Location varies linearly,
log-scale varies linearly, and shape remains constant. Parameters are estimated
by bounded maximum likelihood with the existing L-BFGS-B optimizer and existing
diagnostic reporting.

## Historical Reference

The historical reference is derived from the same fitted nonstationary model,
not from a separate stationary historical GEV fit.

For every supported return period and each historical year from 1985 through
2025:

1. Evaluate the fitted GEV return level.
2. Collect the 41 annual return levels.
3. Take the P50 value across the historical reference period.

The resulting historical P50 return-level bands are the reference precipitation
levels used by both CAPF and RPEI. This avoids mixing stationary and
nonstationary baselines. Because each SSP scenario is fitted independently,
the historical-reference raster is SSP-specific even though its evaluation
years are always 1985-2025.

## Future Window Summaries

For each future window and each supported return period:

1. Evaluate the fitted annual future return level for every year in the window.
2. Evaluate the annual equivalent return period of the historical P50 return
   level under the fitted future-year GEV distribution.
3. Calculate P25, P50, and P75 across the 25 annual values.

Each future window therefore produces:

- Future return-level bands for P25, P50, and P75.
- Future equivalent-return-period bands for P25, P50, and P75.

## Infrastructure Indicators

Income group and asset type select the design return period using the existing
lookup table. The supported return-period bands remain:

```text
1.1, 2, 5, 10, 20, 30, 50, 100, 200 years
```

For each selected design return period:

\[
CAPF_q=\frac{P^f_q(T_d)}{P^h_{50}(T_d)}
\]

\[
RPEI_q=\frac{T_d-T^f_{1-q}(P^h_{50})}{T_d}
\]

where \(q\) is P25, P50, or P75. CAPF and RPEI outputs retain all three
quantiles. Because RPEI decreases as equivalent return period increases, derive
RPEI quantiles using the reverse equivalent-return-period mapping:

```text
RPEI P25 <- equivalent return period P75
RPEI P50 <- equivalent return period P50
RPEI P75 <- equivalent return period P25
```

This produces the same result as calculating annual RPEI values before taking
quantiles, without writing 75 annual equivalent-return-period rasters per
scenario.

## Output Files

Use explicit inclusive year labels and quantile suffixes:

```text
historical_ref_ssp245_1985_2025_<MODEL>.tif
ssp245_pre_2026_2050_p25_<MODEL>.tif
ssp245_pre_2026_2050_p50_<MODEL>.tif
ssp245_pre_2026_2050_p75_<MODEL>.tif
newRT_under_ssp245_2026_2050_p25_<MODEL>.tif
newRT_under_ssp245_2026_2050_p50_<MODEL>.tif
newRT_under_ssp245_2026_2050_p75_<MODEL>.tif
MV_under_ssp245_2026_2050_p25_<MODEL>.tif
MV_under_ssp245_2026_2050_p50_<MODEL>.tif
MV_under_ssp245_2026_2050_p75_<MODEL>.tif
```

Apply the same naming pattern to all SSP scenarios, future windows, models,
asset classes, CAPF rasters, and RPEI rasters.

Write new results to a new output root so the existing manuscript results
remain available for comparison.

## Plotting

Update manuscript plotting to support the three future windows and quantile
selection.

- Default manuscript maps use the within-window annual P50.
- Additional P25 and P75 maps show the lower and upper within-window annual
  summaries.
- Preserve the combined MV/LV layout with one shared colorbar.
- Use explicit labels: `2026-2050`, `2051-2075`, and `2076-2100`.
- Keep cross-model ensemble aggregation separate from within-window
  quantiles. A P50 window map is first calculated per model, then aggregated
  across models using the selected ensemble statistic.

The plotting workflow must clearly distinguish three types of quantiles:

- `window P25/P50/P75`: variation across the 25 annual values within one
  future window at one grid cell.
- `ensemble statistic`: variation across GCM outputs after the within-window
  statistic has been calculated for each model.
- `spatial P25/P50/P75`: variation across valid infrastructure grid cells in
  a distribution or time-series figure.

### Main-Manuscript Figures

Generate the following main-manuscript figures:

1. Spatial maps of the ensemble-median within-window P50 RPEI and CAPF values.
   Preserve the combined MV/LV layout with one shared colorbar.
2. Grid-cell distribution comparison figure using violin plots. Use four
   panels: `RPEI-MV`, `RPEI-LV`, `CAPF-MV`, and `CAPF-LV`. The horizontal axis
   contains the three future windows, and color identifies SSP scenario. Each
   violin contains the ensemble-median within-window P50 values of all valid
   infrastructure grid cells. Overlay the spatial P25, P50, and P75 values.
3. Annual time-series figure using four panels: `RPEI-MV`, `RPEI-LV`,
   `CAPF-MV`, and `CAPF-LV`. Plot one line per SSP scenario from 1985 through
   2100. Each line is the spatial P50 of the grid-cell ensemble median. Add a
   shaded spatial P25-P75 band and vertical separators after 2025, 2050, and
   2075.
4. Annual threshold-exceedance figure. Plot infrastructure-length-weighted
   annual exposed ratios by SSP scenario. Use `RPEI >= 0.25` and `CAPF > 1.2`
   as the default screening thresholds.

Grid-cell violin plots and spatial time-series quantiles are unweighted across
valid infrastructure grid cells. Threshold-exceedance ratios remain weighted
by infrastructure length so that they retain the manuscript's existing
interpretation.

### Supplementary Figures

Generate the following supplementary figures:

1. Spatial P25 and P75 maps for RPEI and CAPF using the same MV/LV shared
   colorbar layout as the P50 maps.
2. Three-window slope maps. For each grid cell and SSP scenario, fit a linear
   slope to the 25 annual indicator values within each future window. Report
   `RPEI per year` and `CAPF per year`.
3. Time-distribution heatmaps. Use year on the horizontal axis, indicator-value
   bins on the vertical axis, and the unweighted fraction of valid
   infrastructure grid cells in each bin as color. Facet by SSP scenario and
   asset class.

### Annual Plot Data

Window-summary rasters are insufficient for annual time-series, threshold,
slope, and heatmap plots. Add a plotting-data generation step that evaluates
the fitted nonstationary GEV model for each year from 1985 through 2100 and
derives annual CAPF and RPEI values relative to the SSP-specific historical P50
reference. Store compact annual summary tables for main-manuscript plots and
write annual grid rasters only when required for supplementary slope maps or
time-distribution heatmaps. Avoid writing redundant annual rasters during the
core fitting step.

## Documentation

Add a Chinese Markdown document describing:

- Input data and directory expectations.
- Continuous year assembly.
- Nonstationary GEV equations.
- Historical-reference calculation.
- P25/P50/P75 future-window calculation.
- CAPF and RPEI equations.
- Output naming conventions.
- Reproduction commands.
- Plot definitions, including the difference between within-window, ensemble,
  and spatial quantiles.
- Interpretation limits: outputs are screening indicators, not direct failure
  probabilities or universal engineering safety factors.

## Tests

Extend the existing unit-test suite before modifying implementation code:

- Verify configured inclusive time ranges and half-open Python intervals.
- Verify continuous year assembly combines historical and SSP files without
  gaps.
- Verify missing years raise an error.
- Verify historical-reference return levels use P50 across 1985-2025 annual
  values.
- Verify future-window summaries return P25, P50, and P75.
- Verify RPEI quantiles retain ordinary statistical ordering.
- Verify derived CAPF and RPEI rasters use quantile-specific filenames.
- Verify plotting panel labels and filename discovery support three windows
  and quantile suffixes.
- Verify violin-plot inputs use unweighted valid grid-cell distributions.
- Verify annual spatial time-series summaries return P25, P50, and P75.
- Verify annual threshold ratios are weighted by infrastructure length.
- Verify slope-map inputs use linear slopes across the 25 annual indicator
  values in each future window.

## Out of Scope

- Re-running the full climate calculation in this design phase.
- Changing the nonstationary GEV parameterization.
- Changing the asset-specific design-return-period lookup table.
- Treating P25/P75 as cross-model uncertainty intervals. They summarize
  interannual variation within each 25-year window.
