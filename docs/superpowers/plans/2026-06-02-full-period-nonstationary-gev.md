# Full-Period Nonstationary GEV Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the gap-separated nonstationary GEV workflow with a continuous 1985-2100 workflow, produce SSP-specific 1985-2025 historical references, derive 2026-2050, 2051-2075, and 2076-2100 P25/P50/P75 maps, generate spatial and temporal comparison figures, and document the complete calculation process in Chinese.

**Architecture:** Preserve the existing stationary workflow as a legacy comparison path. Extend the nonstationary path with explicit full-period configuration, strict chronological data assembly, quantile-aware output naming, persisted GEV parameter rasters, quantile-aware indicator derivation, and a separate annual plotting-data generator. Keep full-period results under `revision_full_period_nonstationary/` so existing manuscript outputs remain untouched.

**Tech Stack:** Python 3, NumPy, SciPy, GDAL/QGIS Python, Matplotlib, pandas, `unittest`, LaTeX only for the final manuscript integration checkpoint.

---

## Workspace Note

The current workspace is not a Git repository. Do not initialize Git unless the
user explicitly requests it. Where this plan lists an intended commit message,
record the checkpoint in the implementation summary instead of running
`git commit` while `.git` is absent.

## File Structure

### Modify

- `cmip6/model_config.py`
  - Define full-period source years, historical-reference years, future windows,
    quantiles, labels, and canonical filenames.
- `cmip6/nonstationary_gev.py`
  - Return historical-reference P50 values and future-window P25/P50/P75 values.
  - Expose fitted parameters for persisted parameter rasters.
- `cmip6/fit_gev_by_model.py`
  - Strictly assemble 1985-2100 annual Rx1d data.
  - Write SSP-specific historical-reference, parameter, future-return-level,
    and future-equivalent-return-period rasters.
- `cmip6/indicators.py`
  - Add quantile-label validation and reversed RPEI quantile mapping.
- `cmip6/derive_revision_indicators.py`
  - Derive quantile-specific CAPF and RPEI outputs.
- `cmip6/summarize_model_sensitivity.py`
  - Parse quantile-aware filenames and include quantile in summary keys.
- `cmip6/tests/test_model_config.py`
- `cmip6/tests/test_nonstationary_gev.py`
- `cmip6/tests/test_fit_gev_by_model.py`
- `cmip6/tests/test_revision_indicators.py`
- `cmip6/tests/test_revision_plotting.py`

### Create

- `cmip6/full_period_plot_data.py`
  - Evaluate persisted fitted parameters annually without refitting.
  - Write annual spatial summaries, threshold-ratio tables, slope rasters, and
    heatmap tables.
- `cmip6/plot_full_period_figures.py`
  - Draw full-period spatial maps, violin plots, annual time series,
    threshold-ratio curves, slope maps, and heatmaps.
- `cmip6/tests/test_full_period_plot_data.py`
- `cmip6/tests/test_full_period_plotting.py`
- `cmip6/run_full_period_nonstationary.cmd`
- `cmip6/docs/full_period_nonstationary_gev_calculation.md`

### Update After Full Recalculation

- `PaperShell/Source/paper.tex`
  - Replace old two-window figure references and text only after the new
    P50 figures and summary tables have been generated and visually checked.

### Verify Without Modifying

- `cmip6/plot_revision_model_sensitivity.py`
  - Import reusable map helpers while retaining legacy filename behavior.

---

### Task 1: Define Full-Period Time and Filename Contracts

**Files:**
- Modify: `cmip6/model_config.py`
- Modify: `cmip6/tests/test_model_config.py`

- [ ] **Step 1: Write failing tests for inclusive labels, full-period constants, quantiles, and canonical filenames**

Add imports and tests:

```python
from model_config import (
    FIT_YEARS,
    FUTURE_WINDOWS,
    HISTORICAL_REFERENCE_YEARS,
    HISTORICAL_SOURCE_YEARS,
    QUANTILES,
    SCENARIO_SOURCE_YEARS,
    historical_reference_name,
    inclusive_period_label,
    indicator_result_name,
    parameter_raster_name,
    precipitation_result_name,
    quantile_label,
    return_period_result_name,
)

def test_full_period_configuration_uses_inclusive_1985_to_2100_design(self):
    self.assertEqual(HISTORICAL_SOURCE_YEARS, (1985, 2015))
    self.assertEqual(SCENARIO_SOURCE_YEARS, (2015, 2101))
    self.assertEqual(FIT_YEARS, (1985, 2101))
    self.assertEqual(HISTORICAL_REFERENCE_YEARS, (1985, 2026))
    self.assertEqual(FUTURE_WINDOWS, ((2026, 2051), (2051, 2076), (2076, 2101)))
    self.assertEqual(QUANTILES, (0.25, 0.5, 0.75))

def test_full_period_filenames_use_inclusive_years_and_quantiles(self):
    self.assertEqual(inclusive_period_label(2026, 2051), "2026_2050")
    self.assertEqual(quantile_label(0.25), "p25")
    self.assertEqual(
        historical_reference_name("ssp245", "MODEL"),
        "historical_ref_ssp245_1985_2025_MODEL.tif",
    )
    self.assertEqual(parameter_raster_name("ssp245", "MODEL"), "nonstationary_params_ssp245_MODEL.tif")
    self.assertEqual(
        precipitation_result_name("ssp245", (2026, 2051), 0.5, "MODEL"),
        "ssp245_pre_2026_2050_p50_MODEL.tif",
    )
    self.assertEqual(
        return_period_result_name("ssp245", (2026, 2051), 0.75, "MODEL"),
        "newRT_under_ssp245_2026_2050_p75_MODEL.tif",
    )
    self.assertEqual(
        indicator_result_name("MV", "ssp245", (2026, 2051), 0.25, "MODEL"),
        "MV_under_ssp245_2026_2050_p25_MODEL.tif",
    )
```

- [ ] **Step 2: Run the focused test and verify it fails because the new contract does not exist**

Run:

```powershell
python -m unittest cmip6.tests.test_model_config -v
```

Expected: import failures for `FIT_YEARS`, `FUTURE_WINDOWS`, or naming helpers.

- [ ] **Step 3: Add full-period constants and naming helpers**

Keep existing legacy constants for stationary comparison and add:

```python
LEGACY_SCENARIO_YEARS = {
    "ssp126": ((2030, 2060), (2070, 2100)),
    "ssp245": ((2030, 2060), (2070, 2100)),
    "ssp370": ((2030, 2060), (2070, 2100)),
    "ssp585": ((2030, 2060), (2070, 2100)),
}
SCENARIOS = tuple(LEGACY_SCENARIO_YEARS)
HISTORICAL_SOURCE_YEARS = (1985, 2015)
SCENARIO_SOURCE_YEARS = (2015, 2101)
FIT_YEARS = (1985, 2101)
HISTORICAL_REFERENCE_YEARS = (1985, 2026)
FUTURE_WINDOWS = ((2026, 2051), (2051, 2076), (2076, 2101))
QUANTILES = (0.25, 0.5, 0.75)

# Preserve the existing stationary comparison behavior.
HISTORICAL_YEARS = HISTORICAL_SOURCE_YEARS
SCENARIO_YEARS = LEGACY_SCENARIO_YEARS

def inclusive_period_label(start_year: int, end_year: int) -> str:
    return f"{start_year}_{end_year - 1}"

def quantile_label(quantile: float) -> str:
    labels = {0.25: "p25", 0.5: "p50", 0.75: "p75"}
    try:
        return labels[float(quantile)]
    except KeyError as error:
        raise ValueError(f"Unsupported quantile: {quantile}") from error

def historical_reference_name(scenario: str, model: str) -> str:
    return f"historical_ref_{scenario}_1985_2025_{model}.tif"

def parameter_raster_name(scenario: str, model: str) -> str:
    return f"nonstationary_params_{scenario}_{model}.tif"

def precipitation_result_name(scenario: str, window: tuple[int, int], quantile: float, model: str) -> str:
    return f"{scenario}_pre_{inclusive_period_label(*window)}_{quantile_label(quantile)}_{model}.tif"

def return_period_result_name(scenario: str, window: tuple[int, int], quantile: float, model: str) -> str:
    return f"newRT_under_{scenario}_{inclusive_period_label(*window)}_{quantile_label(quantile)}_{model}.tif"

def indicator_result_name(asset_type: str, scenario: str, window: tuple[int, int], quantile: float, model: str) -> str:
    return f"{asset_type}_under_{scenario}_{inclusive_period_label(*window)}_{quantile_label(quantile)}_{model}.tif"
```

Leave `HISTORICAL_YEARS` and `SCENARIO_YEARS` as aliases for the legacy
stationary path until Task 4 redirects only the nonstationary path.

- [ ] **Step 4: Run the focused test and verify it passes**

Run:

```powershell
python -m unittest cmip6.tests.test_model_config -v
```

Expected: PASS.

- [ ] **Step 5: Record checkpoint**

Intended commit message when Git is available:

```text
feat: define full-period nonstationary time contract
```

---

### Task 2: Enforce Continuous Chronological Rx1d Assembly

**Files:**
- Modify: `cmip6/fit_gev_by_model.py`
- Modify: `cmip6/tests/test_fit_gev_by_model.py`

- [ ] **Step 1: Write failing tests for chronological assembly and missing-year rejection**

Add tests:

```python
def test_list_year_files_requires_every_requested_year_when_strict(self):
    folder = Path(self.tmpdir.name) / "MODEL_Rx1d" / "historical"
    folder.mkdir(parents=True)
    (folder / "rx1d_1985.tif").touch()
    (folder / "rx1d_1987.tif").touch()

    with self.assertRaisesRegex(FileNotFoundError, "Missing years.*1986"):
        fit_gev_by_model.list_year_files(folder, 1985, 1988, require_complete=True)

def test_read_continuous_scenario_rx1d_joins_historical_and_ssp_years_in_order(self):
    calls = []

    def fake_read_model_rx1d(data_root, model, scenario, start_year, end_year, sort_values=True, require_complete=False):
        calls.append((scenario, start_year, end_year, sort_values, require_complete))
        if scenario == "historical":
            return np.array([[[1.0]], [[2.0]]])
        return np.array([[[3.0]], [[4.0]], [[5.0]]])

    with (
        patch.object(fit_gev_by_model, "HISTORICAL_SOURCE_YEARS", (1985, 1987)),
        patch.object(fit_gev_by_model, "SCENARIO_SOURCE_YEARS", (1987, 1990)),
        patch.object(fit_gev_by_model, "read_model_rx1d", side_effect=fake_read_model_rx1d),
    ):
        years, values = fit_gev_by_model.read_continuous_scenario_rx1d(Path("."), "MODEL", "ssp245")

    np.testing.assert_array_equal(years, np.arange(1985.0, 1990.0))
    np.testing.assert_array_equal(values[:, 0, 0], np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    self.assertEqual(calls, [
        ("historical", 1985, 1987, False, True),
        ("ssp245", 1987, 1990, False, True),
    ])
```

- [ ] **Step 2: Run the tests and verify the new helper is missing**

Run:

```powershell
python -m unittest cmip6.tests.test_fit_gev_by_model -v
```

Expected: FAIL because `require_complete` and `read_continuous_scenario_rx1d`
do not exist.

- [ ] **Step 3: Implement strict file listing and continuous assembly**

Update imports from `model_config` and add:

```python
def list_year_files(folder: Path, start_year: int, end_year: int, require_complete: bool = False) -> list[Path]:
    files_by_year = {}
    for path in folder.glob("*.tif"):
        year = parse_year(path)
        if start_year <= year < end_year:
            if year in files_by_year:
                raise ValueError(f"Duplicate Rx1d raster for {year} in {folder}")
            files_by_year[year] = path
    if not files_by_year:
        raise FileNotFoundError(f"No tif files found in {folder} for years [{start_year}, {end_year})")
    if require_complete:
        missing = sorted(set(range(start_year, end_year)) - set(files_by_year))
        if missing:
            raise FileNotFoundError(f"Missing years in {folder}: {missing}")
    return [files_by_year[year] for year in sorted(files_by_year)]

def read_model_rx1d(
    data_root: Path,
    model: str,
    scenario: str,
    start_year: int,
    end_year: int,
    sort_values: bool = True,
    require_complete: bool = False,
) -> np.ndarray:
    folder = rx1d_model_dir(data_root, model) / scenario
    files = list_year_files(folder, start_year, end_year, require_complete=require_complete)
    arrays = [read_raster(path) for path in files]
    data = np.asarray(arrays, dtype=float)
    return np.sort(data, axis=0) if sort_values else data

def read_continuous_scenario_rx1d(data_root: Path, model: str, scenario: str) -> tuple[np.ndarray, np.ndarray]:
    historical = read_model_rx1d(
        data_root, model, "historical", *HISTORICAL_SOURCE_YEARS,
        sort_values=False, require_complete=True,
    )
    scenario_values = read_model_rx1d(
        data_root, model, scenario, *SCENARIO_SOURCE_YEARS,
        sort_values=False, require_complete=True,
    )
    years = np.arange(FIT_YEARS[0], FIT_YEARS[1], dtype=float)
    values = np.concatenate((historical, scenario_values), axis=0)
    if values.shape[0] != years.size:
        raise ValueError(f"Expected {years.size} annual values for {model} {scenario}, got {values.shape[0]}")
    return years, values
```

- [ ] **Step 4: Run focused tests and verify they pass**

Run:

```powershell
python -m unittest cmip6.tests.test_fit_gev_by_model -v
```

Expected: PASS after updating old mocked `read_model_rx1d` signatures to accept
`require_complete`.

- [ ] **Step 5: Record checkpoint**

Intended commit message:

```text
feat: assemble continuous annual rx1d inputs
```

---

### Task 3: Add Historical P50 and Future P25/P50/P75 GEV Summaries

**Files:**
- Modify: `cmip6/nonstationary_gev.py`
- Modify: `cmip6/tests/test_nonstationary_gev.py`

- [ ] **Step 1: Write failing tests for historical P50, future quantiles, and persisted fit parameters**

Add tests:

```python
def test_return_level_quantiles_report_p25_p50_p75_across_years(self):
    fit = NonstationaryGEVFit(
        loc_intercept=0.0,
        loc_slope=1.0,
        log_scale_intercept=0.0,
        log_scale_slope=0.0,
        shape=0.0,
        covariate_mean=2000.0,
        covariate_std=10.0,
    )
    summaries = summarize_return_level_quantiles(
        fit,
        return_periods=np.array([10.0]),
        years=np.array([2000.0, 2010.0, 2020.0, 2030.0, 2040.0]),
    )
    expected = np.percentile(
        [fit.return_level(10.0, year) for year in (2000.0, 2010.0, 2020.0, 2030.0, 2040.0)],
        [25, 50, 75],
    )
    np.testing.assert_allclose(summaries[:, 0], expected)

def test_window_summary_reports_return_level_and_equivalent_period_quantiles(self):
    fit = NonstationaryGEVFit(
        loc_intercept=0.0,
        loc_slope=1.0,
        log_scale_intercept=0.0,
        log_scale_slope=0.0,
        shape=0.0,
        covariate_mean=2000.0,
        covariate_std=10.0,
    )
    summary = summarize_window_change(
        fit,
        return_periods=np.array([10.0]),
        historical_return_levels=np.array([fit.return_level(10.0, 2000.0)]),
        window_covariates=np.array([2010.0, 2020.0, 2030.0, 2040.0, 2050.0]),
    )
    self.assertEqual(summary.future_return_levels.shape, (3, 1))
    self.assertEqual(summary.future_equivalent_return_periods.shape, (3, 1))

def test_parameter_vector_round_trips_fit_values(self):
    fit = NonstationaryGEVFit(
        loc_intercept=10.0,
        loc_slope=1.0,
        log_scale_intercept=2.0,
        log_scale_slope=0.1,
        shape=0.2,
        covariate_mean=2042.5,
        covariate_std=20.0,
    )
    restored = NonstationaryGEVFit.from_parameter_vector(fit.parameter_vector())
    self.assertEqual(restored, fit)
```

- [ ] **Step 2: Run tests and verify failures show missing quantile behavior**

Run:

```powershell
python -m unittest cmip6.tests.test_nonstationary_gev -v
```

Expected: FAIL because `summarize_return_level_quantiles`,
`parameter_vector`, and `from_parameter_vector` do not exist and the existing
window summary is one-dimensional.

- [ ] **Step 3: Implement quantile summaries and fit serialization**

Add:

```python
SUMMARY_QUANTILES = np.array([0.25, 0.5, 0.75], dtype=float)
PERCENTILES = SUMMARY_QUANTILES * 100.0
```

Insert these methods into the existing `NonstationaryGEVFit` dataclass:

```python
    def parameter_vector(self) -> np.ndarray:
        return np.array([
            self.loc_intercept,
            self.loc_slope,
            self.log_scale_intercept,
            self.log_scale_slope,
            self.shape,
            self.covariate_mean,
            self.covariate_std,
        ], dtype=float)

    @classmethod
    def from_parameter_vector(cls, values: Any) -> "NonstationaryGEVFit":
        params = np.asarray(values, dtype=float)
        if params.shape != (7,):
            raise ValueError(f"Expected seven fitted parameters, got {params.shape}")
        return cls(*[float(value) for value in params])

def summarize_return_level_quantiles(fit, return_periods, years) -> np.ndarray:
    annual = np.stack([
        np.asarray(fit.return_level(return_periods, year), dtype=float)
        for year in np.asarray(years, dtype=float)
    ], axis=0)
    return np.nanpercentile(annual, PERCENTILES, axis=0)

def summarize_window_change(
    fit: NonstationaryGEVFit,
    return_periods: np.ndarray,
    historical_return_levels: np.ndarray,
    window_covariates: np.ndarray,
) -> WindowChangeSummary:
    annual_return_levels = []
    annual_equivalent_periods = []
    for covariate in np.asarray(window_covariates, dtype=float):
        annual_return_levels.append(np.asarray(fit.return_level(return_periods, covariate), dtype=float))
        annual_equivalent_periods.append(
            np.asarray(fit.equivalent_return_period(historical_return_levels, covariate), dtype=float)
        )
    return WindowChangeSummary(
        future_return_levels=np.nanpercentile(np.stack(annual_return_levels), PERCENTILES, axis=0),
        future_equivalent_return_periods=np.nanpercentile(np.stack(annual_equivalent_periods), PERCENTILES, axis=0),
    )
```

- [ ] **Step 4: Run tests and verify they pass**

Run:

```powershell
python -m unittest cmip6.tests.test_nonstationary_gev -v
```

Expected: PASS.

- [ ] **Step 5: Record checkpoint**

Intended commit message:

```text
feat: summarize nonstationary gev window quantiles
```

---

### Task 4: Write SSP-Specific Full-Period GEV Outputs

**Files:**
- Modify: `cmip6/fit_gev_by_model.py`
- Modify: `cmip6/tests/test_fit_gev_by_model.py`

- [ ] **Step 1: Write failing tests for output layout and SSP-specific raster filenames**

Add a compact output-layout helper test:

```python
def test_full_period_output_layout_contains_params_reference_and_window_quantiles(self):
    layout = fit_gev_by_model.full_period_output_layout(
        return_period_count=2,
        windows=((2026, 2051),),
        quantiles=(0.25, 0.5, 0.75),
    )
    self.assertEqual(layout["parameters"], slice(0, 7))
    self.assertEqual(layout["historical_reference"], slice(7, 9))
    self.assertEqual(layout[("precipitation", (2026, 2051), 0.25)], slice(9, 11))
    self.assertEqual(layout[("return_period", (2026, 2051), 0.75)], slice(19, 21))
```

Add an integration-style mocked test:

```python
def test_nonstationary_model_writes_ssp_specific_reference_parameters_and_three_quantiles(self):
    written = []
    years = np.arange(1985.0, 2101.0)
    values = np.ones((years.size, 1, 1), dtype=float)
    bands = np.arange(14.0).reshape(14, 1, 1)
    summary = {
        "candidate_cell_count": 1,
        "valid_cell_count": 1,
        "valid_cell_fraction": 1.0,
    }
    with (
        patch.object(fit_gev_by_model, "SCENARIOS", ("ssp245",)),
        patch.object(fit_gev_by_model, "FUTURE_WINDOWS", ((2026, 2051),)),
        patch.object(fit_gev_by_model, "QUANTILES", (0.25, 0.5, 0.75)),
        patch.object(fit_gev_by_model, "RETURN_PERIODS", np.array([10.0])),
        patch.object(fit_gev_by_model, "read_continuous_scenario_rx1d", return_value=(years, values)),
        patch.object(fit_gev_by_model, "apply_pointwise_with_diagnostics", return_value=(bands, summary)),
        patch.object(fit_gev_by_model, "write_raster", side_effect=lambda array, ref, path: written.append(path.name)),
    ):
        fit_gev_by_model.fit_nonstationary_model(Path("."), Path("."), Path("ref.tif"), "MODEL")

    self.assertIn("nonstationary_params_ssp245_MODEL.tif", written)
    self.assertIn("historical_ref_ssp245_1985_2025_MODEL.tif", written)
    self.assertIn("ssp245_pre_2026_2050_p25_MODEL.tif", written)
    self.assertIn("ssp245_pre_2026_2050_p50_MODEL.tif", written)
    self.assertIn("ssp245_pre_2026_2050_p75_MODEL.tif", written)
    self.assertIn("newRT_under_ssp245_2026_2050_p75_MODEL.tif", written)
```

- [ ] **Step 2: Write a failing completeness test for restart-safe output detection**

Add:

```python
def test_full_period_outputs_exist_requires_reference_parameters_and_all_quantiles(self):
    output_dir = Path(self.tmpdir.name)
    expected = [
        "nonstationary_params_ssp245_MODEL.tif",
        "historical_ref_ssp245_1985_2025_MODEL.tif",
        "ssp245_pre_2026_2050_p25_MODEL.tif",
        "ssp245_pre_2026_2050_p50_MODEL.tif",
        "ssp245_pre_2026_2050_p75_MODEL.tif",
        "newRT_under_ssp245_2026_2050_p25_MODEL.tif",
        "newRT_under_ssp245_2026_2050_p50_MODEL.tif",
        "newRT_under_ssp245_2026_2050_p75_MODEL.tif",
    ]
    for name in expected:
        (output_dir / name).touch()
    self.assertTrue(full_period_outputs_exist(output_dir, "MODEL", "ssp245", ((2026, 2051),), (0.25, 0.5, 0.75)))
    (output_dir / "ssp245_pre_2026_2050_p75_MODEL.tif").unlink()
    self.assertFalse(full_period_outputs_exist(output_dir, "MODEL", "ssp245", ((2026, 2051),), (0.25, 0.5, 0.75)))
```

- [ ] **Step 3: Run tests and verify they fail because the full-period writer does not exist**

Run:

```powershell
python -m unittest cmip6.tests.test_fit_gev_by_model -v
```

Expected: FAIL for missing `full_period_output_layout` and old output naming.

- [ ] **Step 4: Implement deterministic output layout**

Add:

```python
def full_period_output_layout(return_period_count: int, windows=FUTURE_WINDOWS, quantiles=QUANTILES):
    offset = 0
    layout = {"parameters": slice(offset, offset + 7)}
    offset += 7
    layout["historical_reference"] = slice(offset, offset + return_period_count)
    offset += return_period_count
    for window in windows:
        for quantile in quantiles:
            layout[("precipitation", window, quantile)] = slice(offset, offset + return_period_count)
            offset += return_period_count
            layout[("return_period", window, quantile)] = slice(offset, offset + return_period_count)
            offset += return_period_count
    layout["band_count"] = offset
    return layout
```

- [ ] **Step 5: Add restart-safe output detection**

Implement:

```python
def full_period_outputs_exist(output_dir, model, scenario, windows=FUTURE_WINDOWS, quantiles=QUANTILES):
    required = [
        output_dir / parameter_raster_name(scenario, model),
        output_dir / historical_reference_name(scenario, model),
    ]
    for window in windows:
        for quantile in quantiles:
            required.append(output_dir / precipitation_result_name(scenario, window, quantile, model))
            required.append(output_dir / return_period_result_name(scenario, window, quantile, model))
    return all(path.exists() for path in required)
```

- [ ] **Step 6: Rewrite per-grid fitting to derive the SSP-specific historical reference from the same fitted model**

Replace the old historical-return-level input with:

```python
def fit_full_period_scenario_point_with_diagnostic(point_data, covariates, historical_years, window_covariates):
    layout = full_period_output_layout(len(RETURN_PERIODS))
    invalid = np.full(layout["band_count"], -1.0)
    diagnostic = diagnose_nonstationary_gev(point_data, covariates)
    if not diagnostic.success or diagnostic.fit is None:
        return NonstationaryPointResult(invalid, diagnostic.status, diagnostic.boundary_hits)

    fit = diagnostic.fit
    output = np.full(layout["band_count"], -1.0)
    output[layout["parameters"]] = fit.parameter_vector()
    historical_quantiles = summarize_return_level_quantiles(fit, RETURN_PERIODS, historical_years)
    historical_reference = historical_quantiles[1]
    output[layout["historical_reference"]] = historical_reference
    for window, years in zip(FUTURE_WINDOWS, window_covariates):
        summary = summarize_window_change(fit, RETURN_PERIODS, historical_reference, years)
        for index, quantile in enumerate(QUANTILES):
            output[layout[("precipitation", window, quantile)]] = summary.future_return_levels[index]
            output[layout[("return_period", window, quantile)]] = summary.future_equivalent_return_periods[index]
    if not np.isfinite(output).all():
        output[~np.isfinite(output)] = -1.0
        return NonstationaryPointResult(output, "nonfinite_output", diagnostic.boundary_hits)
    return NonstationaryPointResult(output, "success", diagnostic.boundary_hits)
```

- [ ] **Step 7: Rewrite only the nonstationary model loop**

Use `SCENARIOS`, `FUTURE_WINDOWS`, `HISTORICAL_REFERENCE_YEARS`,
`historical_reference_name`, `parameter_raster_name`,
`precipitation_result_name`, and `return_period_result_name`. Do not modify
`fit_stationary_model`. Skip an SSP only when
`full_period_outputs_exist(output_dir, model, scenario)`
and its diagnostics CSV both exist. Update `build_arg_parser()` so
`--scenario` choices come from `SCENARIOS`; both stationary and nonstationary
paths retain the same SSP filter interface.

- [ ] **Step 8: Run focused tests and verify they pass**

Run:

```powershell
python -m unittest cmip6.tests.test_fit_gev_by_model -v
```

Expected: PASS.

- [ ] **Step 9: Record checkpoint**

Intended commit message:

```text
feat: write full-period nonstationary gev outputs
```

---

### Task 5: Derive Quantile-Specific RPEI and CAPF Rasters

**Files:**
- Modify: `cmip6/indicators.py`
- Modify: `cmip6/derive_revision_indicators.py`
- Modify: `cmip6/tests/test_revision_indicators.py`

- [ ] **Step 1: Write failing tests for reversed RPEI quantile mapping**

Add:

```python
from indicators import equivalent_return_period_quantile_for_rpei

def test_rpei_quantiles_reverse_equivalent_return_period_quantiles(self):
    self.assertEqual(equivalent_return_period_quantile_for_rpei(0.25), 0.75)
    self.assertEqual(equivalent_return_period_quantile_for_rpei(0.50), 0.50)
    self.assertEqual(equivalent_return_period_quantile_for_rpei(0.75), 0.25)
```

Add a mocked derivation test:

```python
def test_derive_for_model_reads_reversed_rpei_quantiles(self):
    import derive_revision_indicators
    from unittest.mock import patch

    reads = []

    def fake_read_raster(path):
        reads.append(Path(path).name)
        if Path(path).name == "income_group.tif":
            return np.array([[4.0]])
        if Path(path).name in {"MV.tif", "LV.tif"}:
            return np.array([[1.0]])
        return np.ones((9, 1, 1), dtype=float)

    with (
        patch.object(derive_revision_indicators, "SCENARIOS", ("ssp245",)),
        patch.object(derive_revision_indicators, "FUTURE_WINDOWS", ((2026, 2051),)),
        patch.object(derive_revision_indicators, "QUANTILES", (0.25, 0.5, 0.75)),
        patch.object(derive_revision_indicators, "read_raster", side_effect=fake_read_raster),
        patch.object(derive_revision_indicators, "write_raster_like"),
        patch.object(derive_revision_indicators, "apply_asset_indicator", return_value=np.array([[0.5]])),
    ):
        derive_revision_indicators.derive_for_model(Path("."), Path("out"), Path("ref.tif"), "MODEL")

    self.assertIn("newRT_under_ssp245_2026_2050_p75_MODEL.tif", reads)
    self.assertIn("newRT_under_ssp245_2026_2050_p50_MODEL.tif", reads)
    self.assertIn("newRT_under_ssp245_2026_2050_p25_MODEL.tif", reads)
    self.assertIn("ssp245_pre_2026_2050_p25_MODEL.tif", reads)
    self.assertIn("ssp245_pre_2026_2050_p50_MODEL.tif", reads)
    self.assertIn("ssp245_pre_2026_2050_p75_MODEL.tif", reads)
```

- [ ] **Step 2: Run indicator tests and verify they fail**

Run:

```powershell
python -m unittest cmip6.tests.test_revision_indicators -v
```

Expected: FAIL because reverse mapping is missing and derivation still assumes
one raster per period.

- [ ] **Step 3: Add quantile mapping**

Add:

```python
def equivalent_return_period_quantile_for_rpei(quantile: float) -> float:
    mapping = {0.25: 0.75, 0.5: 0.5, 0.75: 0.25}
    try:
        return mapping[float(quantile)]
    except KeyError as error:
        raise ValueError(f"Unsupported RPEI quantile: {quantile}") from error
```

- [ ] **Step 4: Rewrite derivation loops**

Use:

```python
for scenario in SCENARIOS:
    historical_precipitation = read_raster(model_gev_dir / historical_reference_name(scenario, model))
    for window in FUTURE_WINDOWS:
        for quantile in QUANTILES:
            precipitation = read_raster(model_gev_dir / precipitation_result_name(scenario, window, quantile, model))
            rt_quantile = equivalent_return_period_quantile_for_rpei(quantile)
            future_return_period = read_raster(model_gev_dir / return_period_result_name(scenario, window, rt_quantile, model))
            for asset_type in ASSET_TYPES:
                asset_length = read_raster(input_root / f"{asset_type}.tif")
                rpei = apply_asset_indicator(income, asset_type, future_return_period, rpei_from_return_period_bands)
                rpei_output = np.stack((asset_length, rpei))
                capf = apply_asset_indicator(
                    income,
                    asset_type,
                    np.concatenate((precipitation, historical_precipitation), axis=0),
                    lambda bands, income_group, current_asset_type: capf_from_precipitation_bands(
                        bands[: len(RETURN_PERIODS)],
                        bands[len(RETURN_PERIODS) :],
                        income_group,
                        current_asset_type,
                    ),
                )
                write_raster_like(rpei_output, ref_tif, rpei_dir / indicator_result_name(asset_type, scenario, window, quantile, model))
                write_raster_like(capf, ref_tif, capf_dir / indicator_result_name(asset_type, scenario, window, quantile, model))
```

- [ ] **Step 5: Run indicator tests and verify they pass**

Run:

```powershell
python -m unittest cmip6.tests.test_revision_indicators -v
```

Expected: PASS.

- [ ] **Step 6: Record checkpoint**

Intended commit message:

```text
feat: derive quantile-specific infrastructure indicators
```

---

### Task 6: Make Summary Parsing Quantile-Aware

**Files:**
- Modify: `cmip6/summarize_model_sensitivity.py`
- Modify: `cmip6/tests/test_revision_indicators.py`

- [ ] **Step 1: Write failing filename-parser and merge-key tests**

Add:

```python
def test_parse_result_name_tracks_full_period_quantile(self):
    parsed = parse_result_name("MV_under_ssp585_2076_2100_p75_ACCESS-CM2.tif")
    self.assertEqual(parsed.asset_type, "MV")
    self.assertEqual(parsed.scenario, "ssp585")
    self.assertEqual(parsed.period, "2076_2100")
    self.assertEqual(parsed.quantile, "p75")
    self.assertEqual(parsed.run, "ACCESS-CM2")
```

Add a merge test ensuring `p25`, `p50`, and `p75` rows remain separate.

- [ ] **Step 2: Run tests and verify parser failure**

Run:

```powershell
python -m unittest cmip6.tests.test_revision_indicators -v
```

Expected: FAIL because the existing regex accepts digit-only periods and has no
quantile field.

- [ ] **Step 3: Extend parser while retaining legacy filenames**

Use a full-period regex before the legacy regex:

```python
FULL_PERIOD_ASSET_RESULT_RE = re.compile(
    r"^(?P<asset>MV|LV)_under_(?P<scenario>ssp\d+)_(?P<period>\d{4}_\d{4})_(?P<quantile>p25|p50|p75)_(?P<run>[^.]+)\.tif$"
)

@dataclass(frozen=True)
class ResultName:
    asset_type: str
    scenario: str
    period: str
    run: str
    metric: str
    quantile: str = "legacy"
```

Include `quantile` in summary rows and in `merge_rows` key fields.

- [ ] **Step 4: Run tests and verify they pass**

Run:

```powershell
python -m unittest cmip6.tests.test_revision_indicators -v
```

Expected: PASS for both legacy and full-period filenames.

- [ ] **Step 5: Record checkpoint**

Intended commit message:

```text
feat: summarize quantile-aware indicator outputs
```

---

### Task 7: Generate Annual Plot Data from Persisted GEV Parameters

**Files:**
- Create: `cmip6/full_period_plot_data.py`
- Create: `cmip6/tests/test_full_period_plot_data.py`

- [ ] **Step 1: Write failing unit tests for vectorized annual evaluation**

Create tests for:

```python
def test_evaluate_return_levels_matches_scalar_fit(self):
    params = np.array([[[10.0]], [[1.0]], [[math.log(2.0)]], [[0.0]], [[0.0]], [[2000.0]], [[10.0]]])
    levels = evaluate_return_levels(params, np.array([20.0]), 2020.0)
    scalar = NonstationaryGEVFit.from_parameter_vector(params[:, 0, 0]).return_level(20.0, 2020.0)
    np.testing.assert_allclose(levels[:, 0, 0], [scalar])

def test_spatial_summary_uses_unweighted_grid_quantiles_and_weighted_threshold_ratio(self):
    values = np.array([[0.1, 0.3], [0.5, np.nan]])
    lengths = np.array([[1.0, 2.0], [7.0, 100.0]])
    row = summarize_spatial_values(values, lengths, threshold=0.25, comparison="ge")
    self.assertAlmostEqual(row["spatial_p25"], 0.2)
    self.assertAlmostEqual(row["spatial_p50"], 0.3)
    self.assertAlmostEqual(row["spatial_p75"], 0.4)
    self.assertAlmostEqual(row["weighted_exposed_ratio"], 9.0 / 10.0)

def test_capf_threshold_ratio_uses_strict_greater_than(self):
    values = np.array([[1.2, 1.21]])
    lengths = np.array([[3.0, 1.0]])
    row = summarize_spatial_values(values, lengths, threshold=1.2, comparison="gt")
    self.assertAlmostEqual(row["weighted_exposed_ratio"], 1.0 / 4.0)

def test_linear_slope_grid_reports_per_year_change(self):
    years = np.array([2026.0, 2027.0, 2028.0])
    values = np.array([[[1.0]], [[1.2]], [[1.4]]])
    np.testing.assert_allclose(linear_slope_grid(years, values), [[0.2]])

def test_histogram_fractions_sum_to_one_for_valid_cells(self):
    fractions = histogram_fractions(np.array([0.1, 0.2, 0.8, np.nan]), bins=np.array([0.0, 0.5, 1.0]))
    np.testing.assert_allclose(fractions, [2 / 3, 1 / 3])
```

- [ ] **Step 2: Run tests and verify the new module is missing**

Run:

```powershell
python -m unittest cmip6.tests.test_full_period_plot_data -v
```

Expected: FAIL because `full_period_plot_data.py` does not exist.

- [ ] **Step 3: Implement vectorized GEV evaluation helpers**

Implement:

```python
def normalized_covariate(parameter_raster: np.ndarray, year: float) -> np.ndarray:
    return (year - parameter_raster[5]) / parameter_raster[6]

def evaluate_return_levels(parameter_raster: np.ndarray, return_periods: np.ndarray, year: float) -> np.ndarray:
    c = normalized_covariate(parameter_raster, year)
    location = parameter_raster[0] + parameter_raster[1] * c
    scale = np.exp(parameter_raster[2] + parameter_raster[3] * c)
    shape = parameter_raster[4]
    q = (1.0 - 1.0 / np.asarray(return_periods, dtype=float))[:, None, None]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        gumbel = location[None, :, :] - scale[None, :, :] * np.log(-np.log(q))
        shaped = location[None, :, :] + (scale[None, :, :] / shape[None, :, :]) * (
            (-np.log(q)) ** (-shape[None, :, :]) - 1.0
        )
    levels = np.where(np.abs(shape)[None, :, :] < 1e-6, gumbel, shaped)
    invalid = (
        np.any(~np.isfinite(parameter_raster), axis=0)
        | np.all(parameter_raster == -1.0, axis=0)
        | (parameter_raster[6] <= 0.0)
    )
    levels[:, invalid] = np.nan
    return levels

def evaluate_equivalent_return_periods(parameter_raster, historical_reference, year):
    c = normalized_covariate(parameter_raster, year)
    location = parameter_raster[0] + parameter_raster[1] * c
    scale = np.exp(parameter_raster[2] + parameter_raster[3] * c)
    shape = parameter_raster[4]
    y = (historical_reference - location[None, :, :]) / scale[None, :, :]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        gumbel_cdf = np.exp(-np.exp(-y))
        support = 1.0 + shape[None, :, :] * y
        shaped_cdf = np.exp(-(support ** (-1.0 / shape[None, :, :])))
    shaped_cdf = np.where(
        support > 0.0,
        shaped_cdf,
        np.where(shape[None, :, :] > 0.0, 0.0, 1.0),
    )
    cdf = np.where(np.abs(shape)[None, :, :] < 1e-6, gumbel_cdf, shaped_cdf)
    with np.errstate(divide="ignore", invalid="ignore"):
        periods = 1.0 / (1.0 - cdf)
    invalid = (
        np.any(~np.isfinite(parameter_raster), axis=0)
        | np.all(parameter_raster == -1.0, axis=0)
        | (parameter_raster[6] <= 0.0)
    )
    periods[:, invalid] = np.nan
    periods[~np.isfinite(periods)] = np.nan
    return periods

def summarize_spatial_values(values, asset_length, threshold, comparison):
    valid = np.isfinite(values) & np.isfinite(asset_length)
    valid_values = values[valid]
    valid_lengths = asset_length[valid]
    if comparison == "ge":
        exposed = valid_values >= threshold
    elif comparison == "gt":
        exposed = valid_values > threshold
    else:
        raise ValueError(f"Unsupported comparison: {comparison}")
    return {
        "spatial_p25": float(np.percentile(valid_values, 25)),
        "spatial_p50": float(np.percentile(valid_values, 50)),
        "spatial_p75": float(np.percentile(valid_values, 75)),
        "weighted_exposed_ratio": float(np.sum(valid_lengths[exposed]) / np.sum(valid_lengths)),
        "valid_grid_count": int(valid_values.size),
        "valid_asset_length": float(np.sum(valid_lengths)),
    }
```

Match the scalar formulas in `nonstationary_gev.py`, including the Gumbel
limit and invalid-support masking. Treat parameter cells whose complete
seven-band vector is the `-1.0` fill value, cells containing non-finite values,
or cells with non-positive `covariate_std` as invalid and propagate `np.nan`
into annual indicator grids. Do not reject a valid cell merely because one
fitted slope or intercept happens to equal `-1.0`.

- [ ] **Step 4: Implement annual indicator grid derivation**

Use income-group design-band selection and the SSP-specific historical
reference:

```python
def derive_annual_indicator_grids(parameter_raster, historical_reference, income, asset_type, year):
    future_precipitation = evaluate_return_levels(parameter_raster, RETURN_PERIODS, year)
    future_return_periods = evaluate_equivalent_return_periods(parameter_raster, historical_reference, year)
    design_indices = design_band_index_grid(income, asset_type)
    historical_selected = select_bands(historical_reference, design_indices)
    precipitation_selected = select_bands(future_precipitation, design_indices)
    return_period_selected = select_bands(future_return_periods, design_indices)
    return {
        "capf": adaptation_indicator(precipitation_selected, historical_selected),
        "rpei": return_period_erosion_index(return_period_selected, design_return_period_grid(income, asset_type)),
    }
```

- [ ] **Step 5: Implement the CLI streaming workflow**

The CLI must:

```text
--root revision_full_period_nonstationary
--input-root .
--output-dir revision_full_period_nonstationary/plot_data
--supplementary
```

For every SSP, asset class, and year:

1. Evaluate annual grids for every configured model.
2. Aggregate model grids with `np.nanmedian`.
3. Write compact rows to `annual_spatial_summary.csv`. Use
   `threshold=0.25, comparison="ge"` for RPEI and
   `threshold=1.2, comparison="gt"` for CAPF.
4. Write heatmap rows to `annual_distribution_heatmap.csv` when
   `--supplementary` is set.
5. Accumulate 25-year grids only within one window at a time and write slope
   rasters under `results_for_slopes/`.

Do not write 116 annual indicator rasters by default.

- [ ] **Step 6: Run tests and verify they pass**

Run:

```powershell
python -m unittest cmip6.tests.test_full_period_plot_data -v
```

Expected: PASS.

- [ ] **Step 7: Record checkpoint**

Intended commit message:

```text
feat: generate annual full-period plotting data
```

---

### Task 8: Add Full-Period Spatial, Distribution, and Temporal Figures

**Files:**
- Create: `cmip6/plot_full_period_figures.py`
- Create: `cmip6/tests/test_full_period_plotting.py`
- Verify: `cmip6/plot_revision_model_sensitivity.py`
- Modify: `cmip6/tests/test_revision_plotting.py`

- [ ] **Step 1: Write failing tests for full-period result discovery and panel labels**

Create:

```python
def test_full_period_result_path_uses_quantile_suffix(self):
    self.assertEqual(
        result_raster_path(Path("root"), "rpei", "MV", "ssp585", "2076_2100", "p75", "MODEL"),
        Path("root/results_for_rpei/f_normal/MV_under_ssp585_2076_2100_p75_MODEL.tif"),
    )

def test_period_labels_cover_three_future_windows(self):
    self.assertEqual(PERIOD_LABELS, {
        "2026_2050": "2026-2050",
        "2051_2075": "2051-2075",
        "2076_2100": "2076-2100",
    })
```

- [ ] **Step 2: Write failing tests for violin and temporal plotting inputs**

Add tests that verify:

```python
def test_violin_groups_use_all_valid_grid_cells_without_length_weighting(self):
    values = violin_values(np.array([[0.1, 0.2], [0.8, np.nan]]))
    np.testing.assert_allclose(values, [0.1, 0.2, 0.8])

def test_timeseries_reader_keeps_spatial_p25_p50_p75_columns(self):
    rows = [{
        "metric": "rpei",
        "asset_type": "MV",
        "scenario": "ssp245",
        "year": 2026,
        "spatial_p25": 0.1,
        "spatial_p50": 0.2,
        "spatial_p75": 0.3,
        "weighted_exposed_ratio": 0.4,
    }]
    selected = select_annual_series(rows, "rpei", "MV", "ssp245")
    self.assertEqual(selected[0]["spatial_p25"], 0.1)
    self.assertEqual(selected[0]["spatial_p50"], 0.2)
    self.assertEqual(selected[0]["spatial_p75"], 0.3)

def test_threshold_reader_uses_weighted_exposed_ratio(self):
    rows = [{
        "metric": "capf",
        "asset_type": "LV",
        "scenario": "ssp585",
        "year": 2050,
        "spatial_p25": 1.0,
        "spatial_p50": 1.2,
        "spatial_p75": 1.4,
        "weighted_exposed_ratio": 0.65,
    }]
    selected = select_annual_series(rows, "capf", "LV", "ssp585")
    self.assertEqual(selected[0]["weighted_exposed_ratio"], 0.65)
```

- [ ] **Step 3: Run tests and verify failures**

Run:

```powershell
python -m unittest cmip6.tests.test_full_period_plotting -v
```

Expected: FAIL because `plot_full_period_figures.py` does not exist.

- [ ] **Step 4: Extract only reusable legacy plotting primitives**

Keep `plot_revision_model_sensitivity.py` backward compatible. Reuse:

```python
aggregate_model_values
figure_path
imshow_map
map_axes
map_style
metric_values_from_raster
raster_extent
```

Do not force legacy two-window filename parsing to understand the new files.

- [ ] **Step 5: Implement full-period plotting defaults**

In `plot_full_period_figures.py`, define:

```python
DEFAULT_SCENARIOS = ("ssp126", "ssp245", "ssp370", "ssp585")
DEFAULT_PERIODS = ("2026_2050", "2051_2075", "2076_2100")
DEFAULT_QUANTILE = "p50"
PERIOD_LABELS = {
    "2026_2050": "2026-2050",
    "2051_2075": "2051-2075",
    "2076_2100": "2076-2100",
}
```

Implement canonical result discovery for:

```text
<ASSET>_under_<SSP>_<START>_<END>_<QUANTILE>_<MODEL>.tif
```

Use:

```python
RESULT_FILE_RE = re.compile(
    r"^(?P<asset>MV|LV)_under_(?P<scenario>ssp\d+)_(?P<period>\d{4}_\d{4})_(?P<quantile>p25|p50|p75)_(?P<model>.+)\.tif$"
)

def result_raster_path(root, metric, asset_type, scenario, period, quantile, model):
    return (
        Path(root)
        / METRIC_DIRS[metric.lower()]
        / "f_normal"
        / f"{asset_type}_under_{scenario}_{period}_{quantile}_{model}.tif"
    )

def violin_values(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array[np.isfinite(array)]

def select_annual_series(rows, metric: str, asset_type: str, scenario: str):
    return sorted(
        (
            row for row in rows
            if row["metric"] == metric
            and row["asset_type"] == asset_type
            and row["scenario"] == scenario
        ),
        key=lambda row: int(row["year"]),
    )
```

- [ ] **Step 6: Implement shared-colorbar spatial map figures**

Generate one figure per metric, SSP, and within-window quantile:

```text
RPEI_ssp245_p50.pdf
CAPF_ssp245_p50.pdf
RPEI_ssp245_p25.pdf
RPEI_ssp245_p75.pdf
CAPF_ssp245_p25.pdf
CAPF_ssp245_p75.pdf
```

Each figure uses:

```text
2 asset rows (MV, LV) x 3 future-window columns
one shared horizontal colorbar
```

Main-manuscript selection defaults to P50. P25 and P75 maps are supplementary.

- [ ] **Step 7: Implement violin, annual time-series, threshold, slope, and heatmap figures**

Generate:

```text
grid_cell_distribution_violin.pdf
annual_indicator_timeseries.pdf
annual_threshold_exceedance.pdf
supplementary/RPEI_slope_ssp245.pdf
supplementary/CAPF_slope_ssp245.pdf
supplementary/RPEI_heatmap.pdf
supplementary/CAPF_heatmap.pdf
```

Follow the approved definitions:

- Violin samples: unweighted valid grid-cell ensemble-median within-window P50
  values.
- Violin overlay: spatial P25/P50/P75.
- Annual line: spatial P50.
- Annual band: spatial P25-P75.
- Threshold line: infrastructure-length-weighted exposed ratio.
- Slope maps: linear slope across annual indicator grids within each 25-year
  window.
- Heatmaps: unweighted grid-cell fractions by year and value bin.

- [ ] **Step 8: Add CLI switches**

Support:

```text
--root
--plot-data-dir
--output-dir
--format pdf|jpeg|png|svg
--also-jpeg
--supplementary
```

- [ ] **Step 9: Run plotting tests**

Run:

```powershell
python -m unittest cmip6.tests.test_revision_plotting cmip6.tests.test_full_period_plotting -v
```

Expected: PASS.

- [ ] **Step 10: Record checkpoint**

Intended commit message:

```text
feat: add full-period spatial and temporal figures
```

---

### Task 9: Add Reproduction Pipeline and Chinese Calculation Document

**Files:**
- Create: `cmip6/run_full_period_nonstationary.cmd`
- Create: `cmip6/docs/full_period_nonstationary_gev_calculation.md`

- [ ] **Step 1: Add a non-destructive reproduction script**

Create:

```bat
@echo off
setlocal
set OUTPUT_ROOT=.\revision_full_period_nonstationary
if not exist "%OUTPUT_ROOT%" mkdir "%OUTPUT_ROOT%"
set PYTHONPATH=%CD%\.deps;%PYTHONPATH%

call "D:\QGIS 3.40.11\bin\python-qgis-ltr.bat" fit_gev_by_model.py ^
  --method nonstationary ^
  --data-root "D:\QQ\PhD\cmip6_split" ^
  --output-root "%OUTPUT_ROOT%" > "%OUTPUT_ROOT%\fit_nonstationary.log" 2>&1
if errorlevel 1 exit /b 1

call "D:\QGIS 3.40.11\bin\python-qgis-ltr.bat" derive_revision_indicators.py ^
  --output-root "%OUTPUT_ROOT%"
if errorlevel 1 exit /b 1

call "D:\QGIS 3.40.11\bin\python-qgis-ltr.bat" summarize_model_sensitivity.py ^
  --root "%OUTPUT_ROOT%" ^
  --output "%OUTPUT_ROOT%\tables\model_sensitivity_global_summary.csv"
if errorlevel 1 exit /b 1

call "D:\QGIS 3.40.11\bin\python-qgis-ltr.bat" full_period_plot_data.py ^
  --root "%OUTPUT_ROOT%" ^
  --input-root "." ^
  --supplementary
if errorlevel 1 exit /b 1

call "D:\QGIS 3.40.11\bin\python-qgis-ltr.bat" plot_full_period_figures.py ^
  --root "%OUTPUT_ROOT%" ^
  --plot-data-dir "%OUTPUT_ROOT%\plot_data" ^
  --output-dir "%OUTPUT_ROOT%\figures_manuscript" ^
  --supplementary ^
  --also-jpeg
```

This creates a new output tree and does not overwrite
`revision_nonstationary/`.

- [ ] **Step 2: Write the Chinese calculation document**

Include these sections:

```text
# 1985-2100 连续年份非平稳 GEV 计算说明
## 1. 目标与适用范围
## 2. 输入数据目录与年份拼接
## 3. 非平稳 GEV 参数化与最大似然估计
## 4. 1985-2025 历史参考值
## 5. 三个未来 25 年窗口与 P25/P50/P75
## 6. CAPF 与 RPEI 计算公式
## 7. RPEI 分位数反向映射
## 8. 空间图、网格分布图与时间变化图
## 9. 输出目录和文件命名
## 10. 复现命令
## 11. 结果解释边界
```

Explicitly state:

```text
P25/P50/P75 地图首先表达一个网格点在 25 个年度之间的年际变化。
跨 GCM 集合统计在此之后单独计算。
小提琴图和时间序列阴影中的 P25/P75 表达有效基础设施网格之间的空间差异。
RPEI 和 CAPF 是筛查指标，不是设备失效概率，也不是通用工程安全系数。
```

- [ ] **Step 3: Run a documentation and CLI smoke check**

Run:

```powershell
python cmip6\fit_gev_by_model.py --help
python cmip6\derive_revision_indicators.py --help
python cmip6\full_period_plot_data.py --help
python cmip6\plot_full_period_figures.py --help
```

Expected: all commands print usage and exit 0.

- [ ] **Step 4: Record checkpoint**

Intended commit message:

```text
docs: add full-period nonstationary gev workflow
```

---

### Task 10: Run the Complete Automated Verification Suite

**Files:**
- Verify: `cmip6/tests/*.py`

- [ ] **Step 1: Compile Python modules**

Run:

```powershell
python -m py_compile `
  cmip6\model_config.py `
  cmip6\nonstationary_gev.py `
  cmip6\fit_gev_by_model.py `
  cmip6\indicators.py `
  cmip6\derive_revision_indicators.py `
  cmip6\summarize_model_sensitivity.py `
  cmip6\full_period_plot_data.py `
  cmip6\plot_revision_model_sensitivity.py `
  cmip6\plot_full_period_figures.py
```

Expected: exit 0 with no output.

- [ ] **Step 2: Run all unit tests**

Run:

```powershell
python -m unittest discover -s cmip6\tests -p "test_*.py" -v
```

Expected: all tests PASS.

- [ ] **Step 3: Run a tiny synthetic end-to-end fixture**

Use a temporary directory containing small one-cell annual arrays or patched
raster reads. Execute:

```text
continuous input assembly
-> one-cell full-period GEV fitting
-> SSP-specific historical reference
-> P25/P50/P75 future rasters
-> quantile-specific RPEI/CAPF
-> annual summary CSV
-> figure generation
```

Expected: one output exists for every configured quantile and future window,
and the generated PDFs are non-empty.

- [ ] **Step 4: Record verification results**

Document:

```text
Python compilation result
Unit-test count and result
Synthetic fixture result
Any warnings that remain
```

---

### Task 11: Run the Full Climate Calculation

**Files:**
- Execute: `cmip6/run_full_period_nonstationary.cmd`
- Inspect: `cmip6/revision_full_period_nonstationary/`

- [ ] **Step 1: Confirm source data availability before expensive execution**

Verify that every configured model contains:

```text
historical: 1985-2014
ssp126: 2015-2100
ssp245: 2015-2100
ssp370: 2015-2100
ssp585: 2015-2100
```

The strict assembler must stop with an explicit missing-year list if any raster
is absent.

- [ ] **Step 2: Execute the new pipeline**

Run:

```powershell
cd E:\整理2025\codex\全球淹水\cmip6
.\run_full_period_nonstationary.cmd
```

Expected: `revision_full_period_nonstationary/` is created without changing
legacy output roots.

- [ ] **Step 3: Inspect diagnostics and output counts**

Confirm:

```text
4 SSP-specific parameter rasters per GCM
4 SSP-specific historical-reference rasters per GCM
3 windows x 3 quantiles x 2 GEV output types x 4 SSPs per GCM
3 windows x 3 quantiles x 2 metrics x 2 asset classes x 4 SSPs per GCM
annual_spatial_summary.csv
annual_distribution_heatmap.csv
slope rasters
PDF and JPEG figure previews
```

- [ ] **Step 4: Render figure previews and visually inspect**

Check:

```text
map labels match inclusive years
shared colorbars render once per MV/LV figure
P25/P50/P75 ordering is plausible
violin distributions are not blank
annual curves run from 1985 through 2100
threshold curves use length-weighted ratios
slope maps and heatmaps are legible
```

---

### Task 12: Update the Manuscript After Verified Recalculation

**Files:**
- Modify: `PaperShell/Source/paper.tex`
- Copy selected verified figures into: `PaperShell/Source/fig/`
- Verify: `PaperShell/Source/paper.pdf`

- [ ] **Step 1: Select main-text figures**

Use:

```text
ensemble-median P50 RPEI maps
ensemble-median P50 CAPF maps
grid-cell violin comparison
annual indicator time series
annual threshold-exceedance curves
```

Move P25/P75 maps, slope maps, and heatmaps to supplementary figures.

- [ ] **Step 2: Update manuscript period text**

Replace old two-window wording with:

```text
1985-2025 historical reference period
2026-2050, 2051-2075, and 2076-2100 future windows
```

Explain that P25/P50/P75 maps summarize annual variation within each 25-year
window and that SSP-specific historical references are evaluated from the same
full-period nonstationary fit.

- [ ] **Step 3: Recompile twice**

Run:

```powershell
cd E:\整理2025\codex\全球淹水\PaperShell\Source
pdflatex -interaction=nonstopmode paper.tex
pdflatex -interaction=nonstopmode paper.tex
```

Expected: `paper.pdf` is generated without undefined references or citations.

- [ ] **Step 4: Render and inspect PDF**

Run:

```powershell
pdftoppm -png -r 120 paper.pdf ..\..\tmp\pdfs_full_period\paper_page
```

Expected: no clipped labels, blank panels, duplicated colorbars, or excessive
float-page whitespace.

---

## Final Verification Checklist

- [ ] Full-period fitting uses exactly 1985-2100 inclusive.
- [ ] Historical reference uses 1985-2025 P50 from the same SSP-specific fit.
- [ ] Future windows are exactly 2026-2050, 2051-2075, and 2076-2100.
- [ ] P25/P50/P75 maps represent within-window annual variation.
- [ ] RPEI quantiles use reverse equivalent-return-period mapping.
- [ ] Spatial violin and annual-band quantiles are documented as grid-cell
  distributions.
- [ ] Annual threshold curves remain infrastructure-length weighted.
- [ ] Existing `revision_nonstationary/` results remain untouched.
- [ ] Chinese calculation documentation matches implementation and output
  filenames.
- [ ] Unit tests, synthetic fixture, figure previews, and PDF rendering are
  checked before completion is claimed.
