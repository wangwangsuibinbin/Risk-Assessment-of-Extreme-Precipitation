# Nonstationary GEV Design

## Goal

Add an optional nonstationary GEV workflow that changes the current discrete period comparison into a continuous year-covariate comparison while preserving the existing stationary workflow as the default baseline.

## Design

The first implementation uses normalized calendar year as the covariate:

```text
mu(c) = beta0 + beta1 c
log(sigma(c)) = alpha0 + alpha1 c
xi = xi0
```

where `c` is the normalized year. The model keeps the shape parameter constant because per-grid samples are short and a time-varying shape parameter would be unstable.

The historical design return levels remain the stationary historical GEV outputs already consumed by downstream code. For each scenario, the nonstationary model is fit from historical annual Rx1d plus future annual Rx1d for that scenario. For each manuscript window, annual return levels and equivalent return periods are computed and summarized by the median:

```text
future_level_T,W = median(z_T(t), t in W)
future_equivalent_return_period_T,W = median(T_equiv,T(t), t in W)
```

This keeps the output contract compatible with `derive_revision_indicators.py`: `historical_<model>.tif`, `<scenario>pre<period>_<model>.tif`, and `newRT_under_<scenario>_<period>_<model>.tif`.

## Scope

In scope:
- Add reusable nonstationary GEV formula and fitting code.
- Add unit tests for return-level, equivalent-return-period, and window-summary behavior.
- Add `--method stationary|nonstationary` to `fit_gev_by_model.py`.
- Keep `stationary` as the default.

Out of scope for this pass:
- Global mean temperature covariates.
- Lifecycle exceedance probability.
- More GCMs or data download.
- Manuscript text edits.

## Validation

Unit tests must pass for:
- GEV return-level formula.
- Future equivalent return periods shortening when the location parameter increases.
- Window summaries using medians across annual nonstationary outputs.
- CLI/helper behavior preserving existing stationary defaults.
