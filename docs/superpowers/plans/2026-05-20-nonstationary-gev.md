# Nonstationary GEV Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an optional nonstationary GEV pathway that summarizes continuous annual climate-change effects into the existing mid-century and late-century output files.

**Architecture:** Add a focused `nonstationary_gev.py` module for formulas, fitting, and window summaries. Wire it into `fit_gev_by_model.py` behind a `--method` argument while keeping the stationary pathway unchanged and default.

**Tech Stack:** Python, NumPy, SciPy optimize, unittest.

---

### Task 1: Formula Tests

**Files:**
- Create: `tests/test_nonstationary_gev.py`
- Create: `nonstationary_gev.py`

- [ ] Write failing tests for GEV return levels, equivalent return periods, and window summaries.
- [ ] Run `python tests/test_nonstationary_gev.py` and verify failure is due to missing module/API.
- [ ] Implement minimal formula and summary code.
- [ ] Run `python tests/test_nonstationary_gev.py` and verify pass.

### Task 2: Fitting Helper

**Files:**
- Modify: `nonstationary_gev.py`
- Modify: `tests/test_nonstationary_gev.py`

- [ ] Add tests for covariate normalization and invalid samples.
- [ ] Run focused tests and verify failure.
- [ ] Implement SciPy MLE fitting helper with bounded shape and log-scale parameters.
- [ ] Run focused tests and verify pass.

### Task 3: Pipeline Integration

**Files:**
- Modify: `fit_gev_by_model.py`
- Create/modify: `tests/test_fit_gev_by_model.py`

- [ ] Add tests for method selection defaults and future-year range discovery.
- [ ] Run focused tests and verify failure.
- [ ] Add `--method stationary|nonstationary`, preserve the current default, and route nonstationary output through the same filenames consumed downstream.
- [ ] Run focused tests and verify pass.

### Task 4: Verification

**Files:**
- Existing unit tests under `tests/`

- [ ] Run all unit tests with `python -m unittest discover tests -v`.
- [ ] Review changed files and confirm no unrelated data/notebook edits were made.
