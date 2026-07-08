@echo off
setlocal
set OUTPUT_ROOT=.\revision_full_period_nonstationary
if not exist "%OUTPUT_ROOT%" mkdir "%OUTPUT_ROOT%"
set PYTHONDONTWRITEBYTECODE=1
set PYTHONPATH=%CD%\.deps;%PYTHONPATH%

call "D:\QGIS 3.40.11\bin\python-qgis-ltr.bat" prepare_full_period_rx1d.py ^
  --data-root "D:\QQ\PhD\cmip6_split" > "%OUTPUT_ROOT%\prepare_rx1d.log" 2>&1
if errorlevel 1 exit /b 1

call "D:\QGIS 3.40.11\bin\python-qgis-ltr.bat" prepare_full_period_rx1d.py ^
  --data-root "D:\QQ\PhD\cmip6_split" ^
  --check-only > "%OUTPUT_ROOT%\verify_rx1d.log" 2>&1
if errorlevel 1 exit /b 1

call "D:\QGIS 3.40.11\bin\python-qgis-ltr.bat" fit_gev_by_model.py ^
  --method nonstationary ^
  --workers 8 ^
  --data-root "D:\QQ\PhD\cmip6_split" ^
  --output-root "." > "%OUTPUT_ROOT%\fit_nonstationary.log" 2>&1
if errorlevel 1 exit /b 1

call "D:\QGIS 3.40.11\bin\python-qgis-ltr.bat" derive_revision_indicators.py ^
  --output-root "."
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
