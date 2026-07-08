@echo off
if not exist ".\revision_nonstationary" mkdir ".\revision_nonstationary"
set PYTHONPATH=%CD%\.deps;%PYTHONPATH%
call "D:\QGIS 3.40.11\bin\python-qgis-ltr.bat" fit_gev_by_model.py --method nonstationary --data-root "D:\QQ\PhD\cmip6_split" --output-root ".\revision_nonstationary" > ".\revision_nonstationary\fit_nonstationary.log" 2>&1
