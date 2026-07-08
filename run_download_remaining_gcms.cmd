@echo off
setlocal
set PYTHONDONTWRITEBYTECODE=1
python -u download_nex_gddp_cmip6.py ^
  --data-root "D:\QQ\PhD\cmip6_split" ^
  --model MPI-ESM1-2-HR ^
  --model MRI-ESM2-0 ^
  --model NorESM2-MM ^
  --workers 3
