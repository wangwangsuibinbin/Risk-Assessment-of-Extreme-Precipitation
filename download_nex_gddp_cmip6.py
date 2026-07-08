from __future__ import annotations

import argparse
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from model_config import HISTORICAL_SOURCE_YEARS, MODELS, SCENARIOS, SCENARIO_SOURCE_YEARS
from prepare_full_period_rx1d import nc_source_path, required_year_ranges


BASE_URL = "https://nex-gddp-cmip6.s3.amazonaws.com/NEX-GDDP-CMIP6"
CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class DownloadItem:
    model: str
    scenario: str
    year: int
    url: str
    path: Path


def remote_url(model: str, scenario: str, year: int) -> str:
    filename = f"pr_day_{model}_{scenario}_r1i1p1f1_gn_{year}.nc"
    return f"{BASE_URL}/{model}/{scenario}/r1i1p1f1/pr/{filename}"


def iter_download_items(
    data_root: Path,
    models: Iterable[str],
    scenarios: Iterable[str] = SCENARIOS,
) -> list[DownloadItem]:
    scenario_set = set(scenarios)
    ranges = required_year_ranges(tuple(s for s in SCENARIOS if s in scenario_set))
    if "historical" not in scenario_set:
        ranges = tuple(item for item in ranges if item[0] != "historical")
    items: list[DownloadItem] = []
    for model in models:
        for scenario, start_year, end_year in ranges:
            for year in range(start_year, end_year):
                items.append(
                    DownloadItem(
                        model=model,
                        scenario=scenario,
                        year=year,
                        url=remote_url(model, scenario, year),
                        path=nc_source_path(data_root, model, scenario, year),
                    )
                )
    return items


def remote_size(url: str, timeout: int) -> int | None:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        length = response.headers.get("Content-Length")
    return int(length) if length is not None else None


def should_skip(path: Path, url: str, timeout: int, validate_size: bool) -> tuple[bool, int | None]:
    if not path.exists():
        return False, remote_size(url, timeout) if validate_size else None
    if not validate_size:
        return True, None
    size = remote_size(url, timeout)
    return path.stat().st_size == size, size


def _open_with_resume(url: str, start_byte: int, timeout: int):
    headers = {}
    if start_byte:
        headers["Range"] = f"bytes={start_byte}-"
    request = urllib.request.Request(url, headers=headers)
    response = urllib.request.urlopen(request, timeout=timeout)
    if start_byte and response.status != 206:
        response.close()
        request = urllib.request.Request(url)
        response = urllib.request.urlopen(request, timeout=timeout)
        return response, 0
    return response, start_byte


def download_one(
    item: DownloadItem,
    timeout: int,
    retries: int,
    validate_size: bool,
) -> str:
    item.path.parent.mkdir(parents=True, exist_ok=True)
    skip, expected_size = should_skip(item.path, item.url, timeout, validate_size)
    if skip:
        return f"SKIP {item.path}"

    part_path = item.path.with_suffix(item.path.suffix + ".part")
    for attempt in range(1, retries + 2):
        try:
            start_byte = part_path.stat().st_size if part_path.exists() else 0
            response, resumed_from = _open_with_resume(item.url, start_byte, timeout)
            with response:
                mode = "ab" if resumed_from else "wb"
                with part_path.open(mode) as output:
                    while True:
                        chunk = response.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        output.write(chunk)
            if expected_size is None and validate_size:
                expected_size = remote_size(item.url, timeout)
            if expected_size is not None and part_path.stat().st_size != expected_size:
                raise IOError(
                    f"size mismatch for {part_path}: got {part_path.stat().st_size}, expected {expected_size}"
                )
            os.replace(part_path, item.path)
            return f"DONE {item.path}"
        except (urllib.error.URLError, TimeoutError, OSError, IOError) as error:
            if attempt > retries:
                raise RuntimeError(f"FAILED {item.url}: {error}") from error
            time.sleep(min(30, 2 * attempt))
    raise RuntimeError(f"FAILED {item.url}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download annual NEX-GDDP-CMIP6 precipitation NetCDF files.")
    parser.add_argument("--data-root", type=Path, default=Path("D:/QQ/PhD/cmip6_split"))
    parser.add_argument("--model", choices=MODELS, action="append", help="Model to download. Repeat for multiple models.")
    parser.add_argument(
        "--scenario",
        choices=("historical", *SCENARIOS),
        action="append",
        help="Scenario to download. Repeat for multiple scenarios. Defaults to historical and all SSPs.",
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--no-validate-size", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    models = tuple(args.model) if args.model else MODELS
    scenarios = tuple(args.scenario) if args.scenario else ("historical", *SCENARIOS)
    items = iter_download_items(args.data_root, models, scenarios)
    print(f"planned_files={len(items)}")
    if args.dry_run:
        for item in items[:20]:
            print(item.url, "->", item.path)
        if len(items) > 20:
            print(f"... {len(items) - 20} more files")
        return

    validate_size = not args.no_validate_size
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [
            executor.submit(download_one, item, args.timeout, args.retries, validate_size)
            for item in items
        ]
        for future in as_completed(futures):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
