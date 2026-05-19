from __future__ import annotations

from pathlib import Path

import numpy as np


def read_raster(path: Path | str) -> np.ndarray:
    path = Path(path)
    try:
        import rasterio

        with rasterio.open(path) as dataset:
            data = dataset.read()
        if data.shape[0] == 1:
            return np.asarray(data[0], dtype=float)
        return np.asarray(data, dtype=float)
    except Exception:
        import basefunc

        return np.asarray(basefunc.getRaster(str(path)), dtype=float)


def write_raster_like(array: np.ndarray, ref_tif: Path | str, output_path: Path | str) -> None:
    ref_tif = Path(ref_tif)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = np.asarray(array, dtype=np.float32)
    if data.ndim == 2:
        write_data = data.reshape(1, data.shape[0], data.shape[1])
    elif data.ndim == 3:
        write_data = data
    else:
        raise ValueError(f"Raster array must be 2D or 3D, got shape {data.shape}")

    try:
        import rasterio

        with rasterio.open(ref_tif) as reference:
            profile = reference.profile.copy()
        profile.update(
            driver="GTiff",
            count=write_data.shape[0],
            height=write_data.shape[1],
            width=write_data.shape[2],
            dtype="float32",
        )
        with rasterio.open(output_path, "w", **profile) as dataset:
            dataset.write(write_data)
    except Exception:
        import basefunc

        basefunc.array2Raster(array, str(ref_tif), str(output_path))
