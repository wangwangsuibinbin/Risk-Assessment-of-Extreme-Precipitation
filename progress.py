from __future__ import annotations

from collections.abc import Iterable
from typing import TypeVar

from local_deps import add_project_deps


T = TypeVar("T")


def iter_progress(iterable: Iterable[T]) -> Iterable[T]:
    add_project_deps()
    try:
        from tqdm import tqdm

        return tqdm(iterable)
    except ImportError:
        return iterable
