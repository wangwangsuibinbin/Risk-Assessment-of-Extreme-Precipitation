from __future__ import annotations

import sys
from pathlib import Path


def add_project_deps() -> None:
    deps_path = Path(__file__).resolve().parent / ".deps"
    if deps_path.exists():
        deps = str(deps_path)
        if deps not in sys.path:
            sys.path.insert(0, deps)
