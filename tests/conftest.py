"""Self-contained pytest fixtures using only repository-local examples/inputs."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
# Only add SRC_DIR when spinor_simplify is not already installed (avoids shadowing an installed wheel)
if importlib.util.find_spec("spinor_simplify") is None and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

EXAMPLES_INPUTS = REPO_ROOT / "examples" / "inputs"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def example_inputs() -> Path:
    return EXAMPLES_INPUTS


@pytest.fixture(scope="session")
def optional_full_list2() -> Path | None:
    env_path = os.environ.get("SPINOR_FULL_LIST2_PATH")
    if env_path and Path(env_path).is_file():
        return Path(env_path)
    return None
