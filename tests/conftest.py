import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from reliability import config as C  # noqa: E402
from reliability import data  # noqa: E402

needs_data = pytest.mark.skipif(not C.RAW_CSV.exists(), reason="run scripts/download_data.py first")


@pytest.fixture(scope="session")
def df():
    if not C.RAW_CSV.exists():
        pytest.skip("run scripts/download_data.py first")
    d, _ = data.load_clean(save=False)
    return d


@pytest.fixture(scope="session")
def raw():
    if not C.RAW_CSV.exists():
        pytest.skip("run scripts/download_data.py first")
    return data.load_raw()
