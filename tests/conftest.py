import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.load_data import load_config


@pytest.fixture
def config():
    return load_config()
