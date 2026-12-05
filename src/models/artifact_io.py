"""One pickle save/load pair shared by the model modules (ENG-06).

Pickles are for notebook-side results only. Serving never unpickles; it reads the JSON
artifacts written by `src.serving.export`.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any


def save_pickle(obj: Any, path: str | Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: str | Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)
