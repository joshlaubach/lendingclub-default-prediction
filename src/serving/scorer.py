"""Score one application record from a JSON artifact. numpy and the standard library only.

The API image ships neither pandas nor scikit-learn, so nothing here may import them.

Sign convention. WOE is ln(good / bad), so a riskier value has a lower WOE and the
fitted coefficients on the log-odds of default are typically negative. A feature's
contribution is `coef * (woe - reference_woe)`, where the reference is the training-mean
WOE. A positive contribution raises the log-odds of default relative to the average
applicant; a negative one lowers it. `contributions` sorts the largest risk-increasing
contribution first, which is the order reason codes need. Contributions are on the raw
model logit, before any calibration.
"""

from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_left
from pathlib import Path

import numpy as np

ARTIFACT_NAME = "artifact.json"
MANIFEST_NAME = "manifest.json"
SCHEMA_VERSION = "1"
OTHER_BIN = "__OTHER__"
CALIBRATION_METHODS = ("none", "intercept_shift", "platt")


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_manifest(out_dir: str | Path, contents: dict[str, bytes] | None = None) -> None:
    """Raise ValueError if any file listed in manifest.json is missing or has a different SHA-256.

    `contents` maps file names to bytes the caller already read, so those files are hashed
    from the same bytes the caller will use instead of being read a second time.
    """
    out_dir = Path(out_dir)
    contents = contents or {}
    manifest = json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not files:
        raise ValueError("manifest lists no files")
    for name, expected in files.items():
        path = out_dir / name
        if name not in contents and not path.is_file():
            raise ValueError(f"file listed in manifest is missing: {name}")
        actual = hashlib.sha256(contents[name]).hexdigest() if name in contents else sha256_file(path)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")


def _to_float(value) -> float:
    """Edge values are floats, with the strings "-inf" and "inf" for the open ends."""
    return float(value)


def _is_missing(value) -> bool:
    if value is None:
        return True
    return isinstance(value, float) and math.isnan(value)


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


class ArtifactScorer:
    """Scores a raw record (a dict of column to value) from an exported LR artifact."""

    def __init__(self, artifact: dict):
        if artifact.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {artifact.get('schema_version')!r}")
        method = artifact["calibration"].get("method")
        if method not in CALIBRATION_METHODS:
            raise ValueError(f"unknown calibration method {method!r}")
        self.artifact = artifact
        self.features = artifact["features"]
        self.intercept = float(artifact["intercept"])
        self.calibration = artifact["calibration"]
        self._coef = np.array([f["coefficient"] for f in self.features], dtype=float)
        self._edges = {
            f["name"]: [_to_float(e) for e in f["edges"]]
            for f in self.features if f["type"] == "numeric"
        }

    @classmethod
    def from_dir(cls, path: str | Path, verify: bool = True) -> "ArtifactScorer":
        path = Path(path)
        data = (path / ARTIFACT_NAME).read_bytes()
        if verify:
            verify_manifest(path, contents={ARTIFACT_NAME: data})
            if ARTIFACT_NAME not in json.loads((path / MANIFEST_NAME).read_text(encoding="utf-8"))["files"]:
                raise ValueError(f"manifest does not list {ARTIFACT_NAME}")
        return cls(json.loads(data.decode("utf-8")))

    def _numeric_woe(self, feature: dict, value) -> float:
        if _is_missing(value):
            return feature["missing_woe"]
        x = float(value)
        if math.isnan(x):
            return feature["missing_woe"]
        edges = self._edges[feature["name"]]
        # Bins are (e[i], e[i+1]]; the first also includes its lower edge, as with
        # pd.cut(include_lowest=True). bisect_left gives the i+1 with e[i] < x <= e[i+1].
        pos = bisect_left(edges, x)
        if pos >= len(edges) or (pos == 0 and x < edges[0]):
            return feature["missing_woe"]
        idx = max(pos - 1, 0)
        return feature["bin_woe"][idx]

    @staticmethod
    def _categorical_woe(feature: dict, value) -> float:
        if _is_missing(value):
            return feature["missing_woe"]
        bin_name = feature["category_to_bin"].get(str(value), OTHER_BIN)
        return feature["bin_woe"].get(bin_name, feature["other_woe"])

    def _feature_woe(self, feature: dict, record: dict) -> float:
        value = record.get(feature["name"])
        if feature["type"] == "numeric":
            return self._numeric_woe(feature, value)
        return self._categorical_woe(feature, value)

    def woe_vector(self, record: dict) -> list[float]:
        """WOE per feature, in artifact feature order (the model's coefficient order)."""
        return [float(self._feature_woe(f, record)) for f in self.features]

    def logit(self, record: dict) -> float:
        """Raw model log-odds of default, before calibration."""
        return self.intercept + float(np.dot(self._coef, self.woe_vector(record)))

    def predict_pd(self, record: dict) -> float:
        """Calibrated probability of default."""
        z = self.logit(record)
        cal = self.calibration
        if cal["method"] == "intercept_shift":
            z = z + cal["shift"]
        elif cal["method"] == "platt":
            z = cal["slope"] * z + cal["intercept"]
        return _sigmoid(z)

    def contributions(self, record: dict) -> list[dict]:
        """Per-feature contribution to the log-odds of default versus the reference applicant.

        contribution = coefficient * (woe - reference_woe). Largest risk-increasing first.
        """
        rows = []
        for f in self.features:
            woe = float(self._feature_woe(f, record))
            rows.append({
                "feature": f["name"],
                "value": record.get(f["name"]),
                "woe": woe,
                "contribution": f["coefficient"] * (woe - f["reference_woe"]),
            })
        return sorted(rows, key=lambda r: r["contribution"], reverse=True)
