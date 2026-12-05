import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from src.features.woe_binning import fit_woe, transform
from src.models.calibration import apply_calibration
from src.serving.export import export_lr_artifact, verify_manifest, write_artifact
from src.serving.scorer import ArtifactScorer

CONFIG = {"woe": {"n_initial_bins": 10, "min_bin_population_pct": 0.05, "iv_drop_threshold": -np.inf}}
DTYPES = {"income": "numeric", "dti": "numeric", "purpose": "categorical"}
PURPOSES = ["car", "house", "debt", "wedding", "rare_a", "rare_b"]


def make_data(n, seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "income": rng.lognormal(11, 0.5, n),
        "dti": rng.uniform(0, 40, n),
        "purpose": rng.choice(PURPOSES, n, p=[0.3, 0.25, 0.3, 0.1, 0.03, 0.02]),
    })
    df.loc[rng.random(n) < 0.1, "income"] = np.nan
    df.loc[rng.random(n) < 0.05, "purpose"] = np.nan
    logit = (-2.0 + 0.06 * df["dti"] - 0.5 * np.log(df["income"].fillna(60000) / 60000)
             + 0.8 * df["purpose"].isin(["debt", "wedding"]))
    df["target"] = rng.binomial(1, expit(logit))
    return df


@pytest.fixture(scope="module")
def fitted():
    train = make_data(8000, 0)
    woe_map, _ = fit_woe(train, CONFIG, DTYPES)
    X = transform(train, woe_map)
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000).fit(X, train["target"])
    return {"train": train, "woe_map": woe_map, "X": X, "model": model, "cols": list(X.columns)}


def build_artifact(fitted, calibration):
    return export_lr_artifact(
        fitted["woe_map"], fitted["model"], fitted["cols"],
        reference_woe=fitted["X"].mean().to_dict(), calibration=calibration, metadata={"model_version": "t"},
    )


def held_out_with_edge_cases(fitted):
    base = make_data(500, 1)
    edges = np.asarray(fitted["woe_map"]["numeric"]["income"]["edges"])
    finite = edges[np.isfinite(edges)]
    special = pd.DataFrame({
        "income": [finite[0] - 1e6, finite[-1] + 1e6, *finite, np.nan, np.nan, 5.0],
        "dti": [10.0] * (len(finite) + 5),
        "purpose": ["car", "debt", *["house"] * len(finite), "NEVER_SEEN", np.nan, None],
    })
    special = special.iloc[: len(special)]
    dti_edges = np.asarray(fitted["woe_map"]["numeric"]["dti"]["edges"])
    dti_special = pd.DataFrame({
        "income": [50000.0] * len(dti_edges[np.isfinite(dti_edges)]),
        "dti": dti_edges[np.isfinite(dti_edges)],
        "purpose": ["car"] * len(dti_edges[np.isfinite(dti_edges)]),
    })
    return pd.concat([base.drop(columns="target"), special, dti_special], ignore_index=True)


def score_with_scorer(scorer, df):
    records = df.to_dict("records")
    return np.array([scorer.predict_pd(r) for r in records]), records


def test_scorer_matches_sklearn_to_1e_9_with_no_calibration(fitted, tmp_path):
    held = held_out_with_edge_cases(fitted)
    expected = fitted["model"].predict_proba(transform(held, fitted["woe_map"])[fitted["cols"]])[:, 1]
    artifact = build_artifact(fitted, {"method": "none"})
    write_artifact(artifact, tmp_path, metadata={})
    scorer = ArtifactScorer.from_dir(tmp_path)

    got, _ = score_with_scorer(scorer, held)

    assert np.abs(got - expected).max() < 1e-9


def test_woe_vector_matches_transform_on_edges_missing_and_unseen_values(fitted):
    held = held_out_with_edge_cases(fitted)
    expected = transform(held, fitted["woe_map"])[fitted["cols"]].to_numpy()
    scorer = ArtifactScorer(build_artifact(fitted, {"method": "none"}))
    # Column order in the artifact follows the model, which follows transform's order.
    got = np.array([scorer.woe_vector(r) for r in held.to_dict("records")])
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_values_exactly_on_edges_land_in_the_right_closed_bin(fitted):
    info = fitted["woe_map"]["numeric"]["income"]
    scorer = ArtifactScorer(build_artifact(fitted, {"method": "none"}))
    feature = next(f for f in scorer.features if f["name"] == "income")
    finite = [e for e in info["edges"] if np.isfinite(e)]
    for i, edge in enumerate(finite):
        assert scorer._numeric_woe(feature, float(edge)) == feature["bin_woe"][i]
        assert scorer._numeric_woe(feature, float(np.nextafter(edge, np.inf))) == feature["bin_woe"][i + 1]


def test_missing_none_and_absent_keys_all_score_as_missing(fitted):
    scorer = ArtifactScorer(build_artifact(fitted, {"method": "none"}))
    feature = next(f for f in scorer.features if f["name"] == "income")
    for record in ({"income": None}, {"income": float("nan")}, {}):
        assert scorer._feature_woe(feature, record) == feature["missing_woe"]


def test_unseen_category_gets_other_woe_and_missing_category_gets_missing_woe(fitted):
    scorer = ArtifactScorer(build_artifact(fitted, {"method": "none"}))
    feature = next(f for f in scorer.features if f["name"] == "purpose")
    assert scorer._feature_woe(feature, {"purpose": "NEVER_SEEN"}) == feature["other_woe"]
    assert scorer._feature_woe(feature, {"purpose": None}) == feature["missing_woe"]


def test_intercept_shift_calibration_is_applied_to_the_logit(fitted):
    held = held_out_with_edge_cases(fitted)
    params = {"method": "intercept_shift", "shift": 0.4}
    scorer = ArtifactScorer(build_artifact(fitted, params))
    got, _ = score_with_scorer(scorer, held)
    raw = fitted["model"].decision_function(transform(held, fitted["woe_map"])[fitted["cols"]])
    np.testing.assert_allclose(got, apply_calibration(raw, params), atol=1e-9)


def test_platt_calibration_is_applied_to_the_logit(fitted):
    held = held_out_with_edge_cases(fitted)
    params = {"method": "platt", "slope": 1.3, "intercept": -0.2}
    scorer = ArtifactScorer(build_artifact(fitted, params))
    got, _ = score_with_scorer(scorer, held)
    raw = fitted["model"].decision_function(transform(held, fitted["woe_map"])[fitted["cols"]])
    np.testing.assert_allclose(got, apply_calibration(raw, params), atol=1e-9)


def test_artifact_is_strict_json_with_explicit_infinities(fitted):
    artifact = build_artifact(fitted, {"method": "none"})
    text = json.dumps(artifact, allow_nan=False)
    numeric = next(f for f in json.loads(text)["features"] if f["type"] == "numeric")
    assert numeric["edges"][0] == "-inf" and numeric["edges"][-1] == "inf"


def test_contributions_give_the_riskier_value_the_larger_risk_contribution(fitted):
    scorer = ArtifactScorer(build_artifact(fitted, {"method": "none"}))
    safe = {"income": 90000.0, "dti": 2.0, "purpose": "car"}
    risky = {"income": 90000.0, "dti": 38.0, "purpose": "car"}

    def dti_contribution(record):
        return next(c for c in scorer.contributions(record) if c["feature"] == "dti")["contribution"]

    # WOE is ln(good/bad) and the coefficient is negative, yet high DTI (riskier) must
    # produce a positive, larger contribution to the log-odds of default.
    dti_coef = next(f for f in scorer.features if f["name"] == "dti")["coefficient"]
    assert dti_coef < 0
    assert dti_contribution(risky) > 0 > dti_contribution(safe)


def test_contributions_are_sorted_largest_risk_increase_first_and_sum_to_the_logit_gap(fitted):
    scorer = ArtifactScorer(build_artifact(fitted, {"method": "none"}))
    record = {"income": 20000.0, "dti": 35.0, "purpose": "debt"}
    contribs = scorer.contributions(record)
    values = [c["contribution"] for c in contribs]
    assert values == sorted(values, reverse=True)
    reference_logit = scorer.intercept + sum(f["coefficient"] * f["reference_woe"] for f in scorer.features)
    assert sum(values) == pytest.approx(scorer.logit(record) - reference_logit)
    assert {"feature", "value", "woe", "contribution"} <= set(contribs[0])


def test_tampered_artifact_fails_manifest_verification(fitted, tmp_path):
    write_artifact(build_artifact(fitted, {"method": "none"}), tmp_path, metadata={})
    verify_manifest(tmp_path)
    path = tmp_path / "artifact.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"intercept"', '"intercept" ', 1), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        verify_manifest(tmp_path)
    with pytest.raises(ValueError):
        ArtifactScorer.from_dir(tmp_path)
    assert isinstance(ArtifactScorer.from_dir(tmp_path, verify=False), ArtifactScorer)


def test_missing_artifact_file_fails_manifest_verification(fitted, tmp_path):
    write_artifact(build_artifact(fitted, {"method": "none"}), tmp_path, metadata={})
    (tmp_path / "artifact.json").unlink()
    with pytest.raises(ValueError, match="missing"):
        verify_manifest(tmp_path)


def test_manifest_records_hash_timestamp_and_metadata(fitted, tmp_path):
    manifest = write_artifact(
        build_artifact(fitted, {"method": "none"}), tmp_path, metadata={"git_sha": "abc", "data_hash": "d"}
    )
    on_disk = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == manifest
    assert len(manifest["files"]["artifact.json"]) == 64
    assert manifest["created_utc"].endswith("+00:00")
    assert manifest["metadata"]["git_sha"] == "abc"


def test_export_rejects_unknown_calibration_and_unmapped_features(fitted):
    with pytest.raises(ValueError):
        build_artifact(fitted, {"method": "isotonic"})
    with pytest.raises(KeyError):
        export_lr_artifact(
            fitted["woe_map"], fitted["model"], ["x_woe", "y_woe", "z_woe"],
            reference_woe={}, calibration={"method": "none"}, metadata={},
        )
    with pytest.raises(ValueError):
        export_lr_artifact(
            fitted["woe_map"], fitted["model"], ["a", "b", "c"],
            reference_woe={}, calibration={"method": "none"}, metadata={},
        )
    with pytest.raises(ValueError):
        export_lr_artifact(
            fitted["woe_map"], fitted["model"], fitted["cols"][:2],
            reference_woe={}, calibration={"method": "none"}, metadata={},
        )


def test_scorer_rejects_unsupported_schema_and_calibration(fitted):
    artifact = build_artifact(fitted, {"method": "none"})
    with pytest.raises(ValueError):
        ArtifactScorer({**artifact, "schema_version": "99"})
    with pytest.raises(ValueError):
        ArtifactScorer({**artifact, "calibration": {"method": "isotonic"}})


def test_scorer_module_imports_only_numpy_and_the_standard_library():
    import ast
    import sys
    from pathlib import Path

    source = Path(sys.modules[ArtifactScorer.__module__].__file__).read_text(encoding="utf-8")
    roots = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots - {"numpy"} <= set(sys.stdlib_module_names)
    assert "numpy" in roots


def test_sigmoid_is_stable_for_extreme_logits(fitted):
    scorer = ArtifactScorer(build_artifact(fitted, {"method": "platt", "slope": 1.0, "intercept": -1000.0}))
    p = scorer.predict_pd({"income": 1.0, "dti": 1.0, "purpose": "car"})
    assert 0.0 <= p < 1e-300 or math.isclose(p, 0.0, abs_tol=1e-300)


def test_from_dir_reads_artifact_bytes_once_and_parses_the_verified_bytes(fitted, tmp_path, monkeypatch):
    from pathlib import Path

    write_artifact(build_artifact(fitted, {"method": "none"}), tmp_path, metadata={})
    reads = []
    real_bytes, real_text = Path.read_bytes, Path.read_text

    def spy_bytes(self):
        reads.append(self.name)
        return real_bytes(self)

    def spy_text(self, *args, **kwargs):
        reads.append(self.name)
        return real_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", spy_bytes)
    monkeypatch.setattr(Path, "read_text", spy_text)

    ArtifactScorer.from_dir(tmp_path)

    assert reads.count("artifact.json") == 1


def test_from_dir_refuses_a_manifest_that_does_not_cover_the_artifact(fitted, tmp_path):
    import json

    write_artifact(build_artifact(fitted, {"method": "none"}), tmp_path, metadata={})
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"] = {"other.txt": "0" * 64}
    (tmp_path / "other.txt").write_text("x", encoding="utf-8")
    manifest["files"]["other.txt"] = __import__("hashlib").sha256(b"x").hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="artifact.json"):
        ArtifactScorer.from_dir(tmp_path)
