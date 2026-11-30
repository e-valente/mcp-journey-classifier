"""Synthetic contract tests; no research evidence or real data scoring."""

import pytest


def enough_fixture():
    from copy import deepcopy

    from test_v2 import fixture

    rows, manifest = fixture()
    extra = []
    for row in rows:
        if row["candidate_session_id"].startswith("train-"):
            item = deepcopy(row)
            item["candidate_session_id"] += "-copy"
            item["event_id"] += "-copy"
            extra.append(item)
    rows.extend(extra)
    manifest["splits"]["train"]["session_ids"].extend(["train-0-copy", "train-1-copy"])
    return rows, manifest


def test_train_only_freeze_serializes_scaler_and_real_logistic_scores():
    from copy import deepcopy

    import numpy as np

    from mcp_journeys.shapelet_experiment import freeze_shapelet_experiment

    rows, manifest = enough_fixture()
    frozen = freeze_shapelet_experiment(rows, manifest)
    assert frozen["status"] == "frozen"
    assert frozen["selected_C"] == 0.1
    assert frozen["encoder_state"]["representation"] == "raw"
    assert frozen["encoder_state"]["include_time"] is True
    assert frozen["scaler_state"]["n_samples_seen"] == 4
    assert not any(
        n.startswith(("domain:", "role:", "behavior:")) for n in frozen["channel_names"]
    )
    assert set(frozen["models"]) == {"0.1", "1.0", "10.0"}
    for model in frozen["models"].values():
        for pred in model["validation_predictions"]:
            x = (np.array(pred["distances"]) - frozen["scaler_state"]["mean"]) / frozen[
                "scaler_state"
            ]["scale"]
            assert pred["score"] == pytest.approx(
                x @ model["coef"] + model["intercept"]
            )
            assert pred["prediction"] == int(pred["score"] > 0)
    altered = deepcopy(rows)
    for row in altered:
        if row["candidate_session_id"].startswith("test"):
            row["tool_name"] = "holdout-only"
    assert freeze_shapelet_experiment(altered, manifest) == frozen


def test_restore_has_no_fit_or_discovery_and_ignores_validation_changes(monkeypatch):
    import json
    from copy import deepcopy

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from mcp_journeys import shapelets
    from mcp_journeys.semantic_features import SemanticEventEncoder
    from mcp_journeys.shapelet_experiment import (
        evaluate_shapelet_selection,
        freeze_shapelet_experiment,
    )

    rows, manifest = enough_fixture()
    frozen = json.loads(json.dumps(freeze_shapelet_experiment(rows, manifest)))

    def forbidden(*args, **kwargs):
        raise AssertionError("Refit/rediscovery forbidden")

    monkeypatch.setattr(LogisticRegression, "fit", forbidden)
    monkeypatch.setattr(StandardScaler, "fit", forbidden)
    monkeypatch.setattr(SemanticEventEncoder, "fit", forbidden)
    monkeypatch.setattr(shapelets, "discover_shapelets", forbidden)
    report = evaluate_shapelet_selection(frozen, rows, manifest)
    assert report["status"] == "completed_observational_evaluation"
    assert report["test_evaluated"] is True
    assert report["metrics"]["n"] == 2
    assert report["selected_C"] == frozen["selected_C"]
    altered = deepcopy(rows)
    for row in altered:
        if row["candidate_session_id"].startswith("validation"):
            row["tool_name"] = "changed-validation"
    assert evaluate_shapelet_selection(frozen, altered, manifest) == report


def test_resealed_invalid_training_and_model_evidence_fails_before_test(monkeypatch):
    from copy import deepcopy

    from mcp_journeys.shapelet_experiment import (
        evaluate_shapelet_selection,
        freeze_shapelet_experiment,
    )
    from mcp_journeys.v2 import _digest

    rows, manifest = enough_fixture()
    frozen = freeze_shapelet_experiment(rows, manifest)

    def corrupt_owner(s):
        s["discovery"]["candidates"][0]["source_session_id"] = "test-0"

    def corrupt_array(s):
        s["discovery"]["candidates"][0]["array"][0][0] += 0.3

    def corrupt_scaler(s):
        s["scaler_state"]["mean"][0] += 1

    def corrupt_coefficient(s):
        s["models"]["0.1"]["coef"].append(0)

    def corrupt_metadata(s):
        s["models"]["10.0"]["classifier"]["solver"] = "liblinear"

    def corrupt_predictions(s):
        s["models"]["1.0"]["validation_predictions"][0]["score"] += 1

    for corrupt in (
        corrupt_owner,
        corrupt_array,
        corrupt_scaler,
        corrupt_coefficient,
        corrupt_metadata,
        corrupt_predictions,
    ):
        state = deepcopy(frozen)
        corrupt(state)
        state.pop("state_sha256")
        state["state_sha256"] = _digest(state)
        with pytest.raises(ValueError):
            evaluate_shapelet_selection(state, rows, manifest)


def test_fit_uses_only_train_and_computes_each_feature_partition_once(monkeypatch):
    from mcp_journeys import shapelets
    from mcp_journeys.semantic_features import SemanticEventEncoder
    from mcp_journeys.shapelet_experiment import freeze_shapelet_experiment

    rows, manifest = enough_fixture()
    original_fit = SemanticEventEncoder.fit
    seen = []

    def fit(self, examples):
        seen.extend(r["session_id"] for r in examples)
        return original_fit(self, examples)

    monkeypatch.setattr(SemanticEventEncoder, "fit", fit)
    original_features = shapelets.shapelet_features
    batches = []

    def features(encoded, selected):
        batches.append(len(encoded))
        return original_features(encoded, selected)

    monkeypatch.setattr(shapelets, "shapelet_features", features)
    frozen = freeze_shapelet_experiment(rows, manifest)
    assert sorted(seen) == frozen["training_prefix_session_ids"]
    assert batches == [4, frozen["coverage"]["validation"]["eligible_sessions"]]
    assert (
        frozen["models"]["0.1"]["classifier"]["feature_contract"]
        == "raw_train_shapelet_distance; TRAIN StandardScaler; unit_channel_weights"
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "schema_bool",
        "missing_coef",
        "bad_criterion",
        "bad_rank",
        "bad_class",
        "bad_scale",
        "bad_convergence",
        "bad_selected_C",
        "training_membership",
    ],
)
def test_resealed_structural_tampering_is_value_error(mutation):
    from copy import deepcopy

    from mcp_journeys.shapelet_experiment import (
        evaluate_shapelet_selection,
        freeze_shapelet_experiment,
    )
    from mcp_journeys.v2 import _digest

    rows, manifest = enough_fixture()
    state = deepcopy(freeze_shapelet_experiment(rows, manifest))
    if mutation == "schema_bool":
        state["schema_version"] = True
    elif mutation == "missing_coef":
        state["models"]["0.1"].pop("coef")
    elif mutation == "bad_criterion":
        state["selection_criterion"]["primary_metric"] = "precision"
    elif mutation == "bad_rank":
        state["discovery"]["selected"] = state["discovery"]["selected"][::-1]
    elif mutation == "bad_class":
        state["models"]["0.1"]["classes"] = [1, 0]
    elif mutation == "bad_scale":
        state["scaler_state"]["scale"][0] = 0
    elif mutation == "bad_convergence":
        state["models"]["0.1"]["convergence"]["converged"] = False
    elif mutation == "bad_selected_C":
        state["selected_C"] = 1.0
    else:
        state["training_session_ids"].pop()
    state.pop("state_sha256")
    state["state_sha256"] = _digest(state)
    with pytest.raises(ValueError):
        evaluate_shapelet_selection(state, rows, manifest)


@pytest.mark.parametrize(
    "field", ["config", "models", "discovery", "coverage", "scaler_state"]
)
def test_missing_required_state_fields_fail_closed(field):
    from mcp_journeys.shapelet_experiment import (
        evaluate_shapelet_selection,
        freeze_shapelet_experiment,
    )
    from mcp_journeys.v2 import _digest

    rows, manifest = enough_fixture()
    frozen = freeze_shapelet_experiment(rows, manifest)
    frozen.pop(field)
    frozen.pop("state_sha256")
    frozen["state_sha256"] = _digest(frozen)
    with pytest.raises(ValueError):
        evaluate_shapelet_selection(frozen, rows, manifest)


@pytest.mark.parametrize(
    "mutation", ["reason", "selected_C", "models", "partial_config"]
)
def test_unavailable_state_does_not_bypass_validation(mutation):
    from test_v2 import fixture

    from mcp_journeys.shapelet_experiment import (
        evaluate_shapelet_selection,
        freeze_shapelet_experiment,
    )
    from mcp_journeys.v2 import _digest

    rows, manifest = fixture()
    state = freeze_shapelet_experiment(rows, manifest)
    if mutation == "reason":
        state["reason"] = "validation_requires_both_classes"
    elif mutation == "selected_C":
        state["selected_C"] = 1.0
    elif mutation == "models":
        state["models"] = {"1.0": {}}
    else:
        state["config"].pop("m")
    state.pop("state_sha256")
    state["state_sha256"] = _digest(state)
    with pytest.raises(ValueError):
        evaluate_shapelet_selection(state, rows, manifest)


@pytest.mark.parametrize("eligible", [0, 1])
def test_test_missing_classes_preserves_truthful_scores_and_unavailable_metrics(
    eligible,
):
    from mcp_journeys.shapelet_experiment import (
        evaluate_shapelet_selection,
        freeze_shapelet_experiment,
    )

    rows, manifest = enough_fixture()
    frozen = freeze_shapelet_experiment(rows, manifest)
    for sid in ("test-0", "test-1"):
        if sid == "test-0" and eligible:
            continue
        matching = [r for r in rows if r["candidate_session_id"] == sid]
        keep = {r["event_id"] for r in matching[:2]}
        rows = [
            r for r in rows if r["candidate_session_id"] != sid or r["event_id"] in keep
        ]
    report = evaluate_shapelet_selection(frozen, rows, manifest)
    assert report["status"] == "unavailable"
    assert report["test_evaluated"] is True
    assert len(report["predictions"]) == eligible
    assert report["metrics"]["status"] == "unavailable"
    assert report["metrics"]["n"] == eligible
    assert "average_precision" not in report["metrics"]
    assert "roc_auc" not in report["metrics"]


def test_constant_features_scale_one_and_zero_iteration_convergence_restores():
    from mcp_journeys.shapelet_experiment import (
        evaluate_shapelet_selection,
        freeze_shapelet_experiment,
    )

    rows, manifest = enough_fixture()
    for row in rows:
        if row["tool_name"] != "submitOrder":
            row["tool_name"] = "same"
    frozen = freeze_shapelet_experiment(rows, manifest)
    assert all(v == 0 for v in frozen["scaler_state"]["var"])
    assert all(v == 1 for v in frozen["scaler_state"]["scale"])
    report = evaluate_shapelet_selection(frozen, rows, manifest)
    assert all(r["score"] == 0 and r["prediction"] == 0 for r in report["predictions"])


def test_nonconvergence_fails_without_retry(monkeypatch):
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    from mcp_journeys.shapelet_experiment import freeze_shapelet_experiment

    rows, manifest = enough_fixture()
    calls = []

    def fail(self, X, y):
        calls.append(self.C)
        warnings.warn("Synthetic nonconvergence", ConvergenceWarning)

    monkeypatch.setattr(LogisticRegression, "fit", fail)
    with pytest.raises(ValueError, match="did not converge"):
        freeze_shapelet_experiment(rows, manifest)
    assert calls == [0.1]


def test_validation_needs_both_classes_before_any_fit(monkeypatch):
    from mcp_journeys.semantic_features import SemanticEventEncoder
    from mcp_journeys.shapelet_experiment import (
        evaluate_shapelet_selection,
        freeze_shapelet_experiment,
    )

    rows, manifest = enough_fixture()
    for row in rows:
        if (
            row["candidate_session_id"] == "validation-1"
            and row["tool_name"] == "submitOrder"
        ):
            row["request_outcome"] = "error"

    def forbidden(*args, **kwargs):
        raise AssertionError("Fit forbidden for unavailable validation")

    monkeypatch.setattr(SemanticEventEncoder, "fit", forbidden)
    frozen = freeze_shapelet_experiment(rows, manifest)
    assert frozen["status"] == "unavailable"
    assert frozen["reason"] == "validation_requires_both_classes"
    assert (
        evaluate_shapelet_selection(frozen, rows, manifest)["test_evaluated"] is False
    )


@pytest.mark.parametrize("partition", ["train", "validation"])
def test_resealed_coverage_tamper_rejected(partition):
    from mcp_journeys.shapelet_experiment import (
        evaluate_shapelet_selection,
        freeze_shapelet_experiment,
    )
    from mcp_journeys.v2 import _digest

    rows, manifest = enough_fixture()
    frozen = freeze_shapelet_experiment(rows, manifest)
    frozen["coverage"][partition]["eligible_sessions"] += 1
    frozen.pop("state_sha256")
    frozen["state_sha256"] = _digest(frozen)
    with pytest.raises(ValueError, match="coverage"):
        evaluate_shapelet_selection(frozen, rows, manifest)


def test_unavailable_restores_without_test_scoring():
    from test_v2 import fixture

    from mcp_journeys.shapelet_experiment import (
        evaluate_shapelet_selection,
        freeze_shapelet_experiment,
    )

    rows, manifest = fixture()
    frozen = freeze_shapelet_experiment(rows, manifest)
    report = evaluate_shapelet_selection(frozen, rows, manifest)
    assert report["status"] == "unavailable"
    assert report["test_evaluated"] is False
    assert report["automatic_promotion"] is False
    assert report["predictions"] == []


def test_configuration_is_strict_and_insufficient_train_is_sealed():
    from test_v2 import fixture

    from mcp_journeys.shapelet_experiment import freeze_shapelet_experiment
    from mcp_journeys.v2 import _digest

    rows, manifest = fixture()
    result = freeze_shapelet_experiment(rows, manifest)
    assert result["status"] == "unavailable"
    assert result["reason"] == "training_requires_two_sessions_per_class"
    assert result["selected_C"] is None
    assert result["test_evaluated"] is False
    assert result["state_sha256"] == _digest(
        {k: v for k, v in result.items() if k != "state_sha256"}
    )
    for config in (
        {"oops": 1},
        {"m": True},
        {"checkpoint": 2},
        {"candidate_cap": 33},
        {"per_class": 0},
        {"C_grid": [True]},
        {"C_grid": [1, 1.0]},
        {"C_grid": [float("nan")]},
    ):
        with pytest.raises(ValueError):
            freeze_shapelet_experiment(rows, manifest, config)
