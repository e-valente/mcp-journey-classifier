"""Synthetic-only vertical qualification of frozen controlled comparisons."""

import json
from copy import deepcopy

import pytest
from test_shapelet_experiment import enough_fixture


def test_transition_vertical_freeze_roundtrip_and_paired_thresholds():
    from mcp_journeys.comparison_models import evaluate_comparison, freeze_comparison

    events, manifest = enough_fixture()
    state = freeze_comparison(events, manifest, "transitions", False)
    assert state["status"] == "frozen"
    assert state["test_evaluated"] is False
    assert state["selected_C"] is None
    assert state["transition_state"]["alpha"] == 1
    restored = json.loads(json.dumps(state, allow_nan=False))
    report = evaluate_comparison(restored, events, manifest)
    assert report["test_evaluated"] is True
    assert report["metrics_zero"]["n"] == 2
    assert report["state_sha256"] == state["state_sha256"]
    assert [p["score"] for p in report["predictions_zero"]] == [
        p["score"] for p in report["predictions_tuned"]
    ]
    for row in report["predictions_tuned"]:
        assert row["prediction"] == int(
            row["score"] > state["threshold_selection"]["threshold"]
        )
    assert restored == state


@pytest.mark.parametrize(
    "family,include_time",
    [
        ("shapelet_logistic", True),
        ("shapelet_logistic", False),
        ("v1_margin", True),
        ("v1_margin", False),
    ],
)
def test_raw_family_roundtrip_uses_declared_encoder(family, include_time):
    from mcp_journeys.comparison_models import evaluate_comparison, freeze_comparison

    events, manifest = enough_fixture()
    state = freeze_comparison(events, manifest, family, include_time)
    assert state["encoder_state"]["include_time"] is include_time
    assert state["encoder_state"]["representation"] == "raw"
    if family == "shapelet_logistic":
        assert state["discovery"]["m"] == 3
        expected = max(
            state["models"].values(),
            key=lambda m: (
                m["validation_metrics"]["average_precision"],
                m["validation_metrics"]["balanced_accuracy"],
                -m["C"],
            ),
        )
        assert state["selected_C"] == expected["C"]
        assert state["scaler_state"]["n_samples_seen"] == 4
    else:
        assert set(state["references"]) == {"0", "1"}
    report = evaluate_comparison(json.loads(json.dumps(state)), events, manifest)
    assert report["metrics_zero"]["average_precision"] == 1.0
    assert len(report["predictions_zero"]) == 2


@pytest.mark.parametrize("include_time", [True, False])
def test_count_logistic_uses_shared_count_state(include_time):
    from mcp_journeys.comparison_features import transform_count_features
    from mcp_journeys.comparison_models import evaluate_comparison, freeze_comparison
    from mcp_journeys.evaluation import build_examples
    from mcp_journeys.v2 import _digest

    events, manifest = enough_fixture()
    state = freeze_comparison(events, manifest, "count_logistic", include_time)
    assert state["count_feature_state"]["include_time"] is include_time
    assert "encoder_state" not in state
    train = build_examples(
        [
            r
            for r in events
            if r["candidate_session_id"] in manifest["splits"]["train"]["session_ids"]
        ],
        5,
    )[0]
    assert state["training_features_digest"] == _digest(
        transform_count_features(state["count_feature_state"], train).tolist()
    )
    assert evaluate_comparison(json.loads(json.dumps(state)), events, manifest)[
        "test_evaluated"
    ]


@pytest.mark.parametrize(
    "family,include_time",
    [
        ("shapelet_logistic", True),
        ("shapelet_logistic", False),
        ("count_logistic", True),
        ("count_logistic", False),
        ("v1_margin", True),
        ("v1_margin", False),
        ("transitions", False),
    ],
)
def test_freeze_never_reads_test_predictors_or_labels_and_restore_never_fits(
    family, include_time, monkeypatch
):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from mcp_journeys import comparison_features, comparison_models, shapelets, v2
    from mcp_journeys.features import EventEncoder
    from mcp_journeys.semantic_features import SemanticEventEncoder

    events, manifest = enough_fixture()
    state = comparison_models.freeze_comparison(events, manifest, family, include_time)
    before = json.dumps(state, sort_keys=True)
    altered = deepcopy(events)
    for event in altered:
        if event["candidate_session_id"].startswith("test"):
            event["tool_name"] = "unseen-test-tool"
    assert (
        comparison_models.freeze_comparison(altered, manifest, family, include_time)
        == state
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Refit, discovery or model/threshold selection on restore")

    for cls in (LogisticRegression, StandardScaler, SemanticEventEncoder, EventEncoder):
        monkeypatch.setattr(cls, "fit", forbidden)
    monkeypatch.setattr(shapelets, "discover_shapelets", forbidden)
    monkeypatch.setattr(comparison_features, "fit_count_features", forbidden)
    monkeypatch.setattr(comparison_models, "fit_transition_model", forbidden)
    monkeypatch.setattr(v2, "select_threshold", forbidden)
    report = comparison_models.evaluate_comparison(state, events, manifest)
    assert report["test_evaluated"]
    assert json.dumps(state, sort_keys=True) == before


@pytest.mark.parametrize(
    "mutation",
    ["schema", "criterion", "scaler", "coef", "validation_score", "threshold"],
)
def test_resealed_inconsistent_state_is_rejected(mutation):
    from mcp_journeys.comparison_models import evaluate_comparison, freeze_comparison
    from mcp_journeys.v2 import _digest

    events, manifest = enough_fixture()
    state = freeze_comparison(events, manifest, "shapelet_logistic", False)
    if mutation == "schema":
        state["schema_version"] = True
    elif mutation == "criterion":
        state["config"]["min_recall"] = 0.9
    elif mutation == "scaler":
        state["scaler_state"]["mean"][0] += 1
    elif mutation == "coef":
        state["models"][str(float(state["selected_C"]))]["coef"].append(0)
    elif mutation == "validation_score":
        state["validation_predictions"][0]["score"] += 1
    else:
        state["threshold_selection"]["threshold"] += 1
    state.pop("state_sha256")
    state["state_sha256"] = _digest(state)
    with pytest.raises(ValueError):
        evaluate_comparison(state, events, manifest)


@pytest.mark.parametrize(
    "family,include_time",
    [
        ("unknown", False),
        ("transitions", True),
        ("v1_margin", 1),
        ("count_logistic", None),
    ],
)
def test_invalid_variant_rejected(family, include_time):
    from mcp_journeys.comparison_models import freeze_comparison

    events, manifest = enough_fixture()
    with pytest.raises(ValueError):
        freeze_comparison(events, manifest, family, include_time)


@pytest.mark.parametrize("partition", ["train", "validation"])
def test_changed_fitting_partition_content_is_rejected(partition):
    from mcp_journeys.comparison_models import evaluate_comparison, freeze_comparison

    events, manifest = enough_fixture()
    state = freeze_comparison(events, manifest, "transitions", False)
    altered = deepcopy(events)
    next(r for r in altered if r["candidate_session_id"].startswith(partition))[
        "tool_name"
    ] = "changed"
    with pytest.raises(ValueError, match="digest"):
        evaluate_comparison(state, altered, manifest)


def test_unsealed_mutation_and_boundary_violation_rejected():
    from mcp_journeys.comparison_models import evaluate_comparison, freeze_comparison

    events, manifest = enough_fixture()
    state = freeze_comparison(events, manifest, "transitions", False)
    state["include_time"] = True
    with pytest.raises(ValueError):
        evaluate_comparison(state, events, manifest)
    events[-1]["end_timestamp"] = "2099-01-01T00:00:00+00:00"
    with pytest.raises(ValueError, match="boundaries"):
        freeze_comparison(events, manifest, "transitions", False)


@pytest.mark.parametrize(
    "family,include_time",
    [
        ("shapelet_logistic", False),
        ("count_logistic", True),
        ("v1_margin", False),
        ("transitions", False),
    ],
)
def test_unavailable_training_and_validation_are_explicit(family, include_time):
    from test_v2 import fixture

    from mcp_journeys.comparison_models import evaluate_comparison, freeze_comparison

    events, manifest = fixture()
    if family != "shapelet_logistic":
        for row in events:
            if (
                row["candidate_session_id"].startswith("validation")
                and row["tool_name"] == "submitOrder"
            ):
                row["tool_name"] = "nonterminal"
    state = freeze_comparison(events, manifest, family, include_time)
    assert state["status"] == "unavailable"
    report = evaluate_comparison(state, events, manifest)
    assert not report["test_evaluated"]
    assert report["predictions_zero"] == report["predictions_tuned"] == []
    assert report["reason"].startswith(
        "training" if family == "shapelet_logistic" else "validation"
    )


def test_single_class_test_retains_actual_predictions_and_unavailable_metrics():
    from mcp_journeys.comparison_models import evaluate_comparison, freeze_comparison

    events, manifest = enough_fixture()
    state = freeze_comparison(events, manifest, "transitions", False)
    for row in events:
        if (
            row["candidate_session_id"].startswith("test")
            and row["tool_name"] == "submitOrder"
        ):
            row["tool_name"] = "nonterminal"
    assert freeze_comparison(events, manifest, "transitions", False) == state
    report = evaluate_comparison(state, events, manifest)
    assert report["test_evaluated"] is True
    assert len(report["predictions_zero"]) == 2
    assert report["metrics_zero"]["status"] == "unavailable"
    assert report["metrics_zero"]["reason"] == "both_classes_required"


def test_threshold_ties_are_grouped_and_smaller_C_wins_identical_objectives():
    from mcp_journeys.comparison_models import evaluate_comparison, freeze_comparison
    from mcp_journeys.v2 import select_threshold

    result = select_threshold([0, 1, 1, 0], [0, 1, 1, 2], min_recall=0.5)
    assert result["threshold"] == 0
    assert result["metrics"]["recall"] == 1
    events, manifest = enough_fixture()
    # Identical raw counts across classes yield identical objectives for every C.
    for row in events:
        if row["tool_name"] not in {"submitOrder", "trackOrder"}:
            row["tool_name"] = "same-tool"
            row["request_outcome"] = "success"
    state = freeze_comparison(events, manifest, "count_logistic", False)
    assert state["selected_C"] == 0.1
    assert len({r["score"] for r in state["validation_predictions"]}) == 1
    assert evaluate_comparison(state, events, manifest)["test_evaluated"]


def test_unavailable_finite_threshold_preserves_zero_policy(monkeypatch):
    import numpy as np

    from mcp_journeys import comparison_models

    events, manifest = enough_fixture()

    def finite_extreme_scores(state, rows):
        return [
            dict(r, score=-float(np.finfo(float).max) if r["label"] else 0.0)
            for r in rows
        ]

    monkeypatch.setattr(comparison_models, "_score_family", finite_extreme_scores)
    state = comparison_models.freeze_comparison(events, manifest, "transitions", False)
    assert state["threshold_selection"] == {
        "status": "unavailable",
        "reason": "recall_constraint_infeasible",
    }
    report = comparison_models.evaluate_comparison(state, events, manifest)
    assert len(report["predictions_zero"]) == 2
    assert report["metrics_zero"]["status"] == "available"
    assert report["predictions_tuned"] == []
    assert report["metrics_tuned"]["status"] == "unavailable"


def test_unavailable_state_still_binds_complete_solver_configuration():
    from test_v2 import fixture

    from mcp_journeys.comparison_models import freeze_comparison

    events, manifest = fixture()
    state = freeze_comparison(events, manifest, "shapelet_logistic", True)
    assert state["config"]["logistic"] == dict(
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        tol=1e-8,
        max_iter=2000,
        random_state=0,
        fit_intercept=True,
    )


@pytest.mark.parametrize(
    "mutation", ["ownership", "array", "gap_scale", "n_iter", "classifier"]
)
def test_resealed_family_specific_corruption_rejected(mutation):
    from mcp_journeys.comparison_models import evaluate_comparison, freeze_comparison
    from mcp_journeys.v2 import _digest

    events, manifest = enough_fixture()
    state = freeze_comparison(events, manifest, "shapelet_logistic", True)
    if mutation == "ownership":
        state["discovery"]["selected"][0]["source_session_id"] = "test-0"
    elif mutation == "array":
        state["discovery"]["selected"][0]["array"][0][0] += 0.1
    elif mutation == "gap_scale":
        state["encoder_state"]["raw_gap_scale"] *= 2
    elif mutation == "n_iter":
        state["models"]["0.1"]["convergence"]["n_iter"] = [2000]
    else:
        state["models"]["0.1"]["classifier"]["solver"] = "liblinear"
    state.pop("state_sha256")
    state["state_sha256"] = _digest(state)
    with pytest.raises(ValueError):
        evaluate_comparison(state, events, manifest)


def test_convergence_warning_stops_without_retry(monkeypatch):
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    from mcp_journeys.comparison_models import freeze_comparison

    events, manifest = enough_fixture()
    calls = []

    def fail(self, X, y):
        calls.append(self.C)
        warnings.warn("synthetic convergence failure", ConvergenceWarning)

    monkeypatch.setattr(LogisticRegression, "fit", fail)
    with pytest.raises(ValueError, match="did not converge"):
        freeze_comparison(events, manifest, "count_logistic", False)
    assert calls == [0.1]


def test_shapelet_freeze_transforms_each_feature_partition_once(monkeypatch):
    from mcp_journeys import shapelets
    from mcp_journeys.comparison_models import freeze_comparison

    events, manifest = enough_fixture()
    original = shapelets.shapelet_features
    calls = []

    def tracked(arrays, bank):
        calls.append(len(arrays))
        return original(arrays, bank)

    monkeypatch.setattr(shapelets, "shapelet_features", tracked)
    freeze_comparison(events, manifest, "shapelet_logistic", False)
    assert calls == [4, 3]


def test_restore_validates_bank_without_recomputing_discovery_neighbors(monkeypatch):
    from mcp_journeys import matrix_profile
    from mcp_journeys.comparison_models import evaluate_comparison, freeze_comparison

    events, manifest = enough_fixture()
    state = freeze_comparison(events, manifest, "shapelet_logistic", False)

    # Shapelet transforms retain their imported MASS path. Discovery's exhaustive
    # neighbor re-computation through matrix_profile must not run on restoration.
    def forbidden(*args, **kwargs):
        raise AssertionError("Discovery neighbor recomputation on restore")

    monkeypatch.setattr(matrix_profile, "joint_distance_profile", forbidden)
    assert evaluate_comparison(state, events, manifest)["test_evaluated"]
