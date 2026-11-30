"""Semantic encoding contract: unchanged raw channels and causal additions."""

import importlib

import numpy as np
import pytest

from mcp_journeys.features import EventEncoder


def encoder_type():
    module = importlib.import_module("mcp_journeys.semantic_features")
    return module.SemanticEventEncoder


def events(*tools, gaps=None, outcomes=None):
    from datetime import datetime, timedelta, timezone

    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    result = []
    for i, tool in enumerate(tools):
        if i:
            now += timedelta(seconds=(gaps[i - 1] if gaps else 1))
        result.append(
            {
                "event_id": str(i),
                "tool_name": tool,
                "request_outcome": outcomes[i] if outcomes else "success",
                "start_timestamp": now.isoformat(),
                "end_timestamp": now.isoformat(),
            }
        )
    return result


def examples(rows):
    return [{"events": rows, "label": 0}]


@pytest.mark.parametrize("representation", ["raw", "semantic", "semantic_behavior"])
@pytest.mark.parametrize("include_time", [False, True])
def test_raw_is_exact_original_encoder(include_time, representation):
    rows = events("searchOffers", "getCart", "getItem")
    original = EventEncoder(include_time=include_time).fit(examples(rows))
    encoder = encoder_type()(representation, include_time=include_time).fit(
        examples(rows)
    )
    query = events("unseen", "getCart", "getItem")
    actual = encoder.transform(query)
    expected = original.transform(query)
    np.testing.assert_array_equal(actual[: expected.shape[0]], expected)
    if representation == "raw":
        np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float64
    assert len(encoder.channel_names_) == actual.shape[0]
    assert len(set(encoder.channel_names_)) == len(encoder.channel_names_)


def test_semantic_taxonomy_unit_geometry_and_unknowns():
    groups = {
        ("discovery", "read"): ["searchOffers", "browseOffers", "getRecommendations"],
        ("detail", "read"): ["getItem", "getMerchant"],
        ("cart", "write"): [
            "createCart",
            "addItemToCart",
            "updateCartItem",
            "removeItemFromCart",
        ],
        ("cart", "read"): ["getCart", "listCarts"],
        ("delivery", "read"): ["getCartDeliveryMethods"],
        ("delivery", "write"): ["setCartDelivery"],
        ("payment", "read"): ["listPaymentMethods"],
        ("payment", "write"): ["setCartPayment"],
        ("discount", "read"): ["listVouchers"],
        ("discount", "write"): ["setVoucher", "removeVoucher"],
        ("profile", "read"): ["getUser", "listAddresses"],
        ("profile", "write"): ["createAddress"],
        ("order_lookup", "read"): ["getOrder"],
        ("unknown", "unknown"): ["newTool", "anotherNewTool"],
    }
    train = events("searchOffers", "getCart", "getItem")
    encoder = encoder_type()("semantic", include_time=False).fit(examples(train))
    for (domain, role), tools in groups.items():
        encoded = encoder.transform(events(*tools))
        assert encoded.shape[0] == len(encoder.channel_names_)
        semantic = encoded[-12:]
        np.testing.assert_array_equal(semantic.sum(axis=0), 2)
        np.testing.assert_array_equal(
            encoded[encoder.channel_names_.index(f"domain:{domain}")], 1
        )
        np.testing.assert_array_equal(
            encoded[encoder.channel_names_.index(f"role:{role}")], 1
        )
    same_domain = encoder.transform(events("searchOffers", "browseOffers"))
    other_domain = encoder.transform(events("searchOffers", "getItem"))
    assert np.sum((same_domain[:, 0] - same_domain[:, 1]) ** 2) == 2
    assert np.sum((other_domain[:, 0] - other_domain[:, 1]) ** 2) == 4
    other_role = encoder.transform(events("getCart", "addItemToCart"))
    assert np.sum((other_role[:, 0] - other_role[:, 1]) ** 2) == 4
    both_different = encoder.transform(events("searchOffers", "addItemToCart"))
    assert np.sum((both_different[:, 0] - both_different[:, 1]) ** 2) == 6
    # Unknown raw identities deliberately coincide, without ordinal categories.
    unknown = encoder.transform(events("newTool", "anotherNewTool"))
    np.testing.assert_array_equal(unknown[:, 0], unknown[:, 1])


def test_semantic_real_mass_matches_bruteforce_m3():
    from mcp_journeys.matrix_profile import joint_distance_profile

    rows = events("searchOffers", "getCart", "getItem", "setCartPayment", "getOrder")
    encoder = encoder_type()("semantic").fit(examples(rows))
    reference = encoder.transform(rows)
    query = encoder.transform(events("searchOffers", "getCart", "getItem"))
    brute = [np.linalg.norm(query - reference[:, i : i + 3]) for i in range(3)]
    np.testing.assert_allclose(
        joint_distance_profile(query, reference), brute, atol=1e-7
    )


def test_behavior_causal_attempts_runs_flags_and_previous_domain_gaps():
    rows = events(
        "searchOffers",
        "searchOffers",
        "addItemToCart",
        "removeItemFromCart",
        "updateCartItem",
        "createCart",
        "setCartDelivery",
        "setCartDelivery",
        "setCartPayment",
        "setCartPayment",
        "getOrder",
        "newTool",
        gaps=[2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31],
        outcomes=[
            "error",
            "success",
            "error",
            "error",
            "error",
            "success",
            "error",
            "success",
            "error",
            "success",
            "success",
            "success",
        ],
    )
    expected = np.zeros((17, len(rows)))
    expected[0] = np.log1p([1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2])
    expected[1] = np.log1p([0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    expected[2] = np.log1p([0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    expected[3] = np.log1p([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
    expected[4] = np.log1p([1, 2, 1, 1, 1, 1, 1, 2, 1, 2, 1, 1])
    expected[5] = np.log1p([0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 5])
    expected[6] = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    expected[7] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1]
    expected[8] = np.log1p([0, 2, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5])
    expected[10] = np.log1p([0, 0, 0, 5, 12, 23, 36, 36, 36, 36, 36, 36])
    expected[11] = np.log1p([0, 0, 0, 0, 0, 0, 0, 17, 36, 36, 36, 36])
    expected[12] = np.log1p([0, 0, 0, 0, 0, 0, 0, 0, 0, 23, 52, 52])
    expected[15, -1] = np.log1p(31)
    scale = np.maximum(np.sqrt(np.mean(expected**2, axis=1)), 1)
    encoder = encoder_type()("semantic_behavior").fit(examples(rows))
    encoded = encoder.transform(rows)
    assert encoded.shape[0] == len(encoder.channel_names_)
    np.testing.assert_allclose(encoded[-17:], expected / scale[:, None] / np.sqrt(17))
    semantic = encoder_type()("semantic").fit(examples(rows)).transform(rows)
    np.testing.assert_array_equal(encoded[:-17], semantic)
    for length in range(1, len(rows)):
        np.testing.assert_array_equal(
            encoder.transform(rows[:length]), encoded[:, :length]
        )
    # Each transform starts a fresh prefix; neither cart creation nor order lookup resets it.
    fresh = encoder.transform(events("searchOffers", "searchOffers", "getCart"))
    assert fresh[-17, 0] == pytest.approx(np.log1p(1) / scale[0] / np.sqrt(17))


@pytest.mark.parametrize("representation", ["raw", "semantic", "semantic_behavior"])
@pytest.mark.parametrize("target", ["submitOrder", "trackOrder"])
def test_reject_target_predictors_on_fit_and_transform(representation, target):
    cls = encoder_type()
    rows = events("searchOffers", target, "getItem")
    with pytest.raises(ValueError, match="predictor"):
        cls(representation).fit(examples(rows))
    encoder = cls(representation).fit(
        examples(events("searchOffers", "getCart", "getItem"))
    )
    with pytest.raises(ValueError, match="predictor"):
        encoder.transform(rows)


@pytest.mark.parametrize("bad", [[], [{"events": []}], [{}], None])
def test_invalid_training_rejected(bad):
    with pytest.raises(ValueError):
        encoder_type()().fit(bad)


def test_invalid_options_and_unfitted_encoder():
    cls = encoder_type()
    with pytest.raises(ValueError):
        cls("made-up")
    with pytest.raises(ValueError):
        cls(include_time="yes")
    with pytest.raises(ValueError, match="fit"):
        cls().transform(events("getCart"))


@pytest.mark.parametrize(
    "mutation",
    [
        "naive",
        "invalid_timestamp",
        "backward",
        "negative_duration",
        "nan_timestamp",
        "infinite_duration",
        "empty_tool",
        "nan_tool",
        "nan_outcome",
        "missing_start",
    ],
)
@pytest.mark.parametrize("representation", ["raw", "semantic", "semantic_behavior"])
def test_invalid_events_fail_closed(mutation, representation):
    rows = events("searchOffers", "getCart", "getItem")
    if mutation == "naive":
        rows[0]["start_timestamp"] = "2026-01-01T00:00:00"
    elif mutation == "invalid_timestamp":
        rows[0]["start_timestamp"] = "not-a-timestamp"
    elif mutation == "backward":
        rows[1]["start_timestamp"] = "2025-01-01T00:00:00+00:00"
    elif mutation == "negative_duration":
        rows[0]["end_timestamp"] = "2025-01-01T00:00:00+00:00"
    elif mutation == "nan_timestamp":
        rows[0]["start_timestamp"] = float("nan")
    elif mutation == "infinite_duration":
        rows[0]["end_timestamp"] = float("inf")
    elif mutation == "empty_tool":
        rows[0]["tool_name"] = ""
    elif mutation == "nan_tool":
        rows[0]["tool_name"] = float("nan")
    elif mutation == "nan_outcome":
        rows[0]["request_outcome"] = float("nan")
    else:
        del rows[0]["start_timestamp"]
    with pytest.raises(ValueError):
        encoder_type()(representation).fit(examples(rows))
    encoder = encoder_type()(representation).fit(
        examples(events("getCart", "getCart", "getItem"))
    )
    with pytest.raises(ValueError):
        encoder.transform(rows)


@pytest.mark.parametrize("representation", ["raw", "semantic", "semantic_behavior"])
@pytest.mark.parametrize("include_time", [False, True])
def test_json_state_exact_roundtrip_train_only_and_defensive_copy(
    representation, include_time
):
    import copy
    import json

    cls = encoder_type()
    rows = events("searchOffers", "searchOffers", "getCart", gaps=[2, 9])
    train = examples(rows)
    encoder = cls(representation, include_time).fit(train)
    state = encoder.state_dict()
    assert state["taxonomy_version"] == "semantic-tools-v1"
    assert state["representation"] == representation
    assert state["include_time"] is include_time
    assert state["raw_vocabulary"] == EventEncoder(include_time).fit(train).vocabulary
    assert state["raw_gap_scale"] == EventEncoder(include_time).fit(train).gap_scale
    assert len(state["behavior_scales"]) == (
        17 if representation == "semantic_behavior" else 0
    )
    assert state["channel_names"] == encoder.channel_names_
    snapshot = copy.deepcopy(state)
    restored = cls.from_state(
        json.loads(json.dumps(state, allow_nan=False, sort_keys=True))
    )
    holdout = events("newTool", "setCartDelivery", "getOrder", gaps=[100000, 99999])
    np.testing.assert_array_equal(
        restored.transform(holdout), encoder.transform(holdout)
    )
    assert restored.state_dict() == state
    changed_labels = [{"events": rows, "label": 999, "customer": "ignored"}]
    assert cls(representation, include_time).fit(changed_labels).state_dict() == state
    holdout[1]["tool_name"] = "anotherNewTool"
    encoder.transform(holdout)
    assert encoder.state_dict() == snapshot
    state["raw_vocabulary"]["injected"] = 999
    state["channel_names"].append("injected")
    state["behavior_scales"].append(999)
    assert encoder.state_dict() == snapshot


def test_state_requires_fit():
    with pytest.raises(ValueError, match="fit"):
        encoder_type()().state_dict()


@pytest.mark.parametrize("bad", [None, {}, "events", [None], ["getCart"]])
def test_invalid_event_containers_fail_closed(bad):
    cls = encoder_type()
    with pytest.raises(ValueError):
        cls().fit([{"events": bad}])
    encoder = cls().fit(examples(events("getCart", "getCart", "getItem")))
    with pytest.raises(ValueError):
        encoder.transform(bad)


@pytest.mark.parametrize("representation", ["raw", "semantic", "semantic_behavior"])
@pytest.mark.parametrize("include_time", [False, True])
def test_empty_transform_and_unknown_outcomes_keep_event_axis(
    representation, include_time
):
    cls = encoder_type()
    rows = events("getCart", "getCart", "getItem", outcomes=[None, "other", "error"])
    encoder = cls(representation, include_time).fit(examples(rows))
    assert encoder.transform([]).shape == (len(encoder.channel_names_), 0)
    assert encoder.transform(tuple(rows)).shape == (len(encoder.channel_names_), 3)
    actual = encoder.transform(rows)
    np.testing.assert_array_equal(
        actual[encoder.channel_names_.index("outcome:unknown")], [1, 1, 0]
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 2),
        ("schema_version", True),
        ("taxonomy_version", "other-taxonomy"),
        ("representation", "other"),
        ("include_time", 1),
        ("raw_vocabulary", {}),
        ("raw_vocabulary", {"__UNK__": 1}),
        ("raw_vocabulary", {"__UNK__": 0, "getCart": 0}),
        ("raw_vocabulary", {"__UNK__": 0, "getCart": 2}),
        ("raw_vocabulary", {"__UNK__": 0, "getCart": True}),
        ("raw_vocabulary", {"__UNK__": 0, "submitOrder": 1}),
        ("raw_vocabulary", {"__UNK__": 0, "trackOrder": 1}),
        ("raw_vocabulary", {"__UNK__": 0, "": 1}),
        ("raw_vocabulary", {"__UNK__": 0, "z": 1, "a": 2}),
        ("raw_gap_scale", 0),
        ("raw_gap_scale", -1),
        ("raw_gap_scale", float("nan")),
        ("raw_gap_scale", float("inf")),
        ("raw_gap_scale", True),
        ("raw_gap_scale", "1"),
        ("behavior_scales", [1] * 16),
        ("behavior_scales", [0] * 17),
        ("behavior_scales", [float("nan")] * 17),
        ("behavior_scales", [float("inf")] * 17),
        ("behavior_scales", [True] * 17),
        ("behavior_scales", ["1"] * 17),
        ("channel_names", ["wrong"]),
    ],
)
def test_malformed_state_rejected(field, value):
    cls = encoder_type()
    state = (
        cls("semantic_behavior")
        .fit(examples(events("getCart", "getCart", "getItem")))
        .state_dict()
    )
    state[field] = value
    with pytest.raises(ValueError, match="state"):
        cls.from_state(state)


@pytest.mark.parametrize("state", [None, {}, [], {"schema_version": 1}])
def test_incomplete_state_rejected(state):
    with pytest.raises(ValueError, match="state"):
        encoder_type().from_state(state)


def test_raw_state_rejects_behavior_scales():
    cls = encoder_type()
    state = cls().fit(examples(events("getCart", "getCart", "getItem"))).state_dict()
    state["behavior_scales"] = [1] * 17
    with pytest.raises(ValueError, match="state"):
        cls.from_state(state)


def test_behavior_scale_uses_all_train_columns_not_session_means():
    short = events("searchOffers", "getItem", "getCart")
    long = events(*(["searchOffers"] * 7))
    encoder = encoder_type()("semantic_behavior", include_time=False).fit(
        [{"events": short}, {"events": long}]
    )
    discovery = np.log1p([1, 1, 1, 1, 2, 3, 4, 5, 6, 7])
    expected_scale = max(float(np.sqrt(np.mean(discovery**2))), 1)
    assert encoder.state_dict()["behavior_scales"][0] == pytest.approx(expected_scale)
    expected_names = [
        "behavior:log_discovery_attempts",
        "behavior:log_add_attempts",
        "behavior:log_remove_attempts",
        "behavior:log_update_attempts",
        "behavior:log_tool_run",
        "behavior:log_domain_changes",
        "behavior:delivery_success_seen",
        "behavior:payment_success_seen",
        *[
            f"behavior:log_allocated_gap:{d}"
            for d in (
                "discovery",
                "detail",
                "cart",
                "delivery",
                "payment",
                "discount",
                "profile",
                "order_lookup",
                "unknown",
            )
        ],
    ]
    assert encoder.channel_names_[-17:] == expected_names
    unknowns = events("novelA", "novelB", "getCart", gaps=[3, 4])
    actual = encoder.transform(unknowns)
    scales = encoder.state_dict()["behavior_scales"]
    np.testing.assert_allclose(
        actual[-1], np.log1p([0, 3, 7]) / scales[-1] / np.sqrt(17)
    )
    # Exact-tool run resets even when consecutive tools share the unknown domain.
    np.testing.assert_allclose(
        actual[-13], np.log1p([1, 1, 1]) / scales[4] / np.sqrt(17)
    )
    np.testing.assert_allclose(
        actual[-12], np.log1p([0, 0, 1]) / scales[5] / np.sqrt(17)
    )
