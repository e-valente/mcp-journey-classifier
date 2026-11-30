"""Additive semantic representations over the unchanged raw event encoder."""

import numpy as np

from .evaluation import timestamp
from .features import EventEncoder

TAXONOMY_VERSION = "semantic-tools-v1"
DOMAINS = (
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
ROLES = ("read", "write", "unknown")
TAXONOMY = {
    **dict.fromkeys(
        ("searchOffers", "browseOffers", "getRecommendations"), ("discovery", "read")
    ),
    **dict.fromkeys(("getItem", "getMerchant"), ("detail", "read")),
    **dict.fromkeys(
        ("createCart", "addItemToCart", "updateCartItem", "removeItemFromCart"),
        ("cart", "write"),
    ),
    **dict.fromkeys(("getCart", "listCarts"), ("cart", "read")),
    "getCartDeliveryMethods": ("delivery", "read"),
    "setCartDelivery": ("delivery", "write"),
    "listPaymentMethods": ("payment", "read"),
    "setCartPayment": ("payment", "write"),
    "listVouchers": ("discount", "read"),
    **dict.fromkeys(("setVoucher", "removeVoucher"), ("discount", "write")),
    **dict.fromkeys(("getUser", "listAddresses"), ("profile", "read")),
    "createAddress": ("profile", "write"),
    "getOrder": ("order_lookup", "read"),
}


class SemanticEventEncoder:
    """Train-only raw channels plus optional static semantics and causal behavior.

    Examples supply already-selected predictor prefixes; no labels or arguments
    enter this representation. Each transform starts fresh prefix accumulators.
    """

    def __init__(self, representation="raw", include_time=True):
        if representation not in ("raw", "semantic", "semantic_behavior"):
            raise ValueError("Unsupported representation")
        if not isinstance(include_time, bool):
            raise ValueError("include_time must be boolean")
        self.representation = representation
        self.include_time = include_time

    @staticmethod
    def _validate_events(events):
        if not isinstance(events, (list, tuple)):
            raise ValueError("Events must be an ordered list or tuple")
        previous = None
        for event in events:
            if not isinstance(event, dict):
                raise ValueError("Each event must be a mapping")
            tool = event.get("tool_name")
            if not isinstance(tool, str) or not tool:
                raise ValueError("tool_name must be a nonempty string")
            if tool in {"submitOrder", "trackOrder"}:
                raise ValueError(
                    "Terminal/order-tracking tools are forbidden predictors"
                )
            outcome = event.get("request_outcome")
            if outcome is not None and not isinstance(outcome, str):
                raise ValueError("request_outcome must be a string or null")
            try:
                start = timestamp(event["start_timestamp"])
                if (
                    "end_timestamp" in event
                    and timestamp(event["end_timestamp"]) < start
                ):
                    raise ValueError("Negative event duration")
            except (
                KeyError,
                AttributeError,
                TypeError,
                OverflowError,
                ValueError,
            ) as exc:
                raise ValueError(
                    "Invalid timezone-aware event timestamps/duration"
                ) from exc
            if previous is not None and start < previous:
                raise ValueError("Events must be in chronological start order")
            previous = start

    def _require_fitted(self):
        if not hasattr(self, "_raw"):
            raise ValueError("Encoder must be fitted before use")

    def fit(self, examples):
        try:
            examples = list(examples)
        except TypeError as exc:
            raise ValueError("Training examples must be iterable") from exc
        if not examples:
            raise ValueError("Training examples must be nonempty")
        for example in examples:
            if not isinstance(example, dict) or not example.get("events"):
                raise ValueError("Each training example needs nonempty events")
            self._validate_events(example["events"])
        self._raw = EventEncoder(include_time=self.include_time).fit(examples)
        if self.representation == "semantic_behavior":
            behavior = np.hstack([self._behavior(e["events"]) for e in examples])
            self._behavior_scales = np.maximum(
                np.sqrt(np.mean(behavior**2, axis=1)), 1.0
            )
        self.channel_names_ = self._channel_names()
        return self

    def _channel_names(self):
        names = [f"tool:{tool}" for tool in self._raw.vocabulary]
        names += ["outcome:success", "outcome:error", "outcome:unknown"]
        if self.include_time:
            names.append("time:log_gap")
        if self.representation != "raw":
            names += [f"domain:{d}" for d in DOMAINS]
            names += [f"role:{r}" for r in ROLES]
        if self.representation == "semantic_behavior":
            names += [
                "behavior:log_discovery_attempts",
                "behavior:log_add_attempts",
                "behavior:log_remove_attempts",
                "behavior:log_update_attempts",
                "behavior:log_tool_run",
                "behavior:log_domain_changes",
                "behavior:delivery_success_seen",
                "behavior:payment_success_seen",
                *[f"behavior:log_allocated_gap:{d}" for d in DOMAINS],
            ]
        return names

    @staticmethod
    def _behavior(events):
        output = np.zeros((17, len(events)), dtype=np.float64)
        counts = np.zeros(6)
        flags = np.zeros(2)
        allocated = np.zeros(9)
        previous_tool = previous_domain = previous_start = None
        for i, event in enumerate(events):
            tool = event["tool_name"]
            domain = TAXONOMY.get(tool, ("unknown", "unknown"))[0]
            start = timestamp(event["start_timestamp"])
            if previous_start is not None:
                allocated[DOMAINS.index(previous_domain)] += (
                    start - previous_start
                ).total_seconds()
            counts[0] += domain == "discovery"
            for j, counted in enumerate(
                ("addItemToCart", "removeItemFromCart", "updateCartItem"), 1
            ):
                counts[j] += tool == counted
            counts[4] = counts[4] + 1 if tool == previous_tool else 1
            counts[5] += previous_domain is not None and domain != previous_domain
            if event.get("request_outcome") == "success":
                if tool == "setCartDelivery":
                    flags[0] = 1
                if tool == "setCartPayment":
                    flags[1] = 1
            output[:, i] = np.concatenate(
                (np.log1p(counts), flags, np.log1p(allocated))
            )
            previous_tool, previous_domain, previous_start = tool, domain, start
        return output

    def state_dict(self):
        """Return JSON-native train-only state, detached from the fitted encoder."""
        self._require_fitted()
        return {
            "schema_version": 1,
            "taxonomy_version": TAXONOMY_VERSION,
            "representation": self.representation,
            "include_time": self.include_time,
            "raw_vocabulary": dict(self._raw.vocabulary),
            "raw_gap_scale": float(self._raw.gap_scale),
            "behavior_scales": self._behavior_scales.tolist()
            if self.representation == "semantic_behavior"
            else [],
            "channel_names": list(self.channel_names_),
        }

    @classmethod
    def from_state(cls, state):
        """Restore a fitted encoder without accessing training or held-out events."""
        required = {
            "schema_version",
            "taxonomy_version",
            "representation",
            "include_time",
            "raw_vocabulary",
            "raw_gap_scale",
            "behavior_scales",
            "channel_names",
        }
        try:
            if not isinstance(state, dict) or set(state) != required:
                raise ValueError("Missing or unexpected fields")
            if type(state["schema_version"]) is not int or state["schema_version"] != 1:
                raise ValueError("Unsupported schema")
            if state["taxonomy_version"] != TAXONOMY_VERSION:
                raise ValueError("Unsupported taxonomy")
            encoder = cls(state["representation"], state["include_time"])
            vocabulary = state["raw_vocabulary"]
            if not isinstance(vocabulary, dict) or vocabulary.get("__UNK__") != 0:
                raise ValueError("Unknown tool channel must have index zero")
            if any(
                not isinstance(tool, str)
                or not tool
                or tool in {"submitOrder", "trackOrder"}
                or type(index) is not int
                for tool, index in vocabulary.items()
            ):
                raise ValueError("Invalid vocabulary entry")
            ordered = ["__UNK__", *sorted(set(vocabulary) - {"__UNK__"})]
            if vocabulary != {tool: i for i, tool in enumerate(ordered)}:
                raise ValueError("Vocabulary must use canonical contiguous indices")
            gap_scale = state["raw_gap_scale"]
            if (
                type(gap_scale) not in (int, float)
                or not np.isfinite(float(gap_scale))
                or gap_scale < 1e-12
            ):
                raise ValueError("Invalid raw gap scale")
            scales = state["behavior_scales"]
            expected_length = 17 if encoder.representation == "semantic_behavior" else 0
            if not isinstance(scales, list) or len(scales) != expected_length:
                raise ValueError("Invalid behavior scale dimensions")
            if any(
                type(s) not in (int, float) or not np.isfinite(float(s)) or s < 1
                for s in scales
            ):
                raise ValueError("Invalid behavior scales")
            encoder._raw = EventEncoder(include_time=encoder.include_time)
            encoder._raw.vocabulary = {tool: i for i, tool in enumerate(ordered)}
            encoder._raw.gap_scale = float(gap_scale)
            encoder._behavior_scales = np.array(scales, dtype=np.float64)
            encoder.channel_names_ = encoder._channel_names()
            if state["channel_names"] != encoder.channel_names_:
                raise ValueError("Channel names do not match fitted dimensions")
        except (KeyError, AttributeError, TypeError, OverflowError, ValueError) as exc:
            raise ValueError(f"Invalid encoder state: {exc}") from exc
        return encoder

    def transform(self, events):
        self._require_fitted()
        self._validate_events(events)
        raw = self._raw.transform(events)
        if self.representation == "raw":
            return raw
        semantic = np.zeros((12, len(events)), dtype=np.float64)
        for i, event in enumerate(events):
            domain, role = TAXONOMY.get(event["tool_name"], ("unknown", "unknown"))
            semantic[DOMAINS.index(domain), i] = 1.0
            semantic[9 + ROLES.index(role), i] = 1.0
        blocks = [raw, semantic]
        if self.representation == "semantic_behavior":
            blocks.append(
                self._behavior(events) / self._behavior_scales[:, None] / np.sqrt(17)
            )
        return np.vstack(blocks)
