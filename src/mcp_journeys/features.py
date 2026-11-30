"""Train-only categorical encoding and fixed log-gap scaling, no window z-score."""

import numpy as np

from .evaluation import timestamp


class EventEncoder:
    def __init__(self, include_time=False):
        self.include_time = include_time

    @staticmethod
    def gaps(events):
        starts = [timestamp(e["start_timestamp"]) for e in events]
        return np.log1p(
            [0.0]
            + [max(0.0, (b - a).total_seconds()) for a, b in zip(starts, starts[1:])]
        )

    def fit(self, examples):
        tools = sorted(
            {e["tool_name"] for example in examples for e in example["events"]}
            - {"__UNK__"}
        )
        self.vocabulary = {
            "__UNK__": 0,
            **{tool: i + 1 for i, tool in enumerate(tools) if tool != "__UNK__"},
        }
        gaps = [g for example in examples for g in self.gaps(example["events"])]
        self.gap_scale = max(
            float(np.sqrt(np.mean(np.square(gaps)))) if gaps else 0.0, 1e-12
        )
        return self

    def transform(self, events):
        n = len(self.vocabulary)
        output = np.zeros((n + 3 + int(self.include_time), len(events)))
        for i, event in enumerate(events):
            output[self.vocabulary.get(event["tool_name"], 0), i] = 1.0
            outcome = {"success": 0, "error": 1}.get(event.get("request_outcome"), 2)
            output[n + outcome, i] = 1.0
        if self.include_time:
            output[-1] = self.gaps(events) / self.gap_scale
        return output
