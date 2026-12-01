"""Reproduce slot-depth and push/pull-composition comparisons as CSV."""

import csv
from dataclasses import asdict
import sys

from simulate_rollout_pipeline import Settings, simulate
from simulate_weight_stages import MODES


def main() -> None:
    summaries = ["mode", "target", "simulated_seconds", "mean_policy_age", "max_policy_age",
                 "batch_wait_seconds", "optimizer_wait_seconds", "publish_wait_seconds",
                 "inline_push_seconds", "final_drain_seconds", "peak_active"]
    writer = csv.DictWriter(sys.stdout, fieldnames=[*asdict(Settings()), *summaries],
                            lineterminator="\n")
    writer.writeheader()
    for push, pull in ((1, 2), (3, 0)):
        settings = Settings(push_time=push, pull_time=pull)
        for target in (0, 1, 3):
            for mode in MODES:
                result = simulate(settings, target, mode)
                writer.writerow({**asdict(settings), **{key: result[key] for key in summaries}})


if __name__ == "__main__":
    main()
