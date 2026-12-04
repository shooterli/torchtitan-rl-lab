"""CSV comparison of ideal and serialized-push rollout schedules."""

import csv
import sys

from audit_trainer_resource import audit
from simulate_rollout_pipeline import Settings, simulate
from simulate_weight_stages import MODES


def main() -> None:
    fields = ["push_time", "pull_time", "mode", "target", "serialize_push", "simulated_seconds",
              "mean_policy_age", "max_policy_age", "train_push_overlap_seconds",
              "resource_service_seconds"]
    writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for push, pull in ((1, 2), (3, 0)):
        settings = Settings(push_time=push, pull_time=pull)
        for target in (0, 1, 3):
            for mode in MODES:
                for serialized in (False, True):
                    result = simulate(settings, target, mode, serialize_push=serialized)
                    values = {**result, **audit(result), "push_time": push, "pull_time": pull}
                    writer.writerow({key: values[key] for key in fields})


if __name__ == "__main__":
    main()
