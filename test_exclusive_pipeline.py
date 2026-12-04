"""Check rescheduled resources and reductions to the existing inline-push order."""

from itertools import product
import unittest

from audit_trainer_resource import audit
from simulate_rollout_pipeline import Settings, simulate
from simulate_weight_stages import MODES


class ExclusivePipelineTests(unittest.TestCase):
    def test_grid_resources_and_accounting(self):
        for target, mode, push, pull, workers in product(
            (0, 1, 3), MODES, (0, 1, 3), (0, 2), (1, 3)
        ):
            with self.subTest(target=target, mode=mode, push=push, pull=pull, workers=workers):
                settings = Settings(workers=workers, push_time=push, pull_time=pull)
                result = simulate(settings, target, mode, serialize_push=True)
                checked = audit(result)
                self.assertEqual(checked["train_push_overlap_seconds"], 0)
                self.assertLessEqual(checked["resource_service_seconds"], result["simulated_seconds"])
                self.assertLessEqual(result["peak_active"], target + 1)
                self.assertEqual(result["simulated_seconds"], 24 * 2
                                 + result["batch_wait_seconds"] + result["optimizer_wait_seconds"]
                                 + result["publish_wait_seconds"] + result["inline_push_seconds"]
                                 + result["resource_push_wait_seconds"] + result["final_drain_seconds"])
                for index, row in enumerate(result["trace"]):
                    visible = sum(other["pull_end"] <= row["generation_start"]
                                  for other in result["trace"])
                    self.assertEqual(row["policy_version"], visible)
                    self.assertEqual(row["policy_age"], index - visible)
                    if index:
                        self.assertGreaterEqual(row["compute_start"],
                                                result["trace"][index - 1]["push_end"])

    def test_reduces_to_inline_order_and_zero_push(self):
        for target, push, pull in product((0, 1, 3), (0, 1, 3), (0, 2)):
            settings = Settings(push_time=push, pull_time=pull)
            split = simulate(settings, target, "split", serialize_push=True)
            inline = simulate(settings, target, "inline_push")
            self.assertEqual(split["trace"], inline["trace"])
            for mode in MODES:
                if push == 0 or mode == "inline_push":
                    self.assertEqual(simulate(settings, target, mode)["trace"],
                                     simulate(settings, target, mode, serialize_push=True)["trace"])

    def test_rescheduled_workload_not_overlap_addition(self):
        settings = Settings(groups=3, slow_group=-1, push_time=3, pull_time=0)
        ideal = simulate(settings, 1, "split")
        exclusive = simulate(settings, 1, "split", serialize_push=True)
        self.assertEqual(ideal["simulated_seconds"], 15)
        self.assertEqual(exclusive["simulated_seconds"], 17)
        self.assertEqual([row["compute_start"] for row in exclusive["trace"]], [2, 7, 12])
        self.assertEqual([row["generation_start"] for row in exclusive["trace"]], [0, 0, 7])
        self.assertEqual(exclusive["trace"][2]["policy_version"], 1)
        settings = Settings()
        ideal = simulate(settings, 3, "split")
        exclusive = simulate(settings, 3, "split", serialize_push=True)
        self.assertEqual(ideal["simulated_seconds"], 76)
        self.assertEqual(exclusive["simulated_seconds"], 76)
        self.assertEqual(audit(ideal)["train_push_overlap_seconds"], 23)
        self.assertEqual(audit(exclusive)["train_push_overlap_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
