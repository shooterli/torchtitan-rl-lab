"""Independent interval examples and checks against the CPU model's traces."""

from itertools import product
import unittest

from audit_trainer_resource import audit
from simulate_rollout_pipeline import Settings, simulate
from simulate_weight_stages import MODES


class ResourceAuditTests(unittest.TestCase):
    def test_hand_intervals_and_touching_boundaries(self):
        row = dict(compute_start=0, compute_end=3, optimizer_start=3, optimizer_end=4,
                   publish_start=2, push_end=5)
        result = dict(mode="example", target=0, simulated_seconds=5, trace=[row])
        checked = audit(result)
        self.assertEqual(checked["resource_service_seconds"], 7)
        self.assertEqual(checked["resource_busy_seconds"], 5)
        self.assertEqual(checked["train_push_overlap_seconds"], 2)
        row.update(publish_start=4, push_end=6)
        result["simulated_seconds"] = 6
        self.assertEqual(audit(result)["train_push_overlap_seconds"], 0)
        self.assertEqual(audit(result)["peak_resource_users"], 1)

    def test_zero_length_and_invalid_intervals(self):
        row = dict(compute_start=0, compute_end=0, optimizer_start=0, optimizer_end=0,
                   publish_start=0, push_end=0)
        result = dict(mode="example", target=0, simulated_seconds=0, trace=[row])
        self.assertEqual(audit(result)["resource_service_seconds"], 0)
        for value in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                audit(dict(result, trace=[dict(row, compute_end=value)]))
        with self.assertRaises(ValueError):
            audit(dict(result, trace=[dict(row, compute_end=1)]))
        with self.assertRaises(ValueError):
            audit(dict(result, simulated_seconds=1,
                       trace=[dict(row, compute_end=1), dict(row, compute_end=1)]))

    def test_grid_and_exclusive_resource_controls(self):
        for target, mode, push, pull in product((0, 1, 3), MODES, (0, 1, 3), (0, 2)):
            result = simulate(Settings(push_time=push, pull_time=pull), target, mode)
            checked = audit(result)
            self.assertEqual(checked["resource_service_seconds"], 24 * (1 + 1 + push))
            self.assertLessEqual(checked["peak_resource_users"], 2)
            if target == 0 or mode == "inline_push" or push == 0:
                self.assertEqual(checked["train_push_overlap_seconds"], 0)
        checked = audit(simulate(Settings(push_time=3, pull_time=0), 3, "split"))
        self.assertEqual(checked["simulated_seconds"], 99)
        self.assertEqual(checked["exclusive_resource_lower_bound"], 120)
        self.assertGreater(checked["train_push_overlap_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
