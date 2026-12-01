"""Limits, hand timeline, and reductions to both earlier CPU models."""

from dataclasses import replace
from itertools import product
import unittest

from simulate_rollout_pipeline import Settings, simulate
from simulate_scheduling import Settings as OldSettings, simulate as old_simulate
from simulate_weight_stages import MODES, Settings as StageSettings, simulate as stage_simulate


class RolloutPipelineTests(unittest.TestCase):
    def test_hand_timeline_and_published_versions(self):
        settings = Settings(groups=3, slow_group=-1)
        results = {mode: simulate(settings, 1, mode) for mode in MODES}
        self.assertEqual([results[mode]["simulated_seconds"] for mode in MODES], [15, 14, 14])
        rows = results["split"]["trace"]
        self.assertEqual([row["compute_start"] for row in rows], [2, 4, 9])
        self.assertEqual([row["optimizer_end"] for row in rows], [4, 6, 11])
        self.assertEqual([row["pull_end"] for row in rows], [7, 10, 14])
        self.assertEqual((rows[2]["generation_start"], rows[2]["policy_version"]), (7, 1))
        result = simulate(Settings(groups=5, workers=1, slow_group=-1), 3, "split")
        fourth = next(row for row in result["trace"] if row["group_id"] == 3)
        self.assertEqual((fourth["generation_start"], fourth["policy_version"]), (6, 0))
        self.assertEqual(result["trace"][1]["optimizer_end"], 6)

    def test_single_slot_closed_form(self):
        settings = Settings(groups=3, slow_group=-1)
        expected = 3 * (2 + 1 + 1 + 1 + 2)
        for mode in MODES:
            result = simulate(settings, 0, mode)
            self.assertEqual(result["simulated_seconds"], expected)
            self.assertEqual(result["max_policy_age"], 0)

    def test_reduces_to_combined_sync_scheduler(self):
        for workers, target, window, sync, compute in product(
            (1, 2, 4), (0, 1, 3), (0, 1), (0, 1, 3), (1, 3)
        ):
            old = old_simulate(OldSettings(workers=workers, window_groups=window,
                                          sync_time=sync, train_time=compute, overlap_sync=True), target)
            result = simulate(Settings(workers=workers, window_groups=window, compute_time=compute,
                                       optimizer_time=0, push_time=0, pull_time=sync), target, "combined")
            for key in ("simulated_seconds", "mean_policy_age", "max_policy_age", "peak_active",
                        "batch_wait_seconds"):
                self.assertEqual(result[key], old[key], (workers, target, window, sync, compute, key))
            for current, earlier in zip(result["trace"], old["trace"]):
                for new_key, old_key in [("compute_start", "train_start"),
                                         ("optimizer_end", "train_end"), ("pull_end", "sync_end"),
                                         ("group_id", "group_id"), ("policy_version", "policy_version")]:
                    self.assertEqual(current[new_key], earlier[old_key])

    def test_always_ready_batches_reduce_to_stage_model(self):
        for compute, optimizer, push, pull, mode in product(
            (1, 3), (0, 1), (0, 1, 3), (0, 2), MODES
        ):
            settings = Settings(groups=3, workers=3, generation_time=1, slow_group=-1,
                                compute_time=compute, optimizer_time=optimizer,
                                push_time=push, pull_time=pull)
            result = simulate(settings, 3, mode)
            staged = stage_simulate(StageSettings(3, compute, optimizer, push, pull), mode)
            self.assertEqual(result["simulated_seconds"], staged["simulated_seconds"] + 1)
            for row, reference in zip(result["trace"], staged["trace"]):
                for key in ("compute_start", "compute_end", "optimizer_start", "optimizer_end",
                            "publish_start", "push_end", "pull_end"):
                    self.assertEqual(row[key], reference[key] + 1)

    def test_resources_versions_dependencies_and_accounting(self):
        for groups, workers, target, mode, window, push, pull, optimizer in product(
            (1, 3, 24), (1, 3), (0, 1, 3), MODES, (0, 1), (0, 1, 3), (0, 2), (0, 1)
        ):
            with self.subTest(groups=groups, workers=workers, target=target, mode=mode,
                              window=window, push=push, pull=pull, optimizer=optimizer):
                settings = Settings(groups=groups, workers=workers, window_groups=window,
                                    push_time=push, pull_time=pull, optimizer_time=optimizer)
                result = simulate(settings, target, mode)
                trace = result["trace"]
                self.assertEqual(sorted(row["group_id"] for row in trace), list(range(groups)))
                self.assertLessEqual(result["peak_active"], target + 1)
                self.assertEqual(result["simulated_seconds"], trace[-1]["pull_end"])
                self.assertEqual(result["simulated_seconds"],
                                 groups * (1 + optimizer) + result["batch_wait_seconds"]
                                 + result["optimizer_wait_seconds"] + result["publish_wait_seconds"]
                                 + result["inline_push_seconds"] + result["final_drain_seconds"])
                for index, row in enumerate(trace):
                    self.assertGreaterEqual(row["compute_start"], row["generation_end"])
                    self.assertEqual(row["policy_age"], index - row["policy_version"])
                    self.assertGreaterEqual(row["policy_age"], 0)
                    visible = sum(other["pull_end"] <= row["generation_start"] for other in trace)
                    self.assertEqual(row["policy_version"], visible)
                    self.assertGreaterEqual(row["batch_wait"], 0)
                    self.assertEqual(row["compute_end"] - row["compute_start"], 1)
                    self.assertEqual(row["optimizer_end"] - row["optimizer_start"], optimizer)
                    self.assertEqual(row["push_end"] - row["publish_start"], push)
                    self.assertEqual(row["pull_end"] - row["push_end"], pull)
                    if index:
                        previous = trace[index - 1]
                        self.assertGreaterEqual(row["compute_start"], previous["optimizer_end"])
                        self.assertGreaterEqual(row["optimizer_start"], previous["push_end"])
                        self.assertGreaterEqual(row["publish_start"], previous["pull_end"])
                        if mode == "combined":
                            self.assertGreaterEqual(row["optimizer_start"], previous["pull_end"])
                        if mode == "inline_push":
                            self.assertGreaterEqual(row["compute_start"], previous["push_end"])
                for end_key, limit in [("generation_end", workers), ("pull_end", target + 1)]:
                    events = sorted(event for row in trace for event in
                                    [(row["generation_start"], 1), (row[end_key], -1)])
                    active = 0
                    for _, delta in events:
                        active += delta
                        self.assertGreaterEqual(active, 0)
                        self.assertLessEqual(active, limit)
                    self.assertEqual(active, 0)

    def test_invalid_inputs(self):
        for key, value in [("groups", 0), ("workers", 0), ("compute_time", 0),
                           ("generation_time", 0), ("optimizer_time", -1), ("push_time", -1),
                           ("pull_time", -1), ("window_groups", -1), ("slow_multiplier", 0),
                           ("slow_group", 24)]:
            with self.assertRaises(ValueError):
                simulate(replace(Settings(), **{key: value}), 1, "split")
        for target, mode in [(-1, "split"), (0, "invalid")]:
            with self.assertRaises(ValueError):
                simulate(Settings(), target, mode)


if __name__ == "__main__":
    unittest.main()
