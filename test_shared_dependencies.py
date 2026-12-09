"""Dependency completion, reusable slots and conservation under sharing."""

from fractions import Fraction as F
from itertools import product
import unittest

from simulate_shared_rate import simulate
from simulate_shared_slots import pipeline


class SharedDependencyTests(unittest.TestCase):
    def test_hand_slot_timeline(self):
        single = pipeline(slots=1)
        double = pipeline(slots=2)
        self.assertEqual([r["copy_end"] for r in single["groups"]], [8, 16, 24])
        self.assertEqual([r["compute_start"] for r in double["groups"]], [0, 0, 16])
        self.assertEqual([r["copy_end"] for r in double["groups"]], [16, 16, 24])
        self.assertEqual(single["makespan"], double["makespan"])

    def test_zero_work_dependency_and_release(self):
        result = simulate([("a", 0, 2), ("zero", 0, 0), ("b", 5, 1)],
                          dependencies={"zero": {"a"}, "b": {"zero"}})
        self.assertEqual(result["finished"], {"a": 2, "zero": 2, "b": 6})
        self.assertEqual(result["started"]["b"], 5)
        for deps in ({"a": {"missing"}}, {"missing": {"a"}},
                     {"a": {"a"}}, {"a": {"b"}, "b": {"a"}}):
            with self.assertRaises(ValueError):
                simulate([("a", 0, 1), ("b", 0, 1)], dependencies=deps)

    def test_grid_lifetimes_and_work(self):
        for groups, slots, compute, copy, capacity in product(
            (1, 3, 8), (1, 2, 3), (0, 2, 6), (0, 1, 2), (F(1, 2), F(1), F(2))
        ):
            result = pipeline(groups, slots, compute, copy, capacity)
            ledger = {name: F(0) for name in result["finished"]}
            for segment in result["segments"]:
                self.assertGreater(segment["end"], segment["start"])
                self.assertEqual(segment["rate"] * len(segment["tasks"]), capacity)
                for name in segment["tasks"]:
                    ledger[name] += (segment["end"] - segment["start"]) * segment["rate"]
            for index, row in enumerate(result["groups"]):
                self.assertEqual(ledger[f"compute-{index}"], compute)
                self.assertEqual(ledger[f"copy-{index}"], copy)
                self.assertGreaterEqual(row["copy_start"], row["compute_end"])
                if index >= slots:
                    self.assertGreaterEqual(row["compute_start"],
                                            result["groups"][index - slots]["copy_end"])
            self.assertEqual(result["busy_time"] * capacity, groups * (compute + copy))


if __name__ == "__main__":
    unittest.main()
