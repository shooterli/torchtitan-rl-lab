"""Closed-form finishes and exact service conservation for sharing events."""

from fractions import Fraction as F
from itertools import product
import unittest

from simulate_shared_rate import simulate


class SharedRateTests(unittest.TestCase):
    def test_hand_timeline(self):
        result = simulate([("compute", 0, 6), ("push", 2, 2)])
        self.assertEqual(result["finished"], {"push": 6, "compute": 8})
        self.assertEqual([(s["start"], s["end"], s["rate"]) for s in result["segments"]],
                         [(0, 2, 1), (2, 6, F(1, 2)), (6, 8, 1)])
        same = simulate([("a", 0, 2), ("b", 0, 2), ("c", 0, 2)])
        self.assertEqual(set(same["finished"].values()), {6})

    def test_idle_and_zero_work(self):
        result = simulate([("a", 0, 6), ("b", 8, 2), ("zero", 6, 0)])
        self.assertEqual(result["makespan"], 10)
        self.assertEqual(result["busy_time"], 8)
        self.assertEqual(result["finished"]["zero"], 6)
        self.assertEqual(simulate([("zero", 5, 0)])["busy_time"], 0)

    def test_work_conservation_grid(self):
        for release, compute, push, capacity in product((0, 2, 8), (1, 6), (0, 2, 5),
                                                        (F(1, 2), F(1), F(2))):
            jobs = [("compute", 0, compute), ("push", release, push)]
            result = simulate(jobs, capacity)
            ledger = dict(compute=F(0), push=F(0))
            for s in result["segments"]:
                self.assertGreater(s["end"], s["start"])
                self.assertEqual(s["rate"] * len(s["tasks"]), capacity)
                for name in s["tasks"]:
                    ledger[name] += (s["end"] - s["start"]) * s["rate"]
            self.assertEqual(ledger, dict(compute=compute, push=push))
            self.assertEqual(result["busy_time"] * capacity, compute + push)
            self.assertGreaterEqual(result["makespan"], F(compute + push) / capacity)
            for name, start, work in jobs:
                self.assertGreaterEqual(result["finished"][name], start + F(work) / capacity)

    def test_invalid_inputs(self):
        for jobs, capacity in [([], 1), ([("a", 0, 1)], 0),
                               ([("a", -1, 1)], 1), ([("a", 0, -1)], 1),
                               ([("a", 0, 1), ("a", 1, 2)], 1)]:
            with self.assertRaises(ValueError):
                simulate(jobs, capacity)


if __name__ == "__main__":
    unittest.main()
