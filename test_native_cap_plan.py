"""Reject experimental confounds and unsupported readiness claims."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from validate_native_cap_plan import PENDING, validate


class NativeCapPlanTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((Path(__file__).parent / "experiments/native_cap_page_plan.json").read_text())

    def test_draft_reports_all_pending_evidence(self):
        self.assertEqual(set(validate(self.plan)), PENDING)

    def test_arm_specific_override_is_a_confounded_pair(self):
        for field, value in [("upstream_sha", "45e33cd"), ("generator_max_num_seqs", 64),
                             ("expected_kv_page_tokens", 16)]:
            plan = deepcopy(self.plan)
            plan["arms"][1][field] = value
            with self.assertRaises(ValueError):
                validate(plan)

    def test_profile_and_cap_boundaries(self):
        changes = [("engine", "sglang"), ("generator_cap_field", "generator_max_num_seqs"),
                   ("generator_max_num_seqs", 31), ("generator_max_num_seqs", 2049),
                   ("generator_max_num_seqs", True), ("expected_kv_page_tokens", 16),
                   ("batch_invariant", True), ("planned_device_capability", [12, 0])]
        for field, value in changes:
            plan = deepcopy(self.plan)
            plan["common"][field] = value
            with self.assertRaises(ValueError):
                validate(plan)
        for cap in (32, 33, 128, 2048):
            plan = deepcopy(self.plan); plan["common"]["generator_max_num_seqs"] = cap
            self.assertEqual(set(validate(plan)), PENDING)

    def test_wrong_revision_targets_and_readiness(self):
        plan = deepcopy(self.plan); plan["common"]["max_num_seq"] = 64
        with self.assertRaises(ValueError): validate(plan)
        plan = deepcopy(self.plan); plan["gpu_passed"] = True
        with self.assertRaises(ValueError): validate(plan)
        plan = deepcopy(self.plan); plan["upstream_sha"] = "45e33cd413b64cb37a7840cfd3c9765d3c639ae1"
        with self.assertRaises(ValueError): validate(plan)
        plan = deepcopy(self.plan); plan["arms"][1]["target_offpolicy_steps"] = 0
        with self.assertRaises(ValueError): validate(plan)
        plan = deepcopy(self.plan); plan["status"] = "ready"
        with self.assertRaises(ValueError): validate(plan)
        plan = deepcopy(self.plan); plan["pending_evidence"]["gpu_measurements"] = "passed"
        with self.assertRaises(ValueError): validate(plan)


if __name__ == "__main__":
    unittest.main()
