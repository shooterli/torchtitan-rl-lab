"""Check one bounded design-only experiment manifest; never launch training."""

import argparse
import json
from pathlib import Path


UPSTREAM = "cdc707a8032d7aea46b50123c5b7e29fdadc17f1"
PENDING = {"model_and_tokenizer_revision", "dataset_and_seed_manifest",
           "compatible_recipe_and_batch_settings", "hardware_topology_and_placement",
           "environment_lock", "resolved_configs_and_startup_logs", "gpu_measurements"}


def validate(plan):
    if set(plan) != {"study", "status", "upstream_sha", "common", "arms", "pending_evidence"}:
        raise ValueError("unknown or missing manifest fields")
    if plan["status"] != "design_only" or plan["study"] != "native-cap-page-rollout":
        raise ValueError("this validator covers the named design-only study")
    if plan["upstream_sha"] != UPSTREAM:
        raise ValueError("upstream must be the checked common cap/page revision")
    common = plan["common"]
    if set(common) != {"model", "dataset", "engine", "max_num_batched_tokens",
                       "generator_max_num_seqs", "generator_cap_field", "flash_impl",
                       "planned_device_capability", "batch_invariant", "expected_kv_page_tokens"}:
        raise ValueError("unknown or missing common conditions")
    if common["engine"] != "vllm" or common["generator_cap_field"] != "generator.max_num_seqs":
        raise ValueError("wrong engine or cap field for this plan")
    budget, cap = common["max_num_batched_tokens"], common["generator_max_num_seqs"]
    if type(budget) is not int or budget != 2048 or type(cap) is not int or not 32 <= cap <= budget:
        raise ValueError("this plan uses a 2048-token budget and integer cap in [32, 2048]")
    if (common["flash_impl"] != "FA4" or common["planned_device_capability"] != [10, 0]
            or common["batch_invariant"] is not False or common["expected_kv_page_tokens"] != 128):
        raise ValueError("page assumptions must match the checked FA4 major-10 non-invariant profile")
    arms = plan["arms"]
    if len(arms) != 2 or any(set(arm) != {"name", "target_offpolicy_steps"} for arm in arms):
        raise ValueError("each arm may vary only its name and rollout target")
    if {arm["name"] for arm in arms} != {"sync", "overlap"}:
        raise ValueError("expected the sync/overlap pair")
    by_name = {arm["name"]: arm["target_offpolicy_steps"] for arm in arms}
    if any(type(value) is not int for value in by_name.values()) or by_name != {"sync": 0, "overlap": 1}:
        raise ValueError("the declared comparison must be target 0 versus 1")
    evidence = plan["pending_evidence"]
    if set(evidence) != PENDING or any(value is not None for value in evidence.values()):
        raise ValueError("this draft must list unresolved evidence explicitly; it certifies no execution")
    return sorted(evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path,
                        default=Path(__file__).parent / "experiments/native_cap_page_plan.json")
    args = parser.parse_args()
    try:
        pending = validate(json.loads(args.manifest.read_text()))
    except (KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print("PASS: design consistency only; recipe compatibility and execution are unverified.")
    print("Unresolved evidence: " + ", ".join(pending))


if __name__ == "__main__":
    main()
