"""Compare rollout denominators before and after TitanRL's two sample filters."""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
import math
from pathlib import Path
import statistics
from types import SimpleNamespace as NS

import check_group_versions as groups


PINS = {
    "main": ("ace930cca935696c234e1e93e7784cd435949956", "362a652c495123f52bddf27cf91be6ba099a59bc"),
    "pr": ("2079130a0d475c8a766c0f59d6c0b8be97288018", "f1b527aac939d045ec9d3431a6170107450e445c"),
}
METRICS = {"observability/metrics/types.py": "9d4e027928572385cec4e88deb5c20ed6cf8ede0"}
BATCH = "64c3b4d422023c1be08818524ec935a27b38598c"
KEY = "training_sample_builder/zero_advantage_frac"
LOGPROBS = {"V": [-0.5], "N": [math.nan], "M": [math.nan, -0.5], "L": [-0.5] * 4}
ADVANTAGES = (0.5, -0.5, 0.0)


def load(root, name):
    rev, sample_blob = PINS[name]
    directory = root / name if root else None
    metrics = groups.load(
        directory, revision=rev, blobs=METRICS, methods={},
        types={"Mean", "Min", "Max", "Sum", "SummaryStats", "Metric"},
        bindings=dict(MetricValue=object, math=math),
    )
    return groups.load(
        directory, revision=rev,
        blobs={"trainer/training_sample_builder.py": sample_blob,
               "trainer/training_batch_builder.py": BATCH},
        types={"TrainingSampleGroup", "TrainingSample", "_SampleInProgress",
               "_select_rollouts_to_train", "_has_valid_loss_token"},
        methods={"TrainingSampleBuilder": {"build_from_group", "rollout_to_training_samples"},
                 "TrainingBatchBuilder": {"add_training_samples", "num_tokens_to_pack",
                                          "_record_untrainable_groups", "_take_groups"}},
        bindings=dict(m=metrics, Counter=Counter, math=math, statistics=statistics,
                      _MAX_CONSECUTIVE_UNTRAINABLE_BATCHES=10,
                      replace=replace, logger=NS(warning=lambda *args: None),
                      round_up=lambda n, multiple: (n + multiple - 1) // multiple * multiple),
    )


def rollout(i, pattern):
    # Distinct first prompt tokens force a new branch for each turn.
    turns = []
    for j, kind in enumerate(pattern):
        probs = LOGPROBS[kind]
        completion = NS(min_policy_version=1, max_policy_version=1,
                        token_ids=[42] * len(probs), token_logprobs=probs)
        turns.append(groups.turn(completion, 0, j + 1))
    return NS(group_id=0, rollout_id=i, turns=turns, status=NS(is_trainable=lambda: True),
              advantage=ADVANTAGES[i], reward=ADVANTAGES[i] + 0.5)


def sample_ids(group):
    return [(s.rollout_id.rollout_id, s.rollout_id.turn_id) for s in group.training_samples]


def tally(ids):
    # The third rollout is the only one with zero advantage.
    unique = {i for i, _ in ids}
    return int(2 in unique), len(unique)


def replay(api, case, expected, packed):
    samples = api.TrainingSampleBuilder()
    samples.config = NS(drop_zero_std_reward_groups=True)
    source = NS(group_id=0, metrics=[], rollouts=[rollout(i, p) for i, p in enumerate(case)])
    group = samples.build_from_group(rollout_group=source)
    assert sample_ids(group) == expected, case
    stats, = [metric.value for metric in group.metrics if metric.key == "advantage"]
    assert stats.count == 3

    # One group with a two-group threshold stops before tensor packing.
    builder = api.TrainingBatchBuilder()
    builder.seq_len, builder._per_sample_pad_multiple = 3, 1
    builder._num_prompts_per_train_step = 2
    builder._groups_for_next_batch = []
    builder._num_consecutive_zero_output_groups = 0
    result = builder.add_training_samples(training_sample_group=group)
    assert result == (None, bool(packed)), case
    pending, = builder._groups_for_next_batch
    assert sample_ids(pending) == packed, case
    record, = [metric.value for metric in pending.metrics if metric.key == KEY]
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="offline parent of main/ and pr/ RL trees")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so checks are enabled")
    base, proposal = (load(args.root, name) for name in ("main", "pr"))
    patterns = list(LOGPROBS) + ["".join(p) for p in product(LOGPROBS, repeat=2)]
    totals = Counter()
    examples = {}
    for case in product(patterns, repeat=3):
        valid = [(i, j) for i, p in enumerate(case) for j, k in enumerate(p) if k != "N"]
        fits = [(i, j) for i, j in valid if case[i][j] != "L"]
        before = replay(base, case, valid, fits)
        after = replay(proposal, case, valid, fits)
        assert (before.value, before.count) == (1, 3), case
        assert (after.value, after.count) == tally(valid), case
        totals["cases"] += 1
        totals["changed_counts"] += tally(valid) != (1, 3)
        totals["later_count_mismatch"] += tally(valid) != tally(fits)
        totals["empty_after_loss"] += not valid
        totals["empty_only_after_length"] += bool(valid) and not fits
        if case in {("V", "N", "VV"), ("V", "V", "N"), ("V", "V", "VN"), ("V", "V", "VV"),
                    ("V", "V", "M"), ("V", "V", "L"), ("N", "N", "N"), ("L", "L", "L")}:
            examples[case] = after
            print(case, "main=(1, 3) pr=", tally(valid), "after length=", tally(fits))
    empty = examples["N", "N", "N"]
    assert math.isnan(proposal.m.Mean.reduce([empty])["mean"])
    assert proposal.m.Mean.reduce([empty, examples["V", "V", "VN"]])["mean"] == 1 / 3
    # Of 20 patterns, two have no finite branch, and six have no fitting one.
    assert totals == dict(cases=20**3, changed_counts=20**3 - 18**3,
                          later_count_mismatch=20**3 - 16**3,
                          empty_after_loss=2**3, empty_only_after_length=6**3 - 2**3)
    print("PASS:", dict(totals))


if __name__ == "__main__":
    main()
