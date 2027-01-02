"""Replay two filtering stages, slot refills and metric collection before packing."""

import argparse
import asyncio
import collections
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace as NS

import check_batch_window as window
import check_zero_advantage as zero


def load(root, name):
    api = zero.load(root, name)
    rev, _ = zero.PINS[name]
    buffer = window.groups.load(
        root / name if root else None, revision=rev, blobs=window.BLOBS,
        methods=window.METHODS, types={"_RolloutGroupWorkState", "RolloutGroupWork"},
        bindings=dict(collections=collections,
                      sl=NS(log_trace_span=window.trace, log_trace_scalar=lambda value: None)),
    )
    samples = api.TrainingSampleBuilder()
    samples.config = NS(drop_zero_std_reward_groups=True)
    # Reuse immutable sample inputs. The length filter replaces the group on a drop.
    inputs = {}
    for i, pattern in product(range(8), ("NNN", "LLL", "VVN")):
        rollouts = [zero.rollout(j, code) for j, code in enumerate(pattern)]
        for rollout in rollouts:
            rollout.group_id = i
        source = NS(group_id=i, metrics=[], rollouts=rollouts)
        inputs[i, pattern] = samples.build_from_group(rollout_group=source)
    return NS(buffer=buffer, api=api, inputs=inputs, name=name)


def predict(times, width, empty, delays):
    """Insert each replacement only if its release precedes the current batch cutoff."""
    times = list(times)
    releases = []
    for index in range(len(delays) + 1):
        order = window.predict(times, len(times), width, None)
        batch = [pair for pair in order if pair[1] not in empty][:2]
        releases = [pair for pair in order if pair[1] in empty and pair < batch[-1]]
        if index >= len(releases) or index == len(delays):
            break
        times.append(releases[index][0] + delays[index])
    return batch, releases


async def replay(ctx, times, width, empty, delays, expected):
    builder = ctx.api.TrainingBatchBuilder()
    builder.seq_len, builder._per_sample_pad_multiple = 3, 1
    builder._num_prompts_per_train_step = 2
    builder._groups_for_next_batch = []
    builder._num_consecutive_zero_output_groups = 0
    builder._rdma_min_tensor_bytes = None
    # Stop exactly at _take_groups, before tensor assignment and packing.
    builder._pack_one_training_batch = builder._take_groups
    outputs = []
    patterns = {empty[0]: "NNN", empty[1]: "LLL"}

    def consume(i):
        group = ctx.inputs[i, patterns.get(i, "VVN")]
        result, trainable = builder.add_training_samples(training_sample_group=group)
        assert trainable == (i not in empty)
        if result is not None:
            outputs.append(result)
        return trainable

    observed = await window.drive(ctx.buffer, times, 2, width, consume, delays)
    assert observed == expected, (times, width, empty, delays, observed, expected)
    batch, releases = observed
    (samples, metrics, count, metric_only, ids), = outputs
    assert (count, metric_only) == (2, len(releases))
    assert ids == sorted(i for _, i in batch + releases)
    assert [(s.rollout_id.group_id, s.rollout_id.rollout_id) for s in samples] == [
        (i, j) for i in sorted(i for _, i in batch) for j in (0, 1)]
    records = [m.value for m in metrics if m.key == zero.KEY]
    assert len(records) == len(ids)
    oversized = int(empty[1] in ids)
    reference = ((len(ids), 3 * len(ids)) if ctx.name == "main"
                 else (oversized, 4 + 3 * oversized))
    total = (sum(r.value for r in records), sum(r.count for r in records))
    assert total == reference, (ctx.name, ids, total, reference)
    assert ctx.api.m.Mean.reduce(records)["mean"] == reference[0] / reference[1]
    return reference


async def suite(contexts):
    async def check(times, width, empty, delays):
        expected = predict(times, width, empty, delays)
        counts = [await replay(ctx, times, width, empty, delays, expected) for ctx in contexts]
        return expected[0], expected[1], counts

    for width in (2, 4, 6, 8):
        example = await check((1, 2, 3, 9, 10, 11), width, (0, 1), (3, 1))
        print(f"W={width}: batch, releases, counts={example}")

    # The first refill can finish the batch before the length-filtered group arrives.
    for delays in ((), (1, 2)):
        example = await check((1, 5, 1, 5, 5, 5), 8, (0, 1), delays)
        print(f"W=8 delays={delays}: batch, releases, counts={example}")

    for width in (2, 4, 6, 8):
        stats = collections.Counter()
        for times, empty in product(product((1, 5), repeat=6), combinations(range(6), 2)):
            baseline, original, before = await check(times, width, empty, ())
            for delays in product((1, 2), repeat=2):
                batch, releases, after = await check(times, width, empty, delays)
                assert batch[-1][0] <= baseline[-1][0]
                assert releases == original[:len(releases)]
                ids = {i for _, i in batch}
                stats["cases"] += 1
                stats["pr_counts_changed"] += before[1] != after[1]
                stats["two_releases"] += len(releases) == 2
                stats["id6"] += 6 in ids
                stats["id7"] += 7 in ids
                stats["earlier"] += batch[-1][0] < baseline[-1][0]
        assert stats["cases"] == 3840
        if width <= 4:
            assert not stats["id7"]
        if width == 2:
            assert not stats["id6"]
        print(f"W={width}: {dict(stats)}")
    print("PASS: 15,360 refill cases, 3,840 baselines and six examples per snapshot.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="offline parent of main/ and pr/ RL trees")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so checks are enabled")
    asyncio.run(suite([load(args.root, name) for name in ("main", "pr")]))


if __name__ == "__main__":
    main()
