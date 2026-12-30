"""Replay the first trainable batch against a pinned TitanRL work buffer."""

import argparse
import asyncio
import collections
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import check_group_versions as groups
from check_decision_burst import trace


REV = "c440e982a41d28f1fd1b5410715a17730180766d"
BLOBS = {"controller/work_buffer.py": "ca5cc34407e560b03fa6458e2876073229f24fe6"}
METHODS = {"RolloutGroupWorkBuffer": {
    "__init__", "_has_active_slot_available", "add_work", "claim_next",
    "finalize_work", "take_finalized", "release_active_groups",
}}


class AwaitCompletion(Exception):
    """A new completion is needed before the consumer can make progress."""


class VirtualCondition(asyncio.Condition):
    async def wait(self):
        # No background workers. Exit the upstream lock, advance the event
        # clock and re-enter take_finalized after all arrivals at the next tick.
        raise AwaitCompletion


def predict(times, size, window, filtered):
    """Assign an eligibility time to each ID without running a queue."""
    eligible = []
    for i, finish in enumerate(times):
        if i == filtered:
            continue
        # Even a filtered older group must finish to unblock a later ID.
        prefix = times[:i - window + 1] if window is not None and i >= window else ()
        eligible.append((max((finish, *prefix)), i))
    return sorted(eligible)[:size]


async def replay(api, times, size, window, filtered):
    buf = api.RolloutGroupWorkBuffer(None, max_active_rollout_groups=len(times),
                                    window_size=window)
    buf._condition = VirtualCondition()
    for i in range(len(times)):
        await buf.add_work(api.RolloutGroupWork(group_id=i, sample=None))
    for i in range(len(times)):
        work = await buf.claim_next()
        assert work.group_id == i
    batch = []
    dropped = 0
    for tick in sorted(set(times)):
        for i, finish in enumerate(times):
            if finish == tick:
                await buf.finalize_work(NS(group_id=i))
        while len(batch) < size:
            try:
                group = await buf.take_finalized()
            except AwaitCompletion:
                break
            if group.group_id == filtered:
                dropped += 1
                await buf.release_active_groups(1, reason="untrainable_group")
            else:
                batch.append((tick, group.group_id))
        if len(batch) == size:
            assert buf._active_rollout_groups == len(times) - dropped
            return batch
    raise AssertionError("ran out of groups before the batch was ready")


async def suite(api):
    for times in [(12, 20, 13, 14, 15, 16), (21, 18, 13, 14, 15, 16)]:
        for size, window, filtered in [(2, 2, None), (2, 4, None), (2, 4, 2),
                                       (3, 3, None), (3, 6, None)]:
            batch = await replay(api, times, size, window, filtered)
            assert batch == predict(times, size, window, filtered)
            print(f"{times[:2]} P={size} W={window} filtered={filtered}: {batch}")

    counts = collections.Counter()
    for times in product((1, 2, 3), repeat=6):
        for size, filtered in product((1, 2, 3), (None, *range(6))):
            ready = []
            for window in (size, 2 * size, None):
                observed = await replay(api, times, size, window, filtered)
                expected = predict(times, size, window, filtered)
                assert observed == expected, (times, size, window, filtered, observed, expected)
                ready.append(observed[-1][0])
            narrow, wide, unlimited = ready
            assert narrow >= wide >= unlimited
            counts["triples"] += 1
            counts[size, "earlier"] += int(wide < narrow)
            counts[size, "still_waiting"] += int(wide > unlimited)
    assert counts["triples"] == 15309
    print(f"PASS: {3 * counts['triples']} grid replays and 10 examples")
    for size in (1, 2, 3):
        print(f"P={size} earlier with two batches: {counts[size, 'earlier']}, "
              f"later than unrestricted: {counts[size, 'still_waiting']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rl-dir", type=Path, help="pinned torchtitan/rl directory")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so checks are enabled")
    api = groups.load(
        args.rl_dir, revision=REV, blobs=BLOBS, methods=METHODS,
        types={"_RolloutGroupWorkState", "RolloutGroupWork"},
        bindings=dict(collections=collections,
                      sl=NS(log_trace_span=trace, log_trace_scalar=lambda value: None)),
    )
    asyncio.run(suite(api))


if __name__ == "__main__":
    main()
