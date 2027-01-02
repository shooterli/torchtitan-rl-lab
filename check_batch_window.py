"""Replay the first trainable batch against a pinned TitanRL work buffer."""

import argparse
import asyncio
import collections
import heapq
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import check_group_versions as groups
from check_decision_burst import trace


REV = "c440e982a41d28f1fd1b5410715a17730180766d"
BLOBS = {"controller/work_buffer.py": "ca5cc34407e560b03fa6458e2876073229f24fe6"}
METHODS = {"RolloutGroupWorkBuffer": {
    "__init__", "_has_active_slot_available", "wait_for_slot", "add_work", "claim_next",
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


async def drive(api, times, size, window, consume, delays):
    """Consume completed IDs until the batch fills, refilling in release order."""
    assert all(delay > 0 for delay in delays)
    buf = api.RolloutGroupWorkBuffer(None, max_active_rollout_groups=len(times),
                                    window_size=window)
    buf._condition = VirtualCondition()
    for i in range(len(times)):
        await buf.add_work(api.RolloutGroupWork(group_id=i, sample=None))
    for i in range(len(times)):
        work = await buf.claim_next()
        assert work.group_id == i
    batch = []
    releases = []
    events = [(finish, i) for i, finish in enumerate(times)]
    heapq.heapify(events)
    while events:
        tick = events[0][0]
        while events and events[0][0] == tick:
            _, i = heapq.heappop(events)
            await buf.finalize_work(NS(group_id=i))
        while len(batch) < size:
            try:
                group = await buf.take_finalized()
            except AwaitCompletion:
                break
            if not consume(group.group_id):
                index = len(releases)
                assert buf._has_active_slot_available() == (index > len(delays))
                releases.append((tick, group.group_id))
                await buf.release_active_groups(1, reason="untrainable_group")
                if index < len(delays):
                    available = await buf.wait_for_slot()
                    assert available
                    new_id = len(times) + index
                    await buf.add_work(api.RolloutGroupWork(group_id=new_id, sample=None))
                    replacement = await buf.claim_next()
                    assert replacement.group_id == new_id
                    heapq.heappush(events, (tick + delays[index], new_id))
            else:
                batch.append((tick, group.group_id))
        if len(batch) == size:
            unfilled = max(0, len(releases) - len(delays))
            assert buf._active_rollout_groups == len(times) - unfilled
            return batch, releases
    raise AssertionError("ran out of groups before the batch was ready")


async def run_buffer(api, times, size, window, filtered, refill_delay=None):
    delays = () if refill_delay is None else (refill_delay,)
    batch, releases = await drive(api, times, size, window, lambda i: i != filtered, delays)
    assert len(releases) <= 1
    return batch, releases[0][0] if releases else None


async def replay(api, times, size, window, filtered):
    batch, _ = await run_buffer(api, times, size, window, filtered)
    return batch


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


async def compare(api, times, window, filtered, delays):
    """Check one release and the replacement against a static eligibility calculation."""
    capacity = len(times)
    original = predict(times, capacity, window, None)
    valid = [pair for pair in original if pair[1] != filtered][:2]
    empty = next(pair for pair in original if pair[1] == filtered)
    # An empty group tied with the second valid group is taken only if its ID is lower.
    release = empty[0] if empty < valid[-1] else None
    baseline = await run_buffer(api, times, 2, window, filtered)
    assert baseline == (valid, release), (times, window, filtered, baseline)
    first, second = (tick for tick, _ in valid)
    # The new ID must wait for every original ID at or below capacity - W.
    head_gate = (max(times[:capacity - window + 1])
                 if window is not None and window <= capacity else 0)
    for delay in delays:
        batch, actual_release = await run_buffer(api, times, 2, window, filtered, delay)
        assert actual_release == release
        eligible = max(release + delay, head_gate) if release is not None else float("inf")
        expected = sorted([*valid, (eligible, capacity)])[:2]
        assert batch == expected, (times, window, filtered, delay, batch, expected)
        joined = any(i == capacity for _, i in batch)
        gain = second - batch[-1][0]
        assert joined == (eligible < second)
        assert gain == second - min(second, max(first, eligible))
        if window is not None and window <= capacity - 2:
            assert not joined
        yield release, batch, joined, gain


async def refill_suite(api):
    examples = [
        ((21, 18, 13, 14, 15, 16), 2, 2),
        ((14, 18, 13, 19, 20, 21), 2, 2),
        ((21, 18, 13, 18, 19, 20), 2, 2),
        ((15, 18, 19, 20, 13, 21), 4, 1),
    ]
    for times, filtered, cost in examples:
        for window in (4, 6, 8):
            async for release, batch, _, gain in compare(api, times, window, filtered, (cost,)):
                print(f"{times} W={window} empty={filtered} release={release} "
                      f"batch={batch} gain={gain}")

    for window in (2, 4, 6, 8, None):
        totals = collections.Counter()
        for times, filtered in product(product((1, 2, 4), repeat=6), range(6)):
            async for release, _, joined, gain in compare(api, times, window, filtered, (1, 2)):
                totals["cases"] += 1
                totals["refilled"] += int(release is not None)
                totals["joined"] += int(joined)
                totals["earlier"] += int(gain > 0)
        assert totals["cases"] == 8748
        print(f"W={window}: {dict(totals)}")
    print("PASS: 43,740 refill comparisons with 21,870 baselines, plus 12 examples.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rl-dir", type=Path, help="pinned torchtitan/rl directory")
    parser.add_argument("--refill", action="store_true",
                        help="replace one filtered group and compare first-batch membership")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so checks are enabled")
    api = groups.load(
        args.rl_dir, revision=REV, blobs=BLOBS, methods=METHODS,
        types={"_RolloutGroupWorkState", "RolloutGroupWork"},
        bindings=dict(collections=collections,
                      sl=NS(log_trace_span=trace, log_trace_scalar=lambda value: None)),
    )
    asyncio.run(refill_suite(api) if args.refill else suite(api))


if __name__ == "__main__":
    main()
