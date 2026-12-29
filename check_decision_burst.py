"""Run pinned TitanRL engine decisions with a single-rank virtual step clock."""

import argparse
import asyncio
from collections import Counter, defaultdict
from concurrent.futures import Future
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from typing import NamedTuple

import check_group_versions as groups


REV = "716a70c5eb2a45e6eb6c529ea023efc58d530c68"
BLOBS = {k: v for k, v in groups.BLOBS.items() if k.startswith("generator/")}
METHODS = {
    "EngineLoop": {"_run", "_decide_next_action"},
    "RequestDispatcher": groups.METHODS["RequestDispatcher"] | {"process_finished_requests"},
}
PAUSE = 3
EXAMPLES = {(7, 4, 4), (7, 5, 4), (12, 4, 4), (12, 5, 4), (12, 5, 16)}


class Outcome(NamedTuple):
    load_start: int
    b_admit: int
    a_finish: int
    b_finish: int
    a_versions: tuple[int, int]
    b_versions: tuple[int, int]


class ClockEngine:
    """One unit per active request, unless recomputation occupies the step."""

    def __init__(self, work, queue, messages):
        self.work = work
        self.queue, self.messages = queue, messages
        self.now = 0
        self.rebuild = self.block_all = 0
        self.admitted, self.remaining, self.finished = {}, {}, {}

    def release_sessions(self, sessions, groups):
        assert not sessions and not groups

    def add_requests(self, requests):
        for request in requests:
            key = request.request_id
            assert key not in self.admitted
            self.admitted[key] = self.now
            self.remaining[key] = self.work[key]
        return []

    def has_unfinished_requests(self):
        return bool(self.remaining)

    def step(self):
        self.now += 1
        for msg in self.messages.pop(self.now, ()):
            self.queue.put_nowait(msg)
        if self.block_all:
            self.block_all -= 1
            self.rebuild -= 1
            return []
        done = []
        for key in list(self.remaining):
            if key == "A" and self.rebuild:
                self.rebuild -= 1
                continue
            self.remaining[key] -= 1
            if not self.remaining[key]:
                del self.remaining[key]
                self.finished[key] = self.now
                done.append(NS(request_id=key, metrics_inputs=None, token_ids=[42],
                               token_logprobs=[-0.5], topk_token_ids=None,
                               topk_logprobs=None, finish_reason="stop"))
        return done


async def run_case(api, work, arrival, burst, hot, *, b_arrival, b_work, load_first=False,
                   recompute=None):
    # Messages are injected during steps, before any load can pause the clock.
    assert 1 <= b_arrival <= arrival <= work and burst > 0 and b_work > 0
    q = asyncio.Queue()

    def message(key):
        req = NS(request_id=key, group_id=key)
        return api.GenerationMessage(engine_request=req, reply=Future())

    a, b = message("A"), message("B")
    update = api.ModelStateDictLoadMessage(version=8, drain=not hot, reply=Future())
    q.put_nowait(a)
    messages = defaultdict(list)
    for msg in ([update, b] if load_first else [b, update]):
        messages[arrival if msg is update else b_arrival].append(msg)
    engine = ClockEngine({"A": work, "B": b_work}, q, messages)

    # Both generations may finish before the pending load. A premature CLOSE
    # would preempt the load, so wait for all three replies in either order.
    replies = (a.reply, b.reply, update.reply)

    def close_if_done(_):
        if all(reply.done() for reply in replies):
            q.put_nowait(api.CloseMessage())

    for reply in replies:
        reply.add_done_callback(close_if_done)

    dispatcher = api.RequestDispatcher()
    dispatcher._rank = dispatcher._tp_rank = dispatcher.dp_rank = 0
    dispatcher._dp_degree, dispatcher._rank0_dp_router = 1, None
    dispatcher._rank0_outstanding_generations = {}
    dispatcher.setup = lambda callback: None
    loop = api.EngineLoop()
    loop._rank, loop._broadcast_group = 0, None
    loop._rank0_result_drain_failure = loop._rank0_result_drain_failed = None
    loop._request_dispatcher, loop._engine, loop._queue = dispatcher, engine, q
    loop._max_engine_steps_between_decisions = burst
    loop._reset_kv_cache_on_model_state_dict_load = recompute is not None
    loop._group_min_policy_versions = {}
    loop.policy_version = 7
    starts = []

    async def install(version):
        starts.append(engine.now)
        engine.now += PAUSE
        loop.policy_version = version
        if recompute is not None:
            # Only model B waiting for the load. A may already have finished.
            assert "B" not in engine.admitted
            if "A" in engine.remaining:
                engine.rebuild, engine.block_all = recompute
                assert 0 <= engine.block_all <= engine.rebuild

    async def release():
        pass

    loop._load_model_state_dict, loop._release_resources = install, release
    await loop._run()
    assert not messages and q.empty() and not dispatcher.rank0_num_outstanding_generations()
    assert update.reply.result(timeout=0) is None
    assert engine.rebuild == engine.block_all == 0
    start, = starts
    spans = []
    for msg in (a, b):
        result = msg.reply.result(timeout=0)
        spans.append((result.min_policy_version, result.max_policy_version))
    return Outcome(start, engine.admitted["B"], engine.finished["A"],
                   engine.finished["B"], *spans)


async def replay(api, work, arrival, burst, hot, load_first):
    result = await run_case(api, work, arrival, burst, hot, b_arrival=arrival,
                            b_work=1, load_first=load_first)
    return (result.load_start, result.b_admit - arrival, result.a_finish,
            result.a_versions, result.b_versions)


async def suite(api):
    count = missed = eligible = 0
    bursts = (*range(1, 9), 16)
    for work in range(1, 21):
        for arrival, burst, hot, first in product(range(1, work + 1), bursts,
                                                  (False, True), (False, True)):
            observed = await replay(api, work, arrival, burst, hot, first)
            boundary = ((arrival + burst - 1) // burst) * burst
            start = min(work, boundary) if hot else work
            spans_load = start < work
            expected = (start, start + PAUSE - arrival, work + PAUSE * spans_load,
                        (7, 8 if spans_load else 7), (8, 8))
            assert observed == expected, (work, arrival, burst, hot, first, observed, expected)
            if first and hot and arrival < work:
                eligible += 1
                missed += not spans_load
            if first and (work, arrival, burst) in EXAMPLES:
                print(f"R={work} P={arrival} K={burst} hot={hot}: {observed}")
            count += 1
    print(f"PASS: {count} replays. Hot swap missed A in {missed}/{eligible} distinct P<R cases.")


def predict(work, arrival, burst, hot, b_arrival, b_work):
    """Closed form for a fresh B, one load and no work after generation."""
    def boundary(t):
        return (t + burst - 1) // burst * burst

    candidate = boundary(b_arrival)
    early = candidate < arrival
    # Without a load, an already admitted B can outlive A and keep the
    # burst running. An unadmitted B cannot extend it.
    end = max(work, candidate + b_work) if early else work
    start = min(end, boundary(arrival)) if hot else end
    admit = candidate if early else start + PAUSE
    a_crosses = work > start
    b_crosses = early and admit + b_work > start
    return Outcome(start, admit, work + PAUSE * a_crosses,
                   admit + b_work + PAUSE * b_crosses,
                   (7, 8 if a_crosses else 7),
                   (7 if early else 8, 7 if early and not b_crosses else 8))


async def early_suite(api):
    counts = Counter()
    finishes = Counter()
    examples = {(12, 4, 6, 4, 5), (12, 5, 6, 4, 5),
                (7, 4, 6, 4, 5), (12, 4, 6, 4, 4)}
    for work in range(2, 13):
        for arrival in range(2, work + 1):
            for b_arrival, burst, b_work in product(range(1, arrival), (1, 2, 3, 4, 8, 16),
                                                     (1, 4, 5, 10)):
                case = (work, b_arrival, arrival, burst, b_work)
                pair = []
                for hot in (False, True):
                    observed = await run_case(api, work, arrival, burst, hot,
                                              b_arrival=b_arrival, b_work=b_work)
                    expected = predict(work, arrival, burst, hot, b_arrival, b_work)
                    assert observed == expected, (case, hot, observed, expected)
                    pair.append(observed)
                    counts[hot, observed.b_versions] += 1
                    if case in examples:
                        print(f"R,J,P,K,W={case} hot={hot}: {observed}")
                drain, swap = pair
                assert drain.b_versions[0] == swap.b_versions[0]
                delta = swap.b_finish - drain.b_finish
                if swap.b_versions == (7, 8):
                    assert delta == PAUSE
                elif swap.b_versions == (7, 7):
                    assert delta == 0
                else:
                    assert delta <= 0
                finishes["earlier" if delta < 0 else "later" if delta > 0 else "same"] += 1
    assert sum(finishes.values()) == 6864
    print("B finish under hot swap vs drain:", dict(finishes))
    for hot in (False, True):
        print(f"hot={hot}", {span: counts[hot, span] for span in [(7, 7), (7, 8), (8, 8)]})
    print(f"PASS: {sum(counts.values())} early-arrival replays.")


async def recompute_suite(api):
    """Compare B latency and pair makespan when A must rebuild its KV."""
    outcomes = Counter()
    pair_later = 0
    # B at step 5 and load at step 6 are seen together for all three bursts.
    for burst, left, b_work in product((2, 4, 8), range(9), (1, 4, 5, 8, 10)):
        start = (6 + burst - 1) // burst * burst
        work = start + left
        drain = await run_case(api, work, 6, burst, False, b_arrival=5, b_work=b_work,
                               recompute=(10, 10))
        # No active request at a drained load, even with a nonzero cost.
        assert drain == Outcome(work, work + PAUSE, work, work + PAUSE + b_work,
                                (7, 7), (8, 8)), drain
        for cost in range(11):
            for blocked in range(cost + 1):
                swap = await run_case(api, work, 6, burst, True, b_arrival=5, b_work=b_work,
                                      recompute=(cost, blocked))
                admit = start + PAUSE
                expected = Outcome(start, admit, work + (PAUSE + cost if left else 0),
                                   admit + b_work + (blocked if left else 0),
                                   (7, 8 if left else 7), (8, 8))
                case = (burst, left, b_work, cost, blocked)
                assert swap == expected, (case, swap, expected)
                b_gain = drain.b_finish - swap.b_finish
                pair_gain = drain.b_finish - max(swap.a_finish, swap.b_finish)
                assert b_gain == (left - blocked if left else 0)
                assert pair_gain == (min(b_gain, b_work - cost) if left else 0)
                outcomes[b_gain > 0, pair_gain > 0] += 1
                pair_later += int(b_gain > 0 and pair_gain < 0)
                if case[:3] == (4, 4, 5) and (cost, blocked) in (
                    (0, 0), (4, 4), (5, 5), (6, 2), (6, 0)
                ):
                    print(f"cost={cost} blocked={blocked}: A={swap.a_finish} B={swap.b_finish} "
                          f"B gain={b_gain} pair gain={pair_gain}")
    assert sum(outcomes.values()) == 8910 and not outcomes[False, True]
    print("Both B and pair earlier:", outcomes[True, True])
    print("Only B earlier:", outcomes[True, False], "including pair later:", pair_later)
    print("PASS: 8,910 hot swaps and 135 drain baselines.")


@contextmanager
def trace(name):
    yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rl-dir", type=Path, help="pinned torchtitan/rl directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--early", action="store_true",
                      help="enqueue B before the update and vary its lifetime")
    mode.add_argument("--recompute", action="store_true",
                      help="vary A's KV recomputation cost and interference with B")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so checks are enabled")
    # Preserve the loop, including the step limit and early exit. Stub only the
    # single-rank broadcast, tracing, engine, loading and resource lifecycle.
    bindings = dict(sl=NS(log_trace_span=trace),
                    dist=NS(broadcast_object_list=lambda *args, **kwargs: None),
                    torch=NS(device=str))
    api = groups.load(args.rl_dir, revision=REV, blobs=BLOBS, methods=METHODS,
                      bindings=bindings)
    check = early_suite if args.early else suite
    if args.recompute:
        check = recompute_suite
    asyncio.run(asyncio.wait_for(check(api), timeout=90))


if __name__ == "__main__":
    main()
