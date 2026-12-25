"""Run pinned TitanRL engine decisions with a single-rank virtual step clock."""

import argparse
import asyncio
from concurrent.futures import Future
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import check_group_versions as groups


REV = "716a70c5eb2a45e6eb6c529ea023efc58d530c68"
BLOBS = {k: v for k, v in groups.BLOBS.items() if k.startswith("generator/")}
METHODS = {
    "EngineLoop": {"_run", "_decide_next_action"},
    "RequestDispatcher": groups.METHODS["RequestDispatcher"] | {"process_finished_requests"},
}
PAUSE = 3
EXAMPLES = {(7, 4, 4), (7, 5, 4), (12, 4, 4), (12, 5, 4), (12, 5, 16)}


class ClockEngine:
    """Each step gives one unit to every active request, with no KV tail."""

    def __init__(self, work, arrival, queue, messages):
        self.work, self.arrival = work, arrival
        self.queue, self.messages = queue, messages
        self.now = 0
        self.admitted, self.remaining, self.finished = {}, {}, {}

    def release_sessions(self, sessions, groups):
        assert not sessions and not groups

    def add_requests(self, requests):
        for request in requests:
            key = request.request_id
            assert key not in self.admitted
            self.admitted[key] = self.now
            self.remaining[key] = self.work if key == "A" else 1
        return []

    def has_unfinished_requests(self):
        return bool(self.remaining)

    def step(self):
        self.now += 1
        if self.now == self.arrival:
            for msg in self.messages:
                self.queue.put_nowait(msg)
        done = []
        for key in list(self.remaining):
            self.remaining[key] -= 1
            if not self.remaining[key]:
                del self.remaining[key]
                self.finished[key] = self.now
                done.append(NS(request_id=key, metrics_inputs=None, token_ids=[42],
                               token_logprobs=[-0.5], topk_token_ids=None,
                               topk_logprobs=None, finish_reason="stop"))
        if len(self.finished) == 2:
            self.queue.put_nowait(self.close)
        return done


async def replay(api, work, arrival, burst, hot, load_first):
    q = asyncio.Queue()

    def message(key):
        req = NS(request_id=key, group_id=key)
        return api.GenerationMessage(engine_request=req, reply=Future())

    a, b = message("A"), message("B")
    update = api.ModelStateDictLoadMessage(version=8, drain=not hot, reply=Future())
    q.put_nowait(a)
    engine = ClockEngine(work, arrival, q, [update, b] if load_first else [b, update])
    engine.close = api.CloseMessage()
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
    loop._reset_kv_cache_on_model_state_dict_load = False
    loop._group_min_policy_versions = {}
    loop.policy_version = 7
    starts = []

    async def install(version):
        starts.append(engine.now)
        engine.now += PAUSE
        loop.policy_version = version

    async def release():
        pass

    loop._load_model_state_dict, loop._release_resources = install, release
    await loop._run()
    assert q.empty() and not dispatcher.rank0_num_outstanding_generations()
    assert update.reply.result(timeout=0) is None
    start, = starts
    spans = []
    for msg in (a, b):
        result = msg.reply.result(timeout=0)
        spans.append((result.min_policy_version, result.max_policy_version))
    return start, engine.admitted["B"] - arrival, engine.finished["A"], *spans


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


@contextmanager
def trace(name):
    yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rl-dir", type=Path, help="pinned torchtitan/rl directory")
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
    asyncio.run(asyncio.wait_for(suite(api), timeout=90))


if __name__ == "__main__":
    main()
