"""Check whether TitanRL waits for input while simulated KV cleanup is pending."""

import argparse
import asyncio
from concurrent.futures import Future
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import check_group_versions as groups
from check_decision_burst import trace


# Each name also identifies a directory for offline replay.
PINS = {
    "base": ("716a70c5eb2a45e6eb6c529ea023efc58d530c68", "61237e7c9fd57086cf61d9f8c3493867e062dcd0"),
    "main": ("e57a7673ce03815fcf08097672f6d70590c522dc", "d83b57b9b87391addc77d14e99b38bc36f150de2"),
    "pr": ("447ef8661ff76c269627cb4738781a9d635102c4", "b26408a16ffa9e16b566bb4a27b7d77b84b837b7"),
    "pr2": ("cc36af4a56879516d9a3e1a3b1c4c9d0625b58b1", "0ccc36634cbdaa42c1ff1c1271d00a1873f3987e"),
    "current": ("c440e982a41d28f1fd1b5410715a17730180766d", "c528470944d7f0d79a5ce4858e17618aa5dfa1fb"),
}


class CleanupEngine:
    def __init__(self, cost):
        self.cost = cost
        self.pending = self.steps = self.checks = 0
        self.releases = []

    def release_sessions(self, sessions, groups):
        if sessions or groups:
            self.releases.append((sessions, groups))
            self.pending += self.cost

    def has_unfinished_requests(self):
        self.checks += 1
        return self.pending > 0

    def add_requests(self, requests):
        assert not requests
        return []

    def step(self):
        assert self.pending > 0
        self.pending -= 1
        self.steps += 1
        return []


async def replay(api, release, cost, drain, load_first, burst):
    engine = CleanupEngine(cost)
    loads = []
    waits = []

    class QueueProbe(asyncio.Queue):
        closed = False  # open during the probe, including the post-drain check in #7019

        async def get(self):
            if self.empty():
                # Observe the first would-block point, then terminate the real
                # loop normally. Never enqueue CLOSE alongside the test input.
                waits.append(engine.pending)
                return api.CloseMessage()
            return await super().get()

    queue = QueueProbe()
    messages = []
    if release:
        sessions, groups_to_release = release
        messages.append(api.SessionReleaseMessage(session_ids=sessions, group_ids=groups_to_release))
    if drain is not None:
        load = api.ModelStateDictLoadMessage(version=8, drain=drain, reply=Future())
        messages.append(load)
    for message in reversed(messages) if load_first else messages:
        queue.put_nowait(message)

    async def install(version):
        loads.append((version, engine.pending))

    async def cleanup():
        pass

    loop = api.EngineLoop()
    loop._rank, loop._broadcast_group = 0, None
    loop._rank0_result_drain_failure = loop._rank0_result_drain_failed = None
    loop._engine, loop._queue = engine, queue
    loop._max_engine_steps_between_decisions = burst
    loop.policy_version = 7
    loop._load_model_state_dict, loop._release_resources = install, cleanup
    # No generation, peer results or incoming traffic in this experiment.
    loop._request_dispatcher = NS(
        dp_rank=0, setup=lambda callback: None,
        rank0_drain_ready_results=lambda: None,
        rank0_num_outstanding_generations=lambda: 0,
        rank0_route=lambda requests: [requests.copy()],
        rank0_stamp_min_policy_version=lambda requests: None,
        process_finished_requests=lambda results, version: None,
    )
    await loop._run()
    assert queue.empty() and engine.releases == ([release] if release else [])
    if drain is not None:
        assert loads == [(8, cost)] and load.reply.result(timeout=0) is None
    else:
        assert not loads
    pending, = waits
    return engine.steps, pending, engine.checks


def cases():
    for burst in (1, 2, 4):
        for drain in (False, True):
            yield None, 0, drain, False, burst
        for ids, cost in product([(["s"], []), ([], [7])], (0, 1, 5)):
            yield ids, cost, None, False, burst
            for drain, first in product((False, True), repeat=2):
                yield ids, cost, drain, first, burst


async def suite(name, api):
    total = blocked = positive = load_only_checks = 0
    for case in cases():
        ids, cost, drain, _, _ = case
        steps, pending, checks = await replay(api, *case)
        paired = ids is not None and drain is not None
        expected = cost if paired and name in ("base", "main") else 0
        assert (steps, pending) == (cost - expected, expected), (name, case, steps, pending)
        if drain is not None:
            # The second proposal polls even when no release IDs were sent.
            if ids is None:
                load_only_checks += checks
            expected_checks = int(name in ("pr2", "current") or (paired and name == "pr"))
            if steps:
                # Each step polls once, plus a final poll finding no work.
                expected_checks += steps + 1
            assert checks == expected_checks, (name, case, checks)
        total += 1
        positive += int(paired and cost > 0)
        blocked += int(pending > 0)
    assert (total, positive) == (96, 48)
    print(f"{name}: pending at empty get {blocked}/{positive} positive pairs, "
          f"{total - positive} controls passed, load-only polls={load_only_checks}/6")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="offline root containing {base,main,pr,pr2,current}/generator/")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so checks are enabled")
    for name, (rev, blob) in PINS.items():
        api = groups.load(
            args.root / name if args.root else None, revision=rev,
            blobs={"generator/engine_loop.py": blob},
            methods={"EngineLoop": {"_run", "_decide_next_action"}},
            bindings=dict(sl=NS(log_trace_span=trace), torch=NS(device=str),
                          dist=NS(broadcast_object_list=lambda *args, **kwargs: None)),
        )
        asyncio.run(asyncio.wait_for(suite(name, api), timeout=20))


if __name__ == "__main__":
    main()
