"""Compare TitanRL drain and hot-swap decisions in two pinned CPU replays."""

import argparse
import asyncio
from concurrent.futures import Future
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import check_group_versions as groups


ROUTER = {"routing/inter_generator.py": "19116f63ce5adcc9386d091988b2975f22f828d1"}
METHODS = {**groups.METHODS, "InterGeneratorRouter": {"pull_model_state_dict"}}
RELEASE = "cfd0d6e12a137fd36175b5fa3a69d240705894da"
MAIN = "fc475e1f87130d592c99ab3d42b7e216748ec310"
RELEASE_BLOBS = {
    "generator/engine_loop.py": "f9534bb59dfcf5dea0213c7822363317e18d85b8",
    "generator/dispatcher.py": "c8165da6e3e2f3869e62bcabc77b00fa545b84fa",
    "trainer/training_sample_builder.py": "95871e3d6770828424286d30fb37349c2103dcf6",
    "controller/metrics.py": "8f2cabc7412f38fd83fc9b2ffb4f5b65dbac69b1",
    **ROUTER,
}
# These four blobs are identical at d517bb37 and fc475e1f.
MAIN_BLOBS = {**groups.BLOBS, **ROUTER}


async def scenario(api, hot, reset, count):
    dispatcher = api.RequestDispatcher()
    dispatcher._rank0_outstanding_generations = {}
    dispatcher._dp_degree, dispatcher._rank0_dp_router = 1, None
    loop = api.EngineLoop()
    loop._request_dispatcher = dispatcher
    loop._queue = asyncio.Queue()
    loop.policy_version = 7
    loop._reset_kv_cache_on_model_state_dict_load = reset
    loop._group_min_policy_versions = {}
    pending, loads, events = [], [], []

    def enqueue(key, group):
        msg = api.GenerationMessage(engine_request=NS(request_id=key, group_id=group),
                                    reply=Future())
        loop._queue.put_nowait(msg)
        return msg

    async def decide():
        outstanding = dispatcher.rank0_num_outstanding_generations()
        return await loop._decide_next_action(
            pending, loads, has_unfinished_requests=outstanding > len(pending))

    async def admit(messages):
        decision = await decide()
        assert decision.action == api.LoopAction.STEP
        assert decision.requests_per_dp_rank == [[msg.engine_request for msg in messages]]
        dispatcher.rank0_stamp_min_policy_version(decision.requests_per_dp_rank)

    def finish(msg):
        key = msg.engine_request.request_id
        output = NS(request_id=key, metrics_inputs=None, token_ids=[42],
                    token_logprobs=[-0.5], topk_token_ids=None, topk_logprobs=None,
                    finish_reason="stop")
        dispatcher._rank0_resolve_generations([output], loop.policy_version)
        events.append(f"finish {key}@{loop.policy_version}")

    active = [enqueue(f"A{i}", i) for i in range(count)]
    if active:
        await admit(active)
    fresh = enqueue("B", 10)

    async def prefetch():
        events.append("prefetch")

    async def call_one(version, *, drain):
        assert events == ["prefetch"] and drain == (not hot) and h.draining == drain
        update = api.ModelStateDictLoadMessage(version=version, drain=drain, reply=Future())
        loop._queue.put_nowait(update)
        decision = await decide()
        if drain:
            for msg in active:
                assert decision.action == api.LoopAction.STEP
                assert decision.requests_per_dp_rank == [[]]
                assert pending == [fresh.engine_request] and not update.reply.done()
                assert not hasattr(fresh.engine_request, "min_policy_version")
                finish(msg)  # One old request completes per simulated burst.
                decision = await decide()
        assert decision.action == api.LoopAction.LOAD_MODEL_STATE_DICT
        assert loads == [update] and decision.load_version == 8
        assert pending == [fresh.engine_request]
        assert not hasattr(fresh.engine_request, "min_policy_version")
        assert all(msg.reply.done() == drain for msg in active)
        # Successful installation is simulated, as are the actors and engine.
        loop.policy_version = decision.load_version
        events.append("load 8")
        update.reply.set_result(None)
        loads.clear()

    h = NS(actor=NS(prefetch_model_state_dict=NS(call=prefetch)),
           rank0_actor=NS(load_model_state_dict=NS(call_one=call_one)), draining=False)
    router = api.InterGeneratorRouter()
    router._config, router._generators = NS(hot_swap=hot), [h]
    await router.pull_model_state_dict(8)
    assert not h.draining and not fresh.reply.done()
    await admit([fresh])
    events.append("admit B")
    if hot:
        for msg in active:
            finish(msg)
    finish(fresh)
    assert not dispatcher.rank0_num_outstanding_generations()
    assert not loads and not pending and loop._queue.empty()

    builder = api.TrainingSampleBuilder()
    samples = []
    for msg in [*active, fresh]:
        result = msg.reply.result(timeout=0)
        rollout = NS(group_id=msg.engine_request.group_id, rollout_id=0, advantage=1.0,
                     turns=[groups.turn(result, 0, 1)])
        sample, = builder.rollout_to_training_samples(rollout)
        samples.append(sample)
    spans = [(s.min_policy_version, s.max_policy_version) for s in samples]
    assert spans == [(7, 8 if hot else 7)] * count + [(8, 8)]
    # Each group is new and each sample contains one turn in this fixture.
    # Compare a per-sample diagnostic with the two extrema across the batch.
    changed = sum(lo < hi for lo, hi in spans)
    bounds = (min(lo for lo, _ in spans), max(hi for _, hi in spans))
    assert changed == (count if hot else 0) and bounds == (7 if count else 8, 8)
    expected = ((2 * count + 1) / (count + 1), 2 if count else 1, 100 * count / (count + 1))
    metrics = groups.ages(api, samples, expected)
    return events, spans, metrics, bounds, changed


async def suite(api):
    cases = {}
    for hot, reset, count in product((False, True), (False, True), range(3)):
        result = await asyncio.wait_for(scenario(api, hot, reset, count), timeout=5)
        cases[hot, reset, count] = result
        if reset:
            assert result == cases[hot, False, count]
        if hot:
            assert result[2:4] == cases[False, reset, count][2:4]
        if count == 1 and not reset:
            events, spans, metrics, _, changed = result
            print(f"hot_swap={hot} {' -> '.join(events)} | {spans} | {metrics} | changed={changed}")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, help="v0.5.0 torchtitan/rl")
    parser.add_argument("--main-dir", type=Path, help="fc475e1f torchtitan/rl")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so checks are enabled")
    results = []
    for root, revision, blobs in [(args.release_dir, RELEASE, RELEASE_BLOBS),
                                  (args.main_dir, MAIN, MAIN_BLOBS)]:
        api = groups.load(root, revision=revision, blobs=blobs, methods=METHODS)
        print(revision[:8])
        results.append(asyncio.run(suite(api)))
    assert results[0] == results[1]
    print("PASS: 12 paired cases across two revisions (24 CPU replays).")


if __name__ == "__main__":
    main()
