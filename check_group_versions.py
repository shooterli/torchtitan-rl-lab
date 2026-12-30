"""Replay TitanRL admission, completion, packing and policy-age logic on CPU."""

import argparse
import ast
import asyncio
import enum
import hashlib
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
from urllib.request import urlopen

import numpy as np


REV = "d517bb37168456950619f2b8c302a3447721f6e6"
BLOBS = {
    "generator/engine_loop.py": "61237e7c9fd57086cf61d9f8c3493867e062dcd0",
    "generator/dispatcher.py": "65429eb59af6e3606eb683edf52996644949fd8f",
    "trainer/training_sample_builder.py": "a9ec971fac26048eb939ae4506487612d7faa925",
    "controller/metrics.py": "1789be6e97704b7f780fd67757ddd4cd9cd90de7",
}
TYPES = {"LoopAction", "LoopDecision", "GenerationMessage", "ModelStateDictLoadMessage",
         "SessionReleaseMessage", "ResultDrainFailureMessage", "CloseMessage",
         "OutstandingGeneration", "TrainingSample", "_SampleInProgress"}
METHODS = {
    "EngineLoop": {"_decide_next_action", "release_groups"},
    "RequestDispatcher": {"rank0_register_generation", "rank0_num_outstanding_generations",
                          "rank0_route", "rank0_stamp_min_policy_version",
                          "_rank0_resolve_generations"},
    "TrainingSampleBuilder": {"rollout_to_training_samples"},
}


class Mean(float):
    @staticmethod
    def from_list(values):
        return sum(values) / len(values)


def load(root, *, revision=REV, blobs=BLOBS, methods=METHODS, bindings=None,
         types=TYPES):
    # Replace nonessential logging, metric containers and request payload types.
    metrics = NS(Mean=Mean, Max=float, NoReduce=float, Metric=lambda key, value: (key, value))
    scope = dict(asyncio=asyncio, np=np, enum=enum, dataclass=dataclass, field=field,
                 Completion=NS, RolloutTurnID=NS, m=metrics, logger=Mock(),
                 _prepare_generation_request_metrics=lambda _: [])
    scope.update(bindings or {})
    for path, expected in blobs.items():
        url = f"https://raw.githubusercontent.com/pytorch/torchtitan/{revision}/torchtitan/rl/{path}"
        if root is None:
            with urlopen(url, timeout=20) as response:
                data = response.read()
        else:
            data = (root / path).read_bytes()
        digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data)
        if digest.hexdigest() != expected:
            raise ValueError(f"unexpected Git blob for {path}")
        nodes = [ast.parse("from __future__ import annotations").body[0]]
        for node in ast.parse(data, filename=url).body:
            if getattr(node, "name", None) in types | {"compute_policy_age_metrics", "_fail_loads"}:
                nodes.append(node)
            elif isinstance(node, ast.ClassDef) and node.name in methods:
                nodes.extend(n for n in node.body if getattr(n, "name", None) in methods[node.name])
        exec(compile(ast.Module(nodes, type_ignores=[]), url, "exec"), scope)
    for owner, names in methods.items():
        scope[owner] = type(owner, (), {name: scope[name] for name in names})
    return NS(**scope)


def turn(completion, prefix, prompt):
    return NS(min_policy_version=completion.min_policy_version,
              max_policy_version=completion.max_policy_version,
              prompt_prefix_len=prefix, num_prompt_tokens=prefix + 1,
              prompt_delta_token_ids=np.array([prompt], dtype=np.int64),
              prompt_delta_images=(), prompt_delta_image_placeholders=(),
              completion_token_ids=np.array(completion.token_ids, dtype=np.int64),
              completion_logprobs=np.array(completion.token_logprobs, dtype=np.float32),
              completion_topk_token_ids=None)


def ages(api, samples, expected):
    versions = [s.min_policy_version for s in samples]
    inputs = dict(trainer_policy_version=9, min_policy_versions=versions,
                  target_offpolicy_steps=1)
    result = dict(api.compute_policy_age_metrics(**inputs, max_offpolicy_steps=None))
    actual = tuple(result["train_batch/" + key] for key in
                   ("policy_age", "policy_age_max", "pct_samples_over_target_age"))
    assert actual == expected, (actual, expected)
    for limit in (1, 2):
        try:
            bounded = api.compute_policy_age_metrics(**inputs, max_offpolicy_steps=limit)
        except RuntimeError as exc:
            assert expected[1] > limit and "max_policy_age=2" in str(exc)
        else:
            assert expected[1] <= limit and dict(bounded) == result
    return actual


async def check(api, reset):
    dispatcher = api.RequestDispatcher()
    dispatcher._rank0_outstanding_generations = {}
    dispatcher._dp_degree, dispatcher._rank0_dp_router = 1, None
    loop = api.EngineLoop()
    loop._request_dispatcher = dispatcher
    loop._rank, loop._holds_session_kv = 0, False
    loop._reset_kv_cache_on_model_state_dict_load = reset
    loop._group_min_policy_versions = {}
    loop.policy_version = 7
    loop._queue = asyncio.Queue()
    pending, loads = [], []

    def enqueue(key, group):
        msg = api.GenerationMessage(engine_request=NS(request_id=key, group_id=group),
                                    reply=Future())
        loop._queue.put_nowait(msg)
        return msg

    async def decide():
        return await loop._decide_next_action(pending, loads, has_unfinished_requests=False)

    async def finish(*messages):
        decision = await decide()
        assert decision.action == api.LoopAction.STEP
        assert decision.requests_per_dp_rank == [[msg.engine_request for msg in messages]]
        dispatcher.rank0_stamp_min_policy_version(decision.requests_per_dp_rank)
        finished = [NS(request_id=msg.engine_request.request_id, token_ids=[42],
                       token_logprobs=[-0.5], topk_token_ids=None, topk_logprobs=None,
                       finish_reason="stop", metrics_inputs=None) for msg in messages]
        dispatcher._rank0_resolve_generations(finished, loop.policy_version)
        assert not dispatcher.rank0_num_outstanding_generations()
        return [msg.reply.result(timeout=0) for msg in messages]

    first, = await finish(enqueue("A1", 10))
    assert (first.min_policy_version, first.max_policy_version) == (7, 7)
    same, fresh = enqueue("A2", 10), enqueue("B1", 11)
    update = api.ModelStateDictLoadMessage(version=8, drain=True, reply=Future())
    loop._queue.put_nowait(update)
    decision = await decide()
    assert decision.action == api.LoopAction.LOAD_MODEL_STATE_DICT
    assert decision.load_version == 8 and loads == [update] and len(pending) == 2
    assert all(not hasattr(req, "min_policy_version") for req in pending)
    # Model a successful install. No weight transfer or KV allocation occurs.
    loop.policy_version = decision.load_version
    update.reply.set_result(None)
    loads.clear()
    second, new = await finish(same, fresh)
    minimum = 8 if reset else 7
    assert (second.min_policy_version, second.max_policy_version) == (minimum, 8)
    assert (new.min_policy_version, new.max_policy_version) == (8, 8)

    builder = api.TrainingSampleBuilder()

    def pack(group, *turns):
        rollout = NS(group_id=group, rollout_id=0, advantage=1.0, turns=turns)
        return builder.rollout_to_training_samples(rollout)

    # A2 either extends A1's full two-token history or replaces it.
    joined, = pack(10, turn(first, 0, 1), turn(second, 2, 2))
    old, branch = pack(10, turn(first, 0, 1), turn(second, 0, 2))
    other, = pack(11, turn(new, 0, 3))
    assert joined.token_ids.tolist() == [1, 42, 2, 42]
    assert joined.loss_mask.tolist() == [False, True, False, True]
    assert (joined.min_policy_version, joined.max_policy_version) == (7, 8)
    assert [s.min_policy_version for s in (old, branch, other)] == [7, minimum, 8]
    assert [s.token_ids.tolist() for s in (old, branch)] == [[1, 42], [2, 42]]
    combined = ages(api, [joined, other], (1.5, 2, 50))
    separate = ages(api, [old, branch, other],
                    (4 / 3, 2, 100 / 3) if reset else (5 / 3, 2, 200 / 3))
    loop.release_groups([10])
    probe, = await finish(enqueue("probe", 10))
    assert probe.min_policy_version == 8
    print(f"reset={reset} A2=({minimum},8) B1=(8,8) joined={combined} "
          f"split={tuple(round(v, 2) for v in separate)} released=8")


async def main(api):
    for reset in (False, True):
        await asyncio.wait_for(check(api, reset), timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rl-dir", type=Path, help="pinned torchtitan/rl source directory")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so checks are enabled")
    asyncio.run(main(load(args.rl_dir)))
