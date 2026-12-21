"""Run pinned TitanRL load and routing methods with two local CPU/Gloo ranks."""

import argparse
import ast
import asyncio
import hashlib
import logging
import os
import sys
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from urllib.request import urlopen

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


REV = "78e711b483c3bdd2085d59c6f399cd03500f328e"
ROOT = f"https://raw.githubusercontent.com/pytorch/torchtitan/{REV}/torchtitan/rl"
LOOP = "generator/engine_loop.py"
ROUTER = "routing/inter_generator.py"
BLOBS = {
    LOOP: "3fa178831065f3590ea396e3e8b16cbb3e0de003",
    ROUTER: "19116f63ce5adcc9386d091988b2975f22f828d1",
}
OLD, NEW = 7, 8


def source(path, root):
    if root is not None:
        return (root / path).read_bytes()
    with urlopen(f"{ROOT}/{path}", timeout=20) as response:
        return response.read()


def method(data, path, owner, name):
    digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data)
    if digest.hexdigest() != BLOBS[path]:
        raise ValueError(f"unexpected source blob for {path}")
    url = f"{ROOT}/{path}"
    tree = ast.parse(data, filename=url)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
    fn = next(n for n in cls.body if isinstance(n, ast.AsyncFunctionDef) and n.name == name)
    fn.decorator_list.clear()  # Omit the tracing wrapper.
    logger = logging.getLogger("injected_load_failure")
    logger.disabled = True
    scope = dict(asyncio=asyncio, torch=torch, dist=dist, logger=logger)
    nodes = [ast.parse("from __future__ import annotations").body[0], fn]
    exec(compile(ast.Module(nodes, type_ignores=[]), url, "exec"), scope)
    return scope[name]


class InjectedError(RuntimeError):
    pass


class Replica:
    def __init__(self, group, fail):
        self.policy_version = OLD
        self.weight = torch.full((2,), OLD)
        self._broadcast_group = group
        self._engine = self
        self._fetch_model_state_dict = self.fetch
        self.failure = InjectedError("partial write") if fail else None
        self.error = None

    def load_model_state_dict(self, fetch):
        fetch(self.weight)

    def fetch(self, weight):
        weight[0] = NEW
        if self.failure:
            raise self.failure
        weight[1] = NEW

    async def attempt(self, load, version):
        try:
            await load(self, version)
        except RuntimeError as exc:
            self.error = exc
            raise


def handle(replica, load):
    async def prefetch():
        pass

    async def call_one(version, *, drain):
        assert drain and h.draining and version == NEW
        await replica.attempt(load, version)

    h = SimpleNamespace(
        actor=SimpleNamespace(prefetch_model_state_dict=SimpleNamespace(call=prefetch)),
        rank0_actor=SimpleNamespace(load_model_state_dict=SimpleNamespace(call_one=call_one)),
        draining=False,
    )
    return h


async def scenario(rank, single, load, pull, failures):
    # Generator A uses rank 0 alone. B spans both processes. Mirror B's call on
    # rank 1 directly, replacing the actor queue and decision broadcast.
    b = Replica(dist.group.WORLD, rank in failures)
    if rank == 0:
        a = Replica(single, False)
        handles = [handle(replica, load) for replica in (a, b)]
        router = SimpleNamespace(_config=SimpleNamespace(hot_swap=False), _generators=handles)
        try:
            await pull(router, NEW)
        except RuntimeError as exc:
            assert failures and "Generators [1] failed to load policy version 8" in str(exc)
            assert b.error is not None and exc.__cause__ is b.error
        else:
            assert not failures
        assert a.policy_version == NEW and a.weight.tolist() == [NEW, NEW]
        assert not any(h.draining for h in handles)
    else:
        try:
            await b.attempt(load, NEW)
        except RuntimeError:
            assert failures

    if rank in failures:
        assert b.error is b.failure
    elif failures:
        assert type(b.error) is RuntimeError and "another generator rank" in str(b.error)
    else:
        assert b.error is None

    local = torch.tensor([b.policy_version, *b.weight.tolist()])
    rows = [torch.empty_like(local) for _ in range(2)]
    dist.all_gather(rows, local)
    version = OLD if failures else NEW
    assert [row.tolist() for row in rows] == [
        [version, NEW, OLD if i in failures else NEW] for i in range(2)]
    if rank == 0:
        print(f"failed ranks={list(failures)} A={a.policy_version} "
              f"B={[r[0].item() for r in rows]} weights={[r[1:].tolist() for r in rows]}")


def worker(rank, rendezvous, files):
    load = method(files[LOOP], LOOP, "EngineLoop", "_load_model_state_dict")
    pull = method(files[ROUTER], ROUTER, "InterGeneratorRouter", "pull_model_state_dict")
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        single = dist.new_group(ranks=[0], backend="gloo", timeout=timedelta(seconds=30))
        for failures in ((), (0,), (1,), (0, 1)):
            asyncio.run(scenario(rank, single, load, pull, failures))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rl-dir", type=Path, help="local torchtitan/rl directory at the pinned revision")
    args = parser.parse_args()
    if not __debug__ or not dist.is_gloo_available():
        parser.error("requires assertions and a Gloo-enabled PyTorch build")
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    files = {p: source(p, args.rl_dir) for p in BLOBS}
    with TemporaryDirectory() as tmp:
        mp.spawn(worker, args=((Path(tmp) / "store").as_uri(), files), nprocs=2)
    print("PASS: four CPU/Gloo cases with simulated engines and actor calls.")
