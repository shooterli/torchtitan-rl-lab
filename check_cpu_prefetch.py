"""Exercise TorchTitan's shared prefetch storage on CPU with a local byte copier."""

import argparse
import ast
import asyncio
import gc
import hashlib
import math
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from urllib.request import urlopen

import torch
from torch.distributed.tensor import DTensor


REVISION = "65e6abf25f0bd89a66edd34373e7676fa36a3d0c"
URL = (f"https://raw.githubusercontent.com/pytorch/torchtitan/{REVISION}/"
       "torchtitan/rl/transport/model_state_dict.py")
BLOB = "7766cc1c341ff08e4128ff70060dfb349bf0d382"


def cpu_buffer(size):
    # Poison the entire allocation, including padding, so stray writes are visible.
    return torch.full((size,), 0xA5, device="cpu", dtype=torch.uint8)


def load(source, allocate=cpu_buffer):
    digest = hashlib.sha1(b"blob " + str(len(source)).encode() + b"\0" + source)
    if digest.hexdigest() != BLOB:
        raise ValueError("expected the pinned model_state_dict.py Git blob")
    tree = ast.parse(source, filename=URL)
    wanted = {"TensorShard", "StagedPiece", "Read", "local_tensor", "prefetch_buffers",
              "_global_offset_and_local_shape", "shard_layout", "_check_disjoint",
              "_plan_reads", "_packed_views", "_copy_staged_"}
    body = [n for n in tree.body if getattr(n, "name", None) in wanted]
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                 and n.name == "ModelStateDictTransport")
    methods = [n for n in owner.body if getattr(n, "name", None) in
               {"connect_generator", "read", "_read_buffers", "close"}]
    constants = [n for n in tree.body if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", None) in {"_ALIGNMENT", "_READ_TIMEOUT_BASE_S"}]
    namespace = dict(torch=torch, math=math, DTensor=DTensor, NamedTuple=NamedTuple,
                     pinned_buffer=allocate, round_up=lambda n, m: -(-n // m) * m)
    nodes = [ast.parse("from __future__ import annotations").body[0], *constants, *body, *methods]
    exec(compile(ast.Module(nodes, type_ignores=[]), URL, "exec"), namespace)
    return SimpleNamespace(**namespace)


class LocalTransport:
    def __init__(self):
        self.registrations = []
        self.batches = []

    def connect(self, url):
        pass

    def register_memory(self, storage):
        self.registrations.append(storage)
        return SimpleNamespace(to_mutable_view=lambda start, size: storage.narrow(0, start, size))

    async def read_batch_async(self, reads, *, timeout):
        self.batches.append((sum(dst.numel() for dst, _ in reads), timeout))
        for dst, src in reads:
            dst.copy_(src)


def connect(api, views, sources, *, transport=None):
    if transport is None:
        transport = LocalTransport()
    state = SimpleNamespace(_transport=transport, _min_read_bytes_per_s=100)
    state._read_buffers = api._read_buffers.__get__(state)
    api.connect_generator(state, views, load_groups=[list(views)], sources=sources,
                          rank=0, generator_index=0)
    return state


def source(pieces):
    data = cpu_buffer(48)
    return SimpleNamespace(pieces=[pieces], url=b"local", data=data,
                           remote_buffer=SimpleNamespace(
                               slice=lambda offset, size: data.narrow(0, offset, size)))


async def exercise(api, columns):
    target = {"bias": torch.empty(3, dtype=torch.int16),
              "weight": torch.empty(2, 4, dtype=torch.float32),
              "tail": torch.empty(5, dtype=torch.uint8)}
    views = api.prefetch_buffers(target)
    shape = (2, 2) if columns else (1, 4)
    second = (0, 2) if columns else (1, 0)
    piece = api.StagedPiece
    left = source({"bias": piece(0, (0,), (3,)), "weight": piece(16, (0, 0), shape)})
    right = source({"weight": piece(0, second, shape), "tail": piece(16, (0,), (5,))})
    # Reverse source order to distinguish global piece order from rank order.
    state = connect(api, views, [right, left])
    transport = state._transport
    storage, = transport.registrations
    assert storage.numel() == 64
    assert [t.data_ptr() - storage.data_ptr() for t in views.values()] == [0, 16, 48]
    assert [(dst.data_ptr() - storage.data_ptr(), dst.numel()) for dst, _ in state._reads] == [
        (0, 6), (16, 16), (32, 16), (48, 5)]
    assert set(state._packed) == ({"weight"} if columns else set())

    for version in (0, 1):
        expected = {k: torch.arange(t.numel(), dtype=t.dtype).reshape(t.shape) + version * 10
                    for k, t in target.items()}
        a, b = expected["weight"].chunk(2, dim=1 if columns else 0)
        for remote, offset, tensor in [(left, 0, expected["bias"]), (left, 16, a),
                                       (right, 0, b), (right, 16, expected["tail"])]:
            remote.data.narrow(0, offset, tensor.nbytes).copy_(
                tensor.contiguous().view(torch.uint8).flatten())
        await api.read(state)
        assert torch.equal(views["weight"], expected["weight"]) == (not columns)
        if columns:
            assert views["weight"].flatten().tolist() == [
                i + version * 10 for i in (0, 1, 4, 5, 2, 3, 6, 7)]
        assert api._copy_staged_(target, views, state._packed) == columns
        for key, actual in target.items():
            assert torch.equal(actual.view(torch.uint8), expected[key].view(torch.uint8))
        assert torch.all(storage[6:16] == 0xA5) and torch.all(storage[53:] == 0xA5)
    assert len(transport.registrations) == 1
    assert transport.batches == [(43, 60.43)] * 2
    print(f"{'columns' if columns else 'rows'}: 1 registration, 64 bytes, 2 x 43 bytes, exact")


def check_lifetime(data):
    released = []

    def observe(size):
        owner = cpu_buffer(size)
        # Record object lifetimes only. No driver pin/unpin calls.
        weakref.finalize(owner, released.append, "tensor")
        weakref.finalize(owner.untyped_storage(), released.append, "storage")
        return owner

    api = load(data, allocate=observe)
    views = api.prefetch_buffers({"a": torch.zeros(1), "b": torch.zeros(2)})
    last = views.pop("b")
    del views
    gc.collect()
    assert released == ["tensor"]
    last.fill_(7)
    assert last.tolist() == [7, 7]
    del last
    gc.collect()
    assert released == ["tensor", "storage"]
    print("PASS: storage survives the owner tensor until the last CPU view is dropped.")


async def check(api):
    for columns in (False, True):
        await exercise(api, columns)
    empty = connect(api, api.prefetch_buffers({}), [source({})])
    await api.read(empty)
    assert not empty._transport.registrations and not empty._transport.batches
    try:
        connect(api, {"a": torch.zeros(1), "b": torch.zeros(1)}, [source({})])
    except ValueError as error:
        assert "one storage" in str(error)
    else:
        raise AssertionError("separate allocations were accepted")
    print("PASS: empty plan and separate-storage rejection. CPU tensors, local transport.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-file", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so checks are enabled")
    if args.source_file:
        data = args.source_file.read_bytes()
    else:
        with urlopen(URL, timeout=20) as response:
            data = response.read()
    check_lifetime(data)
    asyncio.run(check(load(data)))
