"""Test wait interruption with pinned PyTorch waiters and a controlled CPU writer."""

import argparse
import ast
import asyncio
import hashlib
import math
from pathlib import Path
from urllib.request import urlopen

import torch

import check_cpu_prefetch as prefetch


WORK_URL = ("https://raw.githubusercontent.com/pytorch/pytorch/"
            "ad511670b9051df70b7dd189d289aecb834ac669/torch/distributed/_transport/_work.py")
WORK_BLOB = "1cdaddcbf11378a3effa7aa158d1166a407cdb66"


def read_source(path, url):
    if path is not None:
        return path.read_bytes()
    with urlopen(url, timeout=20) as response:
        return response.read()


def load_work(data):
    digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data)
    if digest.hexdigest() != WORK_BLOB:
        raise ValueError("expected the pinned PyTorch _work.py Git blob")
    tree = ast.parse(data, filename=WORK_URL)
    names = {"_validate_timeout", "_asyncio_future", "wait_all"}
    nodes = [n for n in tree.body if getattr(n, "name", None) in names]
    nodes.insert(0, ast.parse("from __future__ import annotations").body[0])
    scope = dict(asyncio=asyncio, math=math, torch=torch)
    exec(compile(ast.Module(nodes, type_ignores=[]), WORK_URL, "exec"), scope)
    return scope["wait_all"], scope["_validate_timeout"]


def load_waiter(data):
    return load_work(data)[0]


class Pending:
    """Expose the same future on each wait, including a second wait at close."""

    def __init__(self):
        self.future = torch.futures.Future()
        self.observed = asyncio.Event()

    def get_future(self):
        self.observed.set()
        return self.future


class DelayedTransport(prefetch.LocalTransport):
    def __init__(self, wait_all, mode):
        super().__init__()
        self.wait_all = wait_all
        self.mode = mode
        self.work = Pending()
        self.allow_write = asyncio.Event()
        self.closing = asyncio.Event()

    async def write(self, reads):
        await self.allow_write.wait()
        for dst, src in reads:
            dst.copy_(src)
        self.work.future.set_result([])

    async def read_batch_async(self, reads, *, timeout):
        assert timeout == 60.04
        self.writer = asyncio.create_task(self.write(reads))
        # Force an immediate wait timeout after submission. No wall-clock sleep.
        await self.wait_all([self.work], timeout=0 if self.mode == "timeout" else timeout)

    async def close_async(self):
        self.closing.set()
        await self.wait_all([self.work])
        self.registrations.clear()


async def interrupted(api, wait_all, mode):
    transport = DelayedTransport(wait_all, mode)
    views = api.prefetch_buffers({"x": torch.empty(4, dtype=torch.uint8)})
    remote = prefetch.source({"x": api.StagedPiece(0, (0,), (4,))})
    remote.data[:4].fill_(7)
    state = prefetch.connect(api, views, [remote], transport=transport)
    reader = asyncio.create_task(api.read(state))
    await transport.work.observed.wait()
    if mode == "cancel":
        reader.cancel()
    expected = TimeoutError if mode == "timeout" else asyncio.CancelledError
    try:
        await reader
    except expected:
        pass
    else:
        raise AssertionError("interrupted read unexpectedly succeeded")

    assert not transport.work.future.done() and not transport.writer.done()
    assert views["x"].tolist() == [0xA5] * 4
    # Deliberately unsafe reuse in this isolated fixture to expose a late write.
    views["x"].fill_(9)
    closing = asyncio.create_task(api.close(state))
    await transport.closing.wait()
    assert not closing.done() and len(transport.registrations) == 1
    assert views["x"].tolist() == [9] * 4
    transport.allow_write.set()
    await transport.writer
    await closing
    assert views["x"].tolist() == [7] * 4
    assert transport.work.future.done() and not transport.registrations
    print(f"{mode}: pending after interruption, 9 -> 7, close waited for writer")


async def delayed_failure(wait_all):
    failed, slow = Pending(), Pending()
    failed.future.set_exception(RuntimeError("injected transfer error"))
    waiter = asyncio.create_task(wait_all([failed, slow]))
    await slow.observed.wait()
    assert not waiter.done()
    slow.future.set_result([])
    try:
        await waiter
    except RuntimeError as error:
        assert "injected transfer error" in str(error)
    else:
        raise AssertionError("transfer error was lost")
    print("error: wait_all reported failure after the other work finished")


async def check(api, wait_all):
    for mode in ("timeout", "cancel"):
        await interrupted(api, wait_all, mode)
    await delayed_failure(wait_all)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-file", type=Path)
    parser.add_argument("--work-file", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so checks are enabled")
    api = prefetch.load(read_source(args.source_file, prefetch.URL))
    wait_all = load_waiter(read_source(args.work_file, WORK_URL))
    asyncio.run(asyncio.wait_for(check(api, wait_all), timeout=10))
