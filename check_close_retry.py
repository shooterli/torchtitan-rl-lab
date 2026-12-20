"""Exercise pinned PyTorch transport shutdown paths without native drivers."""

import argparse
import ast
import asyncio
import hashlib
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from queue import Empty, SimpleQueue
from types import SimpleNamespace
from unittest.mock import Mock

from check_prefetch_drain import Pending, WORK_URL, load_work, prefetch, read_source


BACKENDS = {
    "nixl": ("NIXLTransport", "10bc9d63f8fd00f251a3b98bc682decd5aa28891"),
    "mooncake": ("MooncakeTransport", "2d79ff6d8b284921dde693aded7bc48b4ba03ba9"),
}


def load_backend(name, path, work):
    url = WORK_URL.rsplit("/", 1)[0] + f"/{name}/_transport.py"
    data = read_source(path, url)
    class_name, blob = BACKENDS[name]
    digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data)
    if digest.hexdigest() != blob:
        raise ValueError(f"expected the pinned {name} transport Git blob")
    tree = ast.parse(data, filename=url)
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    names = {"_ensure_open", "_locked", "_call", "bind", "close_async", "_release_resources"}
    if name == "nixl":
        names.update({"_locked_async", "_release_operation_lock", "_discard_abandoned_batches"})
    else:
        names.update({"_begin_close", "_run_locked"})
    methods = [n for n in owner.body if getattr(n, "name", None) in names]
    assert len(methods) == len(names)
    nodes = [ast.parse("from __future__ import annotations").body[0], *methods]
    scope = dict(asyncio=asyncio, time=time, contextmanager=contextmanager,
                 asynccontextmanager=asynccontextmanager, Empty=Empty,
                 wait_all=work[0], _validate_timeout=work[1],
                 _live_transports=set(), _pinned_registrations=[])
    exec(compile(ast.Module(nodes, type_ignores=[]), url, "exec"), scope)
    return type(class_name, (), {key: scope[key] for key in names}), scope


class Operation(Pending):
    def is_completed(self):
        return self.future.done()


def fixture(name, backend):
    cls, scope = backend
    t = cls()
    t._closing = t._closed = False
    t._timeout = 5.0
    t._close_cuda_streams = Mock()
    t._peers = set()
    reg = SimpleNamespace(active=True, pinned=False, address=42, descs=["fixture"])
    t._registrations = {0: reg}
    op = Operation()
    t._pending = {0: op}
    if name == "nixl":
        t._operation_lock = threading.Lock()
        t._progress_cv = threading.Condition(t._operation_lock)
        t._abandoned_batches = SimpleQueue()
        t._prepared_batches, t._transfers, t._storage = set(), {}, {}
        t._remote_agents, t._notifying = set(), set()
        t._plugin = "fixture"
        engine = t._agent = Mock(spec=["deregister_memory", "get_agent_metadata"])
        unregister = engine.deregister_memory
    else:
        t._operation_lock = threading.RLock()
        t._notify_cv, t._poll_cv = threading.Condition(), threading.Condition()
        t._sends, t._storage_fds = set(), {}
        t._notifier = Mock(spec=["shutdown"])
        engine = t._engine = Mock(spec=["unregister_memory"])
        unregister = engine.unregister_memory
    scope["_live_transports"].add(t)
    return t, reg, op, engine, unregister


async def scenario(name, backend, api, mode):
    t, reg, op, engine, unregister = fixture(name, backend)
    state = SimpleNamespace(_transport=t)
    retained = backend[1]["_pinned_registrations"]
    before = len(retained)
    if mode in ("timeout", "cancel"):
        if mode == "timeout":
            # Inject a zero backend budget only for this first close.
            t._timeout = 0.0
        first = asyncio.create_task(api.close(state))
        await op.observed.wait()
        if mode == "cancel":
            first.cancel()
        expected = TimeoutError if mode == "timeout" else asyncio.CancelledError
        try:
            await first
        except expected:
            pass
        else:
            raise AssertionError("interrupted close unexpectedly succeeded")
        assert t._closing and not t._closed and not op.is_completed()
        assert t._registrations[0] is reg and reg.active and not unregister.called
        try:
            t.bind()
        except RuntimeError as exc:
            assert "transport is closed" in str(exc)
        else:
            raise AssertionError("bind accepted while closing")
        t._timeout = 5.0
        op.observed.clear()

    closing = asyncio.create_task(api.close(state))
    await op.observed.wait()
    assert not closing.done() and reg.active and not unregister.called
    # Model completion after close took its snapshot, including removal from pending.
    t._pending.pop(0)
    if mode in ("error", "pinned"):
        reg.pinned = mode == "pinned"
        op.future.set_exception(RuntimeError("injected terminal error"))
        try:
            await closing
        except RuntimeError as exc:
            assert "injected terminal error" in str(exc)
        else:
            raise AssertionError("terminal failure was lost")
    else:
        op.future.set_result([])
        await closing
    assert t._closed and not t._registrations and not reg.active
    assert t not in backend[1]["_live_transports"]
    await api.close(state)  # A repeated close must not deregister the same memory twice.
    assert len(retained) == before + int(reg.pinned)
    if reg.pinned:
        assert retained[-1] == (engine, reg)
        unregister.assert_not_called()
    elif name == "nixl":
        unregister.assert_called_once_with(reg.descs, backends=[t._plugin])
    else:
        unregister.assert_called_once_with(reg.address)
    print(f"{name} {mode}: closed, unregister calls={unregister.call_count}, "
          f"retained={len(retained) - before}")


async def check(api, backends):
    for name, backend in backends.items():
        for mode in ("timeout", "cancel", "error"):
            await scenario(name, backend, api, mode)
        if name == "mooncake":
            await scenario(name, backend, api, "pinned")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "work", *BACKENDS):
        parser.add_argument(f"--{key}-file", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so checks are enabled")
    api = prefetch.load(read_source(args.source_file, prefetch.URL))
    work = load_work(read_source(args.work_file, WORK_URL))
    backends = {key: load_backend(key, getattr(args, key + "_file"), work) for key in BACKENDS}
    asyncio.run(asyncio.wait_for(check(api, backends), timeout=20))
