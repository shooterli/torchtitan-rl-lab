"""Isolated public end_session checks with controlled in-memory asyncio tasks.

Fetches one immutable method; does not import Verifiers, Torch or an HTTP server.
"""

import ast
import asyncio
import __future__
from types import SimpleNamespace
from urllib.request import urlopen


REVISION = "6c3fecaeaab2bc93feea02b83685ff8f015add72"
SOURCE = f"https://raw.githubusercontent.com/pytorch/torchtitan/{REVISION}/torchtitan/rl/examples/verifiers/generation_server.py"


def manager(calls, metadata):
    return SimpleNamespace(group_ids={"s": 1}, sampling_by_session={"s": object()},
                           session_start_counts={"s": 1}, request_counts={"s": 2},
                           generation_metadata={"s": metadata}, calls_in_flight={"s": calls})


def load_end_session():
    with urlopen(SOURCE, timeout=20) as response:
        tree = ast.parse(response.read().decode(), filename=SOURCE)
    methods = [n for n in ast.walk(tree)
               if isinstance(n, ast.AsyncFunctionDef) and n.name == "end_session"]
    assert len(methods) == 1
    namespace = dict(asyncio=asyncio)
    exec(compile(ast.Module(body=methods, type_ignores=[]), SOURCE, "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace["end_session"]


async def main(end_session):
    marker = object()
    idle = manager(set(), marker)
    assert await end_session(idle, session_id="s") is marker
    assert await end_session(idle, session_id="missing") is None
    gates = [asyncio.Event(), asyncio.Event()]

    async def model_call(gate):
        await gate.wait()

    calls = [asyncio.create_task(model_call(gate)) for gate in gates]
    state = manager(set(calls), marker)
    ending = asyncio.create_task(end_session(state, session_id="s"))
    try:
        await asyncio.sleep(0)
        assert "s" not in state.group_ids
        assert "s" not in state.sampling_by_session
        assert "s" not in state.calls_in_flight
        assert not ending.done()
        gates[0].set()
        await calls[0]
        await asyncio.sleep(0)
        assert not ending.done(), "one completed call must not release the session"
        gates[1].set()
        assert await asyncio.wait_for(ending, timeout=1) is marker
    finally:
        for task in [*calls, ending]:
            if not task.done():
                task.cancel()
        await asyncio.gather(*calls, ending, return_exceptions=True)
    print("PASS: idle/missing sessions, immediate state removal, partial drain, complete drain.")
    print("No HTTP disconnection, generator abort, routing release, or GPU was exercised.")


if __name__ == "__main__":
    asyncio.run(main(load_end_session()))
