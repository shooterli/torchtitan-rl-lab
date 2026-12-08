"""Execute a pinned public read method with an in-memory async transport.

Only the method body is loaded; TorchTitan, Torch and real transports are not
imported. Network access is needed to retrieve the immutable public source.
"""

import ast
import asyncio
import __future__
from types import SimpleNamespace
from urllib.request import urlopen


REVISION = "f02b24fcae85b82e2f7caa6fc418edaec3ccfb5b"
SOURCE = f"https://raw.githubusercontent.com/pytorch/torchtitan/{REVISION}/torchtitan/rl/transport/model_state_dict.py"


class FakeTransport:
    def __init__(self, error=None):
        self.calls = []
        self.error = error

    async def read_batch_async(self, transfers, *, timeout):
        self.calls.append((transfers, timeout))
        if self.error is not None:
            raise self.error


async def main():
    with urlopen(SOURCE, timeout=20) as response:
        tree = ast.parse(response.read().decode(), filename=SOURCE)
    methods = [node for node in ast.walk(tree)
               if isinstance(node, ast.AsyncFunctionDef) and node.name == "read"]
    assert len(methods) == 1
    namespace = {}
    exec(compile(ast.Module(body=methods, type_ignores=[]), SOURCE, "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    read = namespace["read"]
    for size in (0, 1, 3):
        plan = [(object(), object()) for _ in range(size)]
        transport = FakeTransport()
        manager = SimpleNamespace(_reads=plan, _transport=transport, _read_timeout_s=260)
        await read(manager)
        assert len(transport.calls) == (1 if size else 0)
        if size:
            assert transport.calls[0][0] is plan
            assert transport.calls[0][1] == 260
        print(f"plan {size}: {len(transport.calls)} batch calls; plan/deadline preserved")
    try:
        await read(SimpleNamespace(_reads=None))
    except AssertionError:
        pass
    else:
        raise AssertionError("unconnected generator unexpectedly read")
    failure = RuntimeError("synthetic batch failure")
    try:
        await read(SimpleNamespace(_reads=[(None, None)], _read_timeout_s=260,
                                   _transport=FakeTransport(failure)))
    except RuntimeError as error:
        assert error is failure
    else:
        raise AssertionError("transport failure did not propagate")
    print("PASS: five isolated cases; no tensor copies, RDMA, or device tests.")


if __name__ == "__main__":
    asyncio.run(main())
