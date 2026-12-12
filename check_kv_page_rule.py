"""Check the pinned public KV page selector with injected device capabilities."""

import argparse
import ast
import __future__
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen


REVISION = "cdc707a8032d7aea46b50123c5b7e29fdadc17f1"
SOURCE = f"https://raw.githubusercontent.com/pytorch/torchtitan/{REVISION}/torchtitan/rl/generator/attention/attention.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-file", type=Path, help="attention.py from the pinned public checkout")
    args = parser.parse_args()
    if args.source_file:
        source = args.source_file.read_text()
    else:
        with urlopen(SOURCE, timeout=20) as response:
            source = response.read().decode()
    methods = [n for n in ast.walk(ast.parse(source))
               if isinstance(n, ast.FunctionDef) and n.name == "kv_page_size"]
    assert len(methods) == 1
    namespace = {}
    exec(compile(ast.Module(body=methods, type_ignores=[]), SOURCE, "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    cases = [("FA4", (10, 0), (128, 16)), ("FA4", (10, 3), (128, 16)),
             ("FA4", (12, 0), (None, None)), ("FA4", (9, 0), (None, None)),
             ("FA3", (9, 0), (None, 16)), (None, (8, 0), (None, None)),
             (None, (0, 0), (None, None))]
    for implementation, capability, expected in cases:
        namespace["torch"] = SimpleNamespace(cuda=SimpleNamespace(
            get_device_capability=lambda: capability))
        for invariant, page in zip((False, True), expected):
            actual = namespace["kv_page_size"](implementation, batch_invariant=invariant)
            assert actual == page, (implementation, capability, invariant, actual, page)
            print(f"impl={implementation}, capability={capability}, invariant={invariant}: {actual}")
    print("PASS: 14 selector cases; capabilities injected, no engine/kernel/GPU initialized.")


if __name__ == "__main__":
    main()
