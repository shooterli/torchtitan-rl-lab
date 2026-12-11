"""Run the pinned public generator cap resolver without importing TorchTitan."""

import ast
import argparse
import __future__
import math
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen


REVISION = "21cc274d9a96fc36fe1c6e6688965bab30dad83d"
SOURCE = f"https://raw.githubusercontent.com/pytorch/torchtitan/{REVISION}/torchtitan/rl/generator/generator.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-file", type=Path, help="generator.py from the pinned public checkout")
    args = parser.parse_args()
    if args.source_file:
        source = args.source_file.read_text()
    else:
        with urlopen(SOURCE, timeout=20) as response:
            source = response.read().decode()
    tree = ast.parse(source, filename=str(args.source_file or SOURCE))
    methods = [n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and n.name == "resolve_max_num_seqs"]
    assert len(methods) == 1
    namespace = dict(math=math)
    exec(compile(ast.Module(body=methods, type_ignores=[]), SOURCE, "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    resolve = namespace["resolve_max_num_seqs"]
    cases = [(8, None, 32), (22, None, 64), (32, None, 64), (64, None, 128),
             (192, None, 512), (4096, None, 2048), (32, 128, 128), (64, 128, 128),
             (192, 33, 33), (192, 32, 32), (192, 2048, 2048)]
    for average, override, expected in cases:
        config = SimpleNamespace(max_num_batched_tokens=2048, max_num_seqs=override)
        actual = resolve(config, average)
        assert actual == expected, (average, override, actual, expected)
        print(f"average={average}, override={override}: cap={actual}")
    for override in (31, 2049):
        config = SimpleNamespace(max_num_batched_tokens=2048, max_num_seqs=override)
        try:
            resolve(config, 192)
        except ValueError:
            pass
        else:
            raise AssertionError(f"out-of-range cap accepted: {override}")
    print("PASS: 11 accepted cases and two rejected overrides; no engine or GPU initialized.")


if __name__ == "__main__":
    main()
