"""Check pinned public purge methods with fake storage; no Torch or deletes.

Downloads two immutable TorchTitan source files, extracts only the name parser
and purge method, and runs them with injected directory and validity fixtures.
This is an isolated method check, not a checkpoint-manager integration test.
"""

import ast
import __future__
import logging
import posixpath
from queue import Queue
import re
from types import SimpleNamespace
from urllib.request import urlopen


REVISIONS = {
    "before": "1a2d68e8de63dfdfe95d33a49f2681f759e54d3d",
    "fixed": "076f2e88b243b819be6cecfee212807b5605ab2c",
}
SOURCE_PATH = "torchtitan/components/checkpointer/base.py"
CASES = {
    "retention": dict(entries=["step-1", "step-2", "step-3", "step-4", "step-5"],
                      valid={"step-1", "step-2", "step-4"}, prefix=None,
                      before={"step-1", "step-2", "step-5"}, fixed={"step-1"}),
    "staging": dict(entries=["tmp_step-02", "tmp_step-2", "tmp_step-3", "tmp_step-6"],
                    valid=set(), prefix="tmp_",
                    before={"tmp_step-2", "tmp_step-6"}, fixed={"tmp_step-2"}),
}


def load_methods(revision: str) -> dict:
    url = f"https://raw.githubusercontent.com/pytorch/torchtitan/{revision}/{SOURCE_PATH}"
    with urlopen(url, timeout=20) as response:
        tree = ast.parse(response.read().decode(), filename=url)
    names = {"_parse_step", "_purge_stale_checkpoints"}
    methods = [node for node in ast.walk(tree)
               if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(methods) == 2 and {node.name for node in methods} == names
    patterns = [ast.literal_eval(node.value) for node in ast.walk(tree)
                if isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "_STEP_DIR_PATTERN"
                    for target in node.targets)]
    assert len(patterns) == 1
    namespace = dict(re=re, filesystem=SimpleNamespace(join=posixpath.join),
                     logger=logging.getLogger(__name__), pattern=patterns[0])
    # Compile only these reviewed methods, without importing upstream modules.
    module = ast.Module(body=methods, type_ignores=[])
    exec(compile(module, url, "exec", flags=__future__.annotations.compiler_flag), namespace)
    return namespace


def queued_names(methods: dict, case: dict) -> set:
    manager = SimpleNamespace(
        folder="/synthetic-checkpoint", keep_latest_k=2,
        _STEP_DIR_PATTERN=methods["pattern"], purge_thread=object(), purge_queue=Queue(),
        _should_purge=lambda: True, _is_purge_exempt=lambda step: False,
        _storage=SimpleNamespace(listdir=lambda folder: list(case["entries"])),
        _is_valid_checkpoint=lambda path: posixpath.basename(path) in case["valid"],
    )
    manager._parse_step = lambda name: methods["_parse_step"](manager, name)
    assert manager._parse_step("step-02") is None
    methods["_purge_stale_checkpoints"](
        manager, saving_step=3, staging_dir_prefix=case["prefix"]
    )
    names = set()
    while not manager.purge_queue.empty():
        names.add(posixpath.basename(manager.purge_queue.get_nowait()))
    return names


def main() -> None:
    for label, revision in REVISIONS.items():
        methods = load_methods(revision)
        for name, case in CASES.items():
            actual = queued_names(methods, case)
            assert actual == case[label], (label, name, actual, case[label])
            print(f"{label:6} {name:9} queued: {', '.join(sorted(actual))}")
    print("PASS: two fixtures at both revisions; no storage writes or deletes.")


if __name__ == "__main__":
    main()
