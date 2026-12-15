"""Check the pinned public delta-read planner with in-memory buffer fixtures.

No TorchTitan import, codec execution, RDMA, or GPU initialization.
"""

import argparse
import ast
import __future__
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from typing import NamedTuple
from urllib.request import urlopen


REVISION = "dc6e0d78107bc6e2dba95e1cda7645e590e189fb"
SOURCE = (f"https://raw.githubusercontent.com/pytorch/torchtitan/{REVISION}/"
          "torchtitan/rl/transport/model_state_dict_delta_transport.py")
BLOB_SHA = "927bdcb414869d6391a3e740f2d97f99a25bf415"


class Span(NamedTuple):
    buffer: str
    offset: int
    nbytes: int


class FakeBuffer:
    def __init__(self, name):
        self.name = name

    def slice(self, offset, nbytes):
        return Span(self.name, offset, nbytes)

    to_mutable_view = slice


class Record(NamedTuple):
    offset: int
    nbytes: int


def fixture(*, previous=4, capacity=51, ranks=1):
    receive = bytearray(512)
    plans = [NS(records={0: f"rank-{rank}/piece-0", 16: f"rank-{rank}/piece-16"},
                receive_capacity=capacity, receive_offset=88 + rank * 112,
                delta_buffer=FakeBuffer(f"trainer-{rank}"))
             for rank in range(ranks)]
    return NS(prefetched_push=previous, _plans=plans,
              _receive=(memoryview(receive), FakeBuffer("receive"))), receive


def header(records, push=5):
    return NS(push=push, records=records)


def load_planner(data):
    digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if digest != BLOB_SHA:
        raise ValueError("source does not match the pinned public Git blob")
    tree = ast.parse(data, filename=SOURCE)
    owner = next(node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == "_GeneratorDelta")
    method = next(node for node in owner.body
                  if isinstance(node, ast.FunctionDef) and node.name == "plan_pull")
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), SOURCE, "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace["plan_pull"]


def check(plan_pull):
    adjacent = {0: Record(300, 18), 16: Record(318, 33)}
    # A delta is relative to exactly the preceding snapshot, not any older one.
    for previous in (None, 3):
        state, _ = fixture(previous=previous)
        assert plan_pull(state, [header(adjacent)]) is None
    print("PASS: missing baseline and skipped push require full reads")

    state, _ = fixture()
    assert plan_pull(state, [header(None)]) is None
    state, _ = fixture(capacity=50)
    assert plan_pull(state, [header(adjacent)]) is None
    print("PASS: full-read marker and receive-capacity overflow fall back")

    # Empty directories mean no changed records, unlike a None directory.
    state, _ = fixture()
    assert plan_pull(state, [header({})]) == ([], [])
    assert plan_pull(state, [header({99: Record(300, 18)})]) == ([], [])
    print("PASS: unchanged and unneeded pieces need no record reads")

    for second_offset in (318, 330):
        directory = {0: Record(300, 18), 16: Record(second_offset, 33)}
        state, receive = fixture()  # exactly 51 bytes of record capacity
        reads, records = plan_pull(state, [header(directory)])
        expected = ([(Span("receive", 88, 51), Span("trainer-0", 300, 51))]
                    if second_offset == 318 else
                    [(Span("receive", 88, 18), Span("trainer-0", 300, 18)),
                     (Span("receive", 106, 33), Span("trainer-0", 330, 33))])
        assert reads == expected
        assert [key for key, _ in records] == ["rank-0/piece-0", "rank-0/piece-16"]
        source = bytes(index % 251 for index in range(1024))
        # Execute only the symbolic byte spans, not any upstream transport code.
        for destination, origin in reads:
            receive[destination.offset:destination.offset + destination.nbytes] = (
                source[origin.offset:origin.offset + origin.nbytes])
        assert bytes(records[0][1]) == source[300:318]
        assert bytes(records[1][1]) == source[second_offset:second_offset + 33]
        assert sum(destination.nbytes for destination, _ in reads) == 51
    print("PASS: exact capacity, adjacent merging and gap-preserving record slices")

    state, _ = fixture(ranks=2)
    reads, records = plan_pull(state, [header(adjacent), header(adjacent)])
    assert reads == [(Span("receive", 88, 51), Span("trainer-0", 300, 51)),
                     (Span("receive", 200, 51), Span("trainer-1", 300, 51))]
    assert len(records) == 4
    assert plan_pull(state, [header(adjacent), header(None)]) is None
    try:
        plan_pull(state, [header(adjacent), header(adjacent, push=6)])
    except RuntimeError as error:
        assert "different pushes" in str(error)
    else:
        raise AssertionError("mixed-push headers must raise, not silently fall back")
    print("PASS: rank-separated reads, rank-wide fallback and mixed-push rejection")
    print("PASS: 11 isolated planner scenarios; no codec, transport, or GPU executed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-file", type=Path,
                        help="exact pinned public model_state_dict_delta_transport.py")
    args = parser.parse_args()
    if sys.version_info < (3, 10):
        parser.error("Python >= 3.10 is required by the public planner's zip(strict=True)")
    if args.source_file:
        data = args.source_file.read_bytes()
    else:
        with urlopen(SOURCE, timeout=20) as response:
            data = response.read()
    check(load_planner(data))


if __name__ == "__main__":
    main()
