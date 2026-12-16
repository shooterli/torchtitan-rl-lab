"""Execute the pinned public reader's chunk planner without importing Torch.

Only RemoteRead, _Part, _ALIGNMENT and DoubleBufferedReader.__init__ are loaded.
No memory registration, tensor copies, transport calls, or GPU allocations.
"""

import argparse
import ast
import __future__
import hashlib
from itertools import product
from pathlib import Path
from typing import NamedTuple
from urllib.request import urlopen


REVISION = "d51aa52c90f6392b716f36dca194fa360bee4577"
SOURCE = (f"https://raw.githubusercontent.com/pytorch/torchtitan/{REVISION}/"
          "torchtitan/rl/transport/_double_buffered_reader.py")
BLOB_SHA = "55bc6a796969aa21fa08f085dcd02815de10d2dc"


class RemoteSpan(NamedTuple):
    key: str
    offset: int
    nbytes: int

    def slice(self, offset, nbytes):
        assert 0 <= offset <= offset + nbytes <= self.nbytes
        return RemoteSpan(self.key, self.offset + offset, nbytes)


def load_planner(data):
    digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if digest != BLOB_SHA:
        raise ValueError("source does not match the pinned public Git blob")
    tree = ast.parse(data, filename=SOURCE)
    selected = [node for node in tree.body
                if ((isinstance(node, ast.ClassDef) and node.name in {"RemoteRead", "_Part"})
                    or (isinstance(node, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == "_ALIGNMENT"
                                for t in node.targets)))]
    owner = next(node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == "DoubleBufferedReader")
    owner.body = [node for node in owner.body
                  if isinstance(node, ast.FunctionDef) and node.name == "__init__"]
    assert len(selected) == 3 and len(owner.body) == 1
    namespace = {"NamedTuple": NamedTuple}
    exec(compile(ast.Module(body=selected + [owner], type_ignores=[]), SOURCE, "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace["DoubleBufferedReader"], namespace["RemoteRead"]


def build(reader_type, read_type, specs, limit):
    reads = [read_type(RemoteSpan(f"g{i}", 1000 * (i + 1), nbytes),
                       nbytes, row, f"g{i}", ())
             for i, (nbytes, row) in enumerate(specs)]
    reader = reader_type(None, reads, buffer_nbytes=limit, timeout_s=lambda _: 60)
    # Independent invariants: bytes covered once, whole rows, bounded disjoint
    # staging slices, source offsets preserved, and reads remain in order.
    next_row = [0] * len(reads)
    read_order = []
    ends = []
    for chunk in reader._chunks:
        assert chunk
        end = 0
        for part in chunk:
            read = reads[part.read]
            assert part.num_rows > 0 and part.first_row == next_row[part.read]
            assert part.nbytes == part.num_rows * read.row_nbytes
            assert part.offset % 16 == 0 and end <= part.offset
            end = part.offset + part.nbytes
            assert end <= limit
            assert part.remote == RemoteSpan(read.key,
                                            read.remote.offset + part.first_row * read.row_nbytes,
                                            part.nbytes)
            next_row[part.read] += part.num_rows
            read_order.append(part.read)
        ends.append(end)
    assert next_row == [read.nbytes // read.row_nbytes for read in reads]
    assert read_order == sorted(read_order)
    assert reader._buffer_nbytes == max(ends, default=0)
    assert reader._buffers == [] and reader._work is None
    return reader


def summary(reader):
    return [[(p.read, p.first_row, p.num_rows, p.offset, p.nbytes) for p in chunk]
            for chunk in reader._chunks]


def check(reader_type, read_type):
    def plan(specs, limit):
        return build(reader_type, read_type, specs, limit)

    assert summary(plan([], 64)) == []
    assert summary(plan([(0, 8)], 64)) == []
    exact = plan([(64, 16), (64, 16)], 64)
    assert summary(exact) == [[(0, 0, 4, 0, 64)], [(1, 0, 4, 0, 64)]]

    crossing = plan([(32, 8), (144, 8), (16, 8)], 64)
    assert summary(crossing) == [[(0, 0, 4, 0, 32), (1, 0, 4, 32, 32)],
                                 [(1, 4, 8, 0, 64)],
                                 [(1, 12, 6, 0, 48), (2, 0, 2, 48, 16)]]
    print("Cross-group 64-byte chunks:", summary(crossing))

    padding = plan([(10, 2), (6, 2), (8, 2)], 32)
    assert summary(padding) == [[(0, 0, 5, 0, 10), (1, 0, 3, 16, 6)],
                                [(2, 0, 4, 0, 8)]]
    assert padding._buffer_nbytes == 22
    print("Alignment example: payloads [16, 8], buffer extent 22 bytes")

    rows = plan([(96, 24)], 64)
    assert summary(rows) == [[(0, 0, 2, 0, 48)], [(0, 2, 2, 0, 48)]]
    for specs, limit, error_type in [([(16, 16)], 8, ValueError),
                                      ([(10, 4)], 32, AssertionError)]:
        try:
            plan(specs, limit)
        except error_type:
            pass
        else:
            raise AssertionError(f"expected {error_type.__name__} for {specs}")
    print("PASS: eight named cases, including whole-row and oversize rejection")

    count = 0
    for limit, row0, row1, n0, n1 in product(
            (16, 24, 32, 48, 64), (1, 2, 4, 8, 16), (2, 8), (0, 1, 3, 7), (0, 2, 5)):
        plan([(row0 * n0, row0), (row1 * n1, row1)], limit)
        count += 1
    assert count == 600
    print("PASS: 600 coverage/alignment/bounds cases; no tensor or GPU execution.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-file", type=Path,
                        help="exact pinned public _double_buffered_reader.py")
    args = parser.parse_args()
    if args.source_file:
        data = args.source_file.read_bytes()
    else:
        with urlopen(SOURCE, timeout=20) as response:
            data = response.read()
    check(*load_planner(data))


if __name__ == "__main__":
    main()
