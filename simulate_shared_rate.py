"""Exact CPU processor-sharing example with fixed task releases and unit work.

Capacity is split equally among active tasks. This standalone model does not
yet feed completion times back into rollout slots or represent actual hardware.
"""

import argparse
import csv
from fractions import Fraction
import sys


def simulate(jobs, capacity=1):
    capacity = Fraction(capacity)
    jobs = [(name, Fraction(release), Fraction(work)) for name, release, work in jobs]
    if not jobs or capacity <= 0 or len({name for name, _, _ in jobs}) != len(jobs):
        raise ValueError("nonempty unique task names and positive capacity required")
    if any(release < 0 or work < 0 for _, release, work in jobs):
        raise ValueError("release and work must be nonnegative")
    pending = sorted((release, index, name, work)
                     for index, (name, release, work) in enumerate(jobs))
    now = Fraction(0)
    active, finished, segments = {}, {}, []
    while pending or active:
        while pending and pending[0][0] <= now:
            release, _, name, work = pending.pop(0)
            if work:
                active[name] = work
            else:
                finished[name] = release
        if not active:
            if pending:
                now = pending[0][0]
            continue
        rate = capacity / len(active)
        end = now + min(active.values()) / rate
        if pending:
            end = min(end, pending[0][0])
        segments.append(dict(start=now, end=end, rate=rate, tasks=tuple(active)))
        for name in list(active):
            active[name] -= (end - now) * rate
            if active[name] == 0:
                finished[name] = end
                del active[name]
        now = end
    return dict(finished=finished, segments=segments,
                makespan=max(finished.values()),
                busy_time=sum((s["end"] - s["start"] for s in segments), Fraction(0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true", help="write nine release/capacity cases as CSV")
    args = parser.parse_args()
    if args.sweep:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["capacity", "push_release", "compute_finish", "push_finish", "makespan", "busy_time"])
        for capacity in (Fraction(1, 2), Fraction(1), Fraction(2)):
            for release in (0, 2, 8):
                result = simulate([("compute", 0, 6), ("push", release, 2)], capacity)
                writer.writerow([capacity, release, result["finished"]["compute"],
                                 result["finished"]["push"], result["makespan"], result["busy_time"]])
    else:
        result = simulate([("compute", 0, 6), ("push", 2, 2)])
        for segment in result["segments"]:
            print(f"{segment['start']}-{segment['end']}: "
                  f"{','.join(segment['tasks'])}, each rate={segment['rate']}")
        print(f"finish: compute={result['finished']['compute']}, push={result['finished']['push']}")


if __name__ == "__main__":
    main()
