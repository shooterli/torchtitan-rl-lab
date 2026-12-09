"""Exact CPU processor sharing with task releases, dependencies and unit work.

Capacity is split equally among ready tasks. This model does not represent
full rollout policy versions or actual hardware.
"""

import argparse
import csv
from fractions import Fraction
import sys


def simulate(jobs, capacity=1, *, dependencies=None):
    capacity = Fraction(capacity)
    jobs = [(name, Fraction(release), Fraction(work)) for name, release, work in jobs]
    if not jobs or capacity <= 0 or len({name for name, _, _ in jobs}) != len(jobs):
        raise ValueError("nonempty unique task names and positive capacity required")
    if any(release < 0 or work < 0 for _, release, work in jobs):
        raise ValueError("release and work must be nonnegative")
    names = {name for name, _, _ in jobs}
    dependencies = {name: set(preds) for name, preds in (dependencies or {}).items()}
    if set(dependencies) - names or any(preds - names for preds in dependencies.values()):
        raise ValueError("dependencies must reference existing tasks")
    resolved = set()
    while len(resolved) < len(names):
        ready = {name for name in names - resolved
                 if dependencies.get(name, set()) <= resolved}
        if not ready:
            raise ValueError("dependency cycle")
        resolved.update(ready)
    pending = sorted((release, index, name, work)
                     for index, (name, release, work) in enumerate(jobs))
    now = Fraction(0)
    active, finished, started, segments = {}, {}, {}, []
    while pending or active:
        # Drain ready zero-work chains at the same timestamp before serving work.
        while True:
            ready = [job for job in pending if job[0] <= now and
                     dependencies.get(job[2], set()) <= finished.keys()]
            if not ready:
                break
            for job in ready:
                pending.remove(job)
                _, _, name, work = job
                started[name] = now
                if work:
                    active[name] = work
                else:
                    finished[name] = now
        arrivals = [job[0] for job in pending
                    if dependencies.get(job[2], set()) <= finished.keys()]
        if not active:
            if arrivals:
                now = min(arrivals)
            elif pending:
                raise RuntimeError("unfinished tasks cannot become ready")
            continue
        rate = capacity / len(active)
        end = now + min(active.values()) / rate
        if arrivals:
            end = min(end, min(arrivals))
        segments.append(dict(start=now, end=end, rate=rate, tasks=tuple(active)))
        for name in list(active):
            active[name] -= (end - now) * rate
            if active[name] == 0:
                finished[name] = end
                del active[name]
        now = end
    return dict(started=started, finished=finished, segments=segments,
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
