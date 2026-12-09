"""Small shared-capacity slot-reuse DAG; not a full rollout/controller model."""

import argparse
import csv
import sys

from simulate_shared_rate import simulate


def pipeline(groups=3, slots=2, compute=6, copy=2, capacity=1):
    if min(groups, slots) < 1:
        raise ValueError("group and slot counts must be positive")
    jobs, dependencies = [], {}
    for group in range(groups):
        c, p = f"compute-{group}", f"copy-{group}"
        jobs.extend([(c, 0, compute), (p, 0, copy)])
        dependencies[p] = {c}
        if group >= slots:
            dependencies[c] = {f"copy-{group - slots}"}
    result = simulate(jobs, capacity, dependencies=dependencies)
    result["groups"] = [dict(group=group, slot=group % slots,
                             compute_start=result["started"][f"compute-{group}"],
                             compute_end=result["finished"][f"compute-{group}"],
                             copy_start=result["started"][f"copy-{group}"],
                             copy_end=result["finished"][f"copy-{group}"])
                        for group in range(groups)]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["groups", "slots", "group", "compute_start", "compute_end", "copy_start", "copy_end", "makespan"])
    for groups, slots in ([(n, s) for n in (1, 3, 4) for s in (1, 2)] if args.sweep else [(3, 2)]):
        result = pipeline(groups, slots)
        for row in result["groups"]:
            writer.writerow([groups, slots, row["group"], row["compute_start"], row["compute_end"],
                             row["copy_start"], row["copy_end"], result["makespan"]])


if __name__ == "__main__":
    main()
