"""Audit ideal CPU traces under a hypothetical exclusive trainer resource.

Compute, optimizer, and trainer push each require the entire resource for their
recorded duration. Pull and generation are excluded. No rescheduling is done.
"""

from collections import defaultdict
import csv
import json
import math
import sys


def audit(result: dict) -> dict:
    events = defaultdict(lambda: [0, 0])
    service = 0
    for row in result["trace"]:
        for begin, end, kind in [("compute_start", "compute_end", 0),
                                 ("optimizer_start", "optimizer_end", 0),
                                 ("publish_start", "push_end", 1)]:
            start, stop = row[begin], row[end]
            if not all(isinstance(t, (int, float)) and math.isfinite(t) for t in (start, stop)):
                raise ValueError("interval endpoints must be finite numbers")
            if start < 0 or stop < start or stop > result["simulated_seconds"]:
                raise ValueError("intervals must be ordered and inside the simulated duration")
            if stop > start:
                events[start][kind] += 1
                events[stop][kind] -= 1
                service += stop - start
    active = [0, 0]
    previous = busy = overlap = peak = 0
    for timestamp, deltas in sorted(events.items()):
        duration = timestamp - previous
        busy += duration if sum(active) else 0
        overlap += duration if all(active) else 0
        active = [count + delta for count, delta in zip(active, deltas)]
        if any(count not in (0, 1) for count in active):
            raise ValueError("training or push intervals overlap within their own category")
        peak = max(peak, sum(active))
        previous = timestamp
    assert active == [0, 0]
    assert math.isclose(service, busy + overlap)
    return dict(mode=result["mode"], target=result["target"],
                simulated_seconds=result["simulated_seconds"],
                resource_service_seconds=service, resource_busy_seconds=busy,
                train_push_overlap_seconds=overlap, peak_resource_users=peak,
                exclusive_resource_lower_bound=service)


def main() -> None:
    payload = json.load(sys.stdin)
    rows = [audit(result) for result in payload["results"]]
    if not rows:
        raise ValueError("input must contain results")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
