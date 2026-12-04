"""CPU event model combining rollout slots with explicit weight-publication stages."""

import argparse
from dataclasses import asdict, dataclass
import heapq
import json

from simulate_weight_stages import MODES, Settings as StageSettings, plan_step


@dataclass(frozen=True)
class Settings:
    groups: int = 24
    workers: int = 2
    generation_time: int = 2
    compute_time: int = 1
    optimizer_time: int = 1
    push_time: int = 1
    pull_time: int = 2
    slow_group: int = 0
    slow_multiplier: int = 6
    window_groups: int = 0


def simulate(settings: Settings, target: int, mode: str, *, serialize_push: bool = False) -> dict:
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode}")
    if min(settings.groups, settings.workers, settings.generation_time,
           settings.compute_time, settings.slow_multiplier) < 1:
        raise ValueError("counts, generation/compute times, and slow-multiplier must be positive")
    if min(target, settings.optimizer_time, settings.push_time, settings.pull_time,
           settings.window_groups) < 0:
        raise ValueError("target, optimizer/push/pull times, and window must be nonnegative")
    if not -1 <= settings.slow_group < settings.groups:
        raise ValueError("slow-group must be -1 or a valid group id")
    stages = StageSettings(settings.groups, settings.compute_time, settings.optimizer_time,
                           settings.push_time, settings.pull_time)
    capacity = target + 1
    now = admitted = published = generator_version = peak_active = 0
    control_ready = previous_push_end = previous_pull_end = 0
    jobs, trace, generating, publications = {}, [], [], []

    while published < settings.groups:
        # Finish all events before admitting, generating, or consuming at this time.
        while generating and generating[0][0] == now:
            _, group_id = heapq.heappop(generating)
            jobs[group_id]["state"] = "ready"
        while publications and publications[0][0] == now:
            _, version, group_id = heapq.heappop(publications)
            generator_version = version
            del jobs[group_id]
            published += 1
        if published == settings.groups:
            break

        while admitted < settings.groups and len(jobs) < capacity:
            jobs[admitted] = dict(group_id=admitted, state="waiting")
            admitted += 1
        peak_active = max(peak_active, len(jobs))
        for group_id, job in jobs.items():
            if len(generating) == settings.workers:
                break
            if job["state"] == "waiting":
                duration = settings.generation_time * (
                    settings.slow_multiplier if group_id == settings.slow_group else 1)
                job.update(state="generating", generation_start=now,
                           generation_end=now + duration, policy_version=generator_version)
                heapq.heappush(generating, (now + duration, group_id))

        pending = [group_id for group_id, job in jobs.items() if job["state"] != "consumed"]
        if now >= control_ready and pending:
            head = min(pending)
            eligible = [group_id for group_id in pending
                        if jobs[group_id]["state"] == "ready" and
                        (settings.window_groups == 0 or group_id < head + settings.window_groups)]
            if eligible:
                group_id = min(eligible)
                job = jobs[group_id]
                job["state"] = "consumed"
                row = plan_step(stages, mode, len(trace) + 1, now,
                                previous_push_end, previous_pull_end)
                row.update({key: value for key, value in job.items() if key != "state"})
                row.update(batch_wait=now - control_ready,
                           policy_age=len(trace) - job["policy_version"])
                trace.append(row)
                previous_push_end, previous_pull_end = row["push_end"], row["pull_end"]
                # Exclusive-resource policy: finish the scheduled push before
                # allowing another compute. Pull may still overlap computation.
                control_ready = (row["push_end"] if mode == "inline_push" or serialize_push
                                 else row["publish_start"])
                heapq.heappush(publications, (row["pull_end"], row["step"], group_id))

        future = [end for end, _ in generating] + [end for end, _, _ in publications]
        if len(trace) < settings.groups and control_ready > now:
            future.append(control_ready)
        if not future:
            raise RuntimeError("unfinished work has no future event")
        now = min(future)

    ages = [row["policy_age"] for row in trace]
    return dict(mode=mode, target=target, serialize_push=serialize_push,
                capacity=capacity, simulated_seconds=now,
                mean_policy_age=sum(ages) / len(ages), max_policy_age=max(ages),
                batch_wait_seconds=sum(row["batch_wait"] for row in trace),
                optimizer_wait_seconds=sum(row["optimizer_wait"] for row in trace),
                publish_wait_seconds=sum(row["publish_wait"] for row in trace),
                inline_push_seconds=settings.groups * settings.push_time
                if mode == "inline_push" else 0,
                resource_push_wait_seconds=settings.groups * settings.push_time
                if serialize_push and mode != "inline_push" else 0,
                final_drain_seconds=settings.pull_time
                + (0 if mode == "inline_push" or serialize_push else settings.push_time),
                peak_active=peak_active, trace=trace)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name, field in Settings.__dataclass_fields__.items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=field.default)
    parser.add_argument("--targets", nargs="+", type=int, default=[0, 1, 3])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--serialize-push", action="store_true",
                        help="finish each push before the next compute on an exclusive trainer resource")
    args = parser.parse_args()
    settings = Settings(**{name: getattr(args, name) for name in Settings.__dataclass_fields__})
    try:
        results = [simulate(settings, target, mode, serialize_push=args.serialize_push)
                   for target in args.targets for mode in args.modes]
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(dict(settings=asdict(settings), results=results), indent=2))
    else:
        print("target mode         seconds batch_wait optim_wait publish_wait resource_push age_mean age_max")
        for row in results:
            print(f"{row['target']:6} {row['mode']:12} {row['simulated_seconds']:7} "
                  f"{row['batch_wait_seconds']:10} {row['optimizer_wait_seconds']:10} "
                  f"{row['publish_wait_seconds']:12} {row['resource_push_wait_seconds']:13} "
                  f"{row['mean_policy_age']:8.3f} "
                  f"{row['max_policy_age']:7}")


if __name__ == "__main__":
    main()
