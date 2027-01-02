# TitanRL rollout scheduling study

[在线阅读 TitanRL 学习手册](https://shooterli.github.io/torchtitan-rl-lab/) · [Markdown 目录](docs/index.md) · [shooterli 的 GitHub 主页](https://github.com/shooterli)

无需 GPU 即可运行 [CPU 调度实验](docs/cpu-scheduling.md)。在仓库根目录执行 `python3 simulate_scheduling.py`，比较慢任务、缓冲深度和策略年龄。

用 `python3 simulate_scheduling.py --sync-time 3 --overlap-sync` 运行 [有限同步重叠实验](docs/cpu-sync-overlap.md)，单独查看等 batch 与等参数更新的时间。所有结果均为 CPU 虚拟时间模拟。

用 `python3 simulate_weight_stages.py` 运行 [push/pull 分阶段实验](docs/cpu-weight-stages.md)，在 batch 始终就绪的假设下核对优化器等待、发布等待与完整收尾时间。

用 `python3 simulate_rollout_pipeline.py` 运行 [整合 rollout 槽位的分阶段实验](docs/cpu-rollout-pipeline.md)，同时观察有限生成资源、版本可见性和三类等待。

用 `python3 validate_native_cap_plan.py` 检查 [新版 native-cap 双组实验设计](docs/native-cap-plan.md)，固定共同版本、生成器上限和页规则，并列出尚缺的启动证据。这是设计清单，不是新版训练 recipe。

## Question

When does overlapping rollout generation with policy updates improve end-to-end throughput, and what policy lag does that overlap introduce?

The experiment recipes, fixed-cap patch, and throughput analyzer are ready for a smoke test. The local checks used synthetic telemetry. GPU measurements are pending.

## Upstream baseline

Start with [TorchTitan v0.4.0](https://github.com/pytorch/torchtitan/releases/tag/v0.4.0). The [TitanRL architecture](https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan/rl/README.md#architecture) separates generation and training and links them through a rollout work buffer. The upstream documentation identifies `target_offpolicy_steps=0` as the synchronous control. A positive setting enables overlap. The controller also exposes `windowed_fifo_batches`, which can bound how far slow rollout groups exceed the target. Keep this setting fixed for the first comparison.

## First experiment

- Start from the public [DAPO Math recipe](https://github.com/pytorch/torchtitan/tree/v0.4.0/torchtitan/rl/examples/dapo_math). Identify the smallest supported public config and its device requirements before scheduling a run.
- Compare `target_offpolicy_steps=0` with one supported positive setting. Keep the model, dataset, hardware, trainer/generator placement, batch size, generation limits, and seed fixed.
- Record post-warm-up wall time per update, generated tokens per second, and the distribution of policy lag in optimizer steps. Confirm the exact metric names and semantics in the versioned code before collecting results.
- Report reward as a sanity check. Treat a short run as a systems measurement and leave conclusions about learning quality for a longer controlled experiment.
- If compatible GPUs are unavailable, inspect existing CPU coverage for rollout scheduling and build or run a small scheduling reproduction. Label any synthetic measurements as such.

## Smoke test

The local `smoke_recipe.py` wraps the upstream Qwen3-0.6B alphabet-sort recipe. Both configurations run ten optimizer steps on six CUDA GPUs with one turn per sample and validation disabled. `sync_smoke` uses a rollout target of 0 and `async_smoke` uses 1. The stock controller derives a vLLM sequence cap of 64 and 128 respectively with the default topology. This run checks launch and logging for the stock settings. A follow-up comparison with a fixed cap is needed to isolate scheduling.

From a checkout of TorchTitan at `45e33cd413b64cb37a7840cfd3c9765d3c639ae1` (`v0.4.0`), follow the upstream RL environment setup and place the public `Qwen/Qwen3-0.6B` checkpoint in `assets/hf/Qwen3-0.6B`. Set `TITANRL_LAB` to the absolute path of this directory. Each invocation creates a fresh output directory because the generator exporter appends JSONL. [TitanRL setup](https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan/rl/README.md#prerequisites)

```bash
(
  set -e
  : "${TITANRL_LAB:?Set TITANRL_LAB to the local experiment directory}"
  mkdir -p outputs/rl
  run_dir=$(mktemp -d "$PWD/outputs/rl/rollout-smoke.XXXXXX")
  printf 'Smoke-test output: %s\n' "$run_dir"
  for arm in sync_smoke async_smoke; do
    PYTHONPATH="$PWD:$TITANRL_LAB${PYTHONPATH:+:$PYTHONPATH}" \
      OTEL_METRICS_EXPORTER=jsonl VLLM_LOG_STATS_INTERVAL=1 \
      python -m torchtitan.rl.train --module smoke_recipe --config "$arm" \
        --output-dir "$run_dir/$arm"
  done
)
```

Check the console for ten optimizer steps and the `timing/step/total` and `train_batch/policy_age` metrics. Confirm that `vllm_metrics/` contains multiple snapshots of `vllm.generation_tokens` with increasing timestamps and the same counter start time. Use a longer run if ten steps leave too few post-warm-up snapshots.

### Compare generated tokens per second

Set `RUN_DIR` to the printed output directory containing `sync_smoke/` and `async_smoke/`. Choose the same snapshot offsets for both arms after checking that both measurement windows fall inside active training after warm-up. The command below compares the third through eighth snapshots in each arm.

```bash
python "$TITANRL_LAB/compare_generation.py" "$RUN_DIR" \
  --skip-snapshots 2 --intervals 5
```

The script expects one generator log per arm, as in the smoke recipe, and reports the cumulative token delta divided by elapsed time from that arm's export timestamps. Use console metrics for trainer step time and policy age. The ten-step run primarily checks instrumentation, and useful throughput estimates require a longer steady-state window.

### Hold the generator sequence cap fixed

Version note: upstream `21cc274d` adds native `config.generator.max_num_seqs`. The recipes and patch below still target v0.4.0; see the [native-cap migration guide](docs/native-generator-cap.md) before moving to a newer baseline.

Apply the local patch from the pinned TorchTitan checkout. The patch adds an optional cap before the controller hands the value to the generator, so the scheduler and CUDA graph configuration receive the same value. The fixed-cap recipes use 128 in both arms, matching the stock asynchronous setting.

```bash
git apply --check "$TITANRL_LAB/fixed-generator-cap.patch" &&
  git apply "$TITANRL_LAB/fixed-generator-cap.patch"
```

Run the same launch loop with `sync_fixed_cap async_fixed_cap` as the two recipe names. Check that startup logs report `max_num_seqs=128` in both arms. Add `--fixed-cap` to the analyzer command to read these output directories.

The patch targets public TorchTitan source. See the [upstream license](https://github.com/pytorch/torchtitan/blob/v0.4.0/LICENSE).

## Work log

### 2026-11-09

- Verified the public v0.4.0 release and the synchronous configuration knob in the versioned TitanRL documentation.
- Selected rollout scheduling as the first comparison because the same experiment measures throughput and a correctness-relevant side effect, policy lag.
- Next: trace the chosen recipe to the controller and verify which logged fields measure lag and throughput. No GPU run or benchmark results yet.

### 2026-11-10

- Traced the v0.4.0 controller from [buffer sizing](https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan/rl/controller/controller.py#L156-L218) to [batch consumption](https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan/rl/controller/controller.py#L1100-L1133). With `P` prompt groups per step and target `S`, the buffer has `(S + 1) * P` active slots and one rollout worker per slot. Actual lag is measured at consumption.
- Verified the [metric definitions](https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan/rl/controller/metrics.py). `timing/step/total` covers the controller's trainer step, including batch wait. `perf/trainer/tokens_per_second_full_step` counts valid **training** tokens, not generated tokens. `train_batch/policy_age` and `train_batch/policy_age_max` summarize the trainer policy version minus each sample's stored minimum version. See the 2026-11-11 note for the v0.4.0 multi-turn caveat. `train_batch/pct_samples_over_target_age` uses each run's own target, so compare mean and max across runs and use a common age threshold if collecting per-sample data.
- Found an experiment-design issue in [v0.4.0 actor setup](https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan/rl/controller/controller.py#L575-L609). The controller derives the generator's `max_num_seqs` from rollout concurrency and validation size. Varying the buffer target can therefore also change vLLM's sequence cap and CUDA graph capture sizes. Record the effective cap for each arm. Report the stock comparison as an end-to-end configuration effect, and hold the cap fixed in a separate comparison if isolating the effect of scheduling.
- Identified two public recipes. [DAPO Math](https://github.com/pytorch/torchtitan/tree/v0.4.0/torchtitan/rl/examples/dapo_math) uses eight GPUs and 150 steps. [Qwen3-0.6B alphabet sort](https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan_recipes/rl/alphabet_sort.py#L102-L171) is a smaller 10-step smoke test with two trainer GPUs and four generator GPUs. Reserve the short recipe for validating launch and metrics.
- No new release since v0.4.0. Upstream main merged [#5944](https://github.com/pytorch/torchtitan/pull/5944), which changes how the generator cap is derived, and [#5228](https://github.com/pytorch/torchtitan/pull/5228), which lets periodic validation run alongside training. Keep the baseline pinned to v0.4.0 so those changes do not enter the first comparison.
- Next: trace completion-token accounting and confirm which validation settings keep the smoke test and measurement window comparable. Findings above are from reading public source. No GPU run yet.

### 2026-11-11

- Found a measurement bug relevant to the experiment. In [v0.4.0's sample builder](https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan/rl/trainer/training_sample_builder.py#L350-L398), a multi-turn segment keeps the opening turn's minimum policy version, even if a later turn uses an older one. The stored age can therefore be too low. [#5954](https://github.com/pytorch/torchtitan/pull/5954) fixes the minimum across turns on main. For the first v0.4.0 smoke test, set the alphabet-sort dataset's `max_turns=1` in both arms. The [dataset defaults to three turns](https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan/rl/examples/alphabet_sort/data.py#L58-L74). For a subsequent multi-turn experiment, use a baseline that includes the fix and record the exact commit.
- In v0.4.0, `validation.steps=0` skips both the blocking start and end validation and makes the validation contribution to the derived generator cap zero. Hold this at zero in both throughput arms. Run the held-out reward check separately with identical validation settings for both arms. [Controller validation](https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan/rl/controller/controller.py#L760-L817) · [Validation sample selection](https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan/rl/rollout/rollouter.py#L145-L154)
- For generator throughput, use the delta of the cumulative `vllm.generation_tokens` counter divided by elapsed wall time across a shared post-warm-up interval. Enable `generator.engine.stat_logger` and use `OTEL_METRICS_EXPORTER=jsonl` to capture it locally. Validate that the smoke run exports enough snapshots, and count each distinct generator engine stream once. `rollout/output_tokens` summarizes completion length per turn, and the default JSONL rollout recorder samples extreme rewards, so neither gives a total generated-token count. [vLLM observability](https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan/rl/observability/metrics/README.md) · [Rollout recorder](https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan/rl/rollout/recorder.py)
- No new release. Main also added an [SGLang engine](https://github.com/pytorch/torchtitan/pull/5812). Keep vLLM fixed across both arms to avoid mixing an engine comparison with a scheduling comparison.
- Next: turn the single-turn, validation-off smoke-test settings into a reproducible recipe and verify the exported counter schema. The findings above are from public source review. No GPU run yet.

### 2026-11-12

- Added the two local smoke-test configurations and launch commands. They use the same public recipe, disable W&B and validation, restrict the dataset to single-turn prompts, and enable local vLLM token telemetry.
- Verified the local recipe's Python syntax and exercised both configuration functions with stand-ins for the upstream config objects. Used the real OpenTelemetry SDK on CPU to generate two synthetic snapshots and verified the cumulative counter schema and a known increment. The full TorchTitan launch and actual generator exports still require CUDA.
- No new upstream release. Reviewed [#5982](https://github.com/pytorch/torchtitan/pull/5982), which corrects generator weight loading for an FSDP-sharded output head in stream-ordered loading. The smoke test uses the dense Qwen3 tensor-parallel generator and does not exercise that configuration.
- Next: build a small local analyzer for paired JSONL snapshots and verify it rejects resets and missing streams before processing GPU results.

### 2026-11-13

- Implemented `compare_generation.py` for the single-generator smoke recipe. A CPU check using synthetic exports from the OpenTelemetry SDK recovered the known rates of 30 and 45 tokens/s. The script rejected a reset, insufficient samples, and missing or duplicate generator logs. These values validate the analyzer and are synthetic.
- No new release. Upstream main merged [#5990](https://github.com/pytorch/torchtitan/pull/5990), which lets rollout callers send token payloads directly to generators after reserving a slot with the router. This changes generation overhead and is a separate variable from buffer depth. Both smoke arms use the pinned v0.4.0 routing path.
- Next: trace how to hold the vLLM sequence cap constant in both arms and verify that the chosen override reaches both the scheduler and graph capture settings. CUDA launch and telemetry are still pending.

### 2026-11-14

- Traced the controller's `max_num_seqs` to both `EngineArgs` and the CUDA graph builder. The upstream `extra_engine_args` helper rejects a second value for this key. Added a local patch at the controller boundary and two opt-in recipes that fix the cap at 128. [Controller handoff](https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan/rl/controller/controller.py#L596-L635) · [vLLM engine options](https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan/rl/generator/vllm/engine.py#L280-L313)
- The patch applies to the pinned public source. A local check of the cap calculation reproduced 64 and 128 for the stock pair and 128 for both fixed arms. The analyzer accepted both fixed-cap run names with synthetic JSONL. Runtime verification of the resolved vLLM settings still needs a CUDA run.
- No new release in the review window. Main merged an [opt-in weight transfer path](https://github.com/pytorch/torchtitan/pull/5997). Weight transfer time can affect the benefit of overlap, so both arms use the same v0.4.0 transport.
- Weekly summary. The experiment has paired run recipes, a fixed-cap control, and a local throughput analyzer tested with synthetic logs. Next week, run the paired six-GPU smoke test when suitable CUDA resources are available and inspect the cap, token counter, step time, and policy age before planning a longer measurement.

### 2026-11-16

- Traced the v0.4.0 weight publication and load path, including the two trainer wait points and the condition for releasing rollout group slots. Added a [weight sync walkthrough](docs/weight-sync.md) with a hand-calculated timeline and exposed the timing metrics in both smoke-test arms.
- No new release. Upstream main moved [Verifiers group execution to rollout workers](https://github.com/pytorch/torchtitan/pull/5511). The alphabet-sort smoke test uses native rollouts, so the change does not affect the pinned comparison.
- The walkthrough uses public source and an illustrative timeline. GPU measurements are pending. The next run should check which portion of weight transfer falls inside explicit waits and whether batch wait changes across arms.

### 2026-11-17

- No new release. Main merged [#6097](https://github.com/pytorch/torchtitan/pull/6097), which stages local shards on the trainer and unpacks noncontiguous pieces on the generator. Added a [walkthrough of the layout mismatch](docs/weight-transport.md) with a checked 4×4 example and the upstream microbenchmark's scope.
- The new transport is a separate experiment variable. Keep TorchStore and v0.4.0 in the scheduling comparison. No local GPU measurements yet.

### 2026-11-18

- Main merged [#5995](https://github.com/pytorch/torchtitan/pull/5995), which rejects unsupported FLUX TP, EP, and PP configurations early. Added a [configuration walkthrough](docs/flux-parallelism.md) covering per-layout checks, model-build-time parallelism, and a verified BF16 weight-memory example.
- No new release. Main also [changed the default RL state-dict transport](https://github.com/pytorch/torchtitan/pull/6125). This reinforces keeping an exact source revision and transport in the paired scheduling experiment.
- Reviewed public code and checked the memory arithmetic. Full upstream CPU tests and GPU measurements remain pending. Next, connect model layout checks to a saved run manifest before comparing measured performance.

### 2026-11-19

- Added a [run-recording guide](docs/run-records.md) and enabled `resolved_config.json` output in all four recipes. Verified the public v0.4.0 save and print paths and checked the recipe settings locally.
- Upstream remains at v0.4.0. Reviewed [#5662](https://github.com/pytorch/torchtitan/pull/5662), which preserves explicit allocator settings. Record the effective environment when moving to a newer revision.
- Next: compare the saved configs and derived sequence caps from a CUDA smoke run before collecting a longer measurement window.

### 2026-11-20

- No new release. Reviewed [activation offload](https://github.com/pytorch/torchtitan/pull/6020) and the [FSDP2 copy-in ordering fix](https://github.com/pytorch/torchtitan/pull/6137). Added a [bandwidth and timing walkthrough](docs/activation-offload.md), pinned to `2377d43`, explaining remat selection and parameter-first H2D ordering.
- Verified the illustrative overlap calculation and local documentation links. GPU measurements remain pending. The next performance comparison should record FSDP stream mode alongside offload policy.

### 2026-11-21

- No new release. Reviewed [#5451](https://github.com/pytorch/torchtitan/pull/5451) and added a [truncation reward guide](docs/truncation-reward.md) with checked weighted-score and truncation-rate examples. Added a version note to the weight-sync guide after [#5235](https://github.com/pytorch/torchtitan/pull/5235) changed push scheduling on main.
- Weekly summary. Published six updates this week covering weight sync, cross-layout transport, FLUX validation, reproducible configs, activation offload, and reward handling. Both smoke arms save their resolved configuration. Checks cover public source, local recipe fields, links, and hand-calculated examples. GPU measurements remain pending.
- Next week: add a small CPU-executable rollout scheduling example to connect buffer depth, stragglers, and policy age, and pair it with explicit assumptions before interpreting any simulated throughput.

### 2026-11-22

- Added a deterministic CPU discrete-event scheduler, trace output, a documented three-group timeline, and nine scenario summaries. Kept generator workers fixed across buffer-depth comparisons and documented startup, finite-workload, and instantaneous-weight-sync assumptions.
- Verified the serial closed form, a straggler completion-order case, and accounting/resource invariants across 81 parameter combinations. Published the [experiment and results](docs/cpu-scheduling.md). These are simulation results. GPU throughput and reward measurements remain pending.

### 2026-11-23

- Ran a [worker-count ablation](docs/cpu-worker-sweep.md) over 1, 2, and 4 workers at each buffer target, publishing nine measured simulation summaries and trace-derived peak generation concurrency. Checked the 59-second single-worker timeline and 26-second training lower bound.
- No new release. Reviewed [Intel XPU support in the stock RL path](https://github.com/pytorch/torchtitan/pull/5402). The current CPU simulation uses the standard library; actual accelerator recipes still require their device-specific dependencies and configuration.
- Existing scheduler tests passed. The next simulation step is nonzero weight synchronization at fixed worker count. GPU throughput and reward measurements remain pending.

### 2026-11-24

- No new release. Reviewed [#6124](https://github.com/pytorch/torchtitan/pull/6124), which forwards failed weight pulls to the trainer's batch queue and gathers in-flight controller tasks at teardown. Added a [failure walkthrough](docs/pull-failure.md) and a CPU asyncio example that checks both a stranded consumer and propagation of the original exception.
- Ran the example with asyncio debug checks and warnings treated as errors. It leaves no pending tasks at shutdown. Actual transport failures and remote actor cancellation remain untested locally.
- Next: continue the scheduling model with explicit weight-sync latency, keeping this failure dependency in mind when deciding when slots are released.

### 2026-11-25

- Added a blocking `--sync-time` stage to the CPU scheduler. Generator versions and active slots advance only when synchronization finishes. Trace records now include `sync_end`; runtime accounting includes the final synchronization.
- Published [nine latency scenarios](docs/cpu-sync-latency.md). Verified all earlier zero-sync summaries, a serial closed form, delayed generator version visibility, and 243 resource/window/sync combinations.
- Upstream remains at v0.4.0. Reviewed the current change list, including local and distributed CPU KV offload integrations (#5847 and #5727). These generator storage features are outside this synthetic scheduling model. GPU measurements remain pending.

### 2026-11-26

- No new release. Reviewed [#6189](https://github.com/pytorch/torchtitan/pull/6189), which derives per-rank read deadlines from planned bytes and identifies failed generators. Added a [deadline guide](docs/weight-read-deadline.md) with checked byte-to-time examples, early logging versus final aggregation, and in-flight read cleanup implications.
- Verified the public source paths, timing arithmetic, and internal documentation links. RDMA failure handling remains untested locally. Next: use explicit synchronization events in the simulator to study a bounded overlap model.

### 2026-11-27

- Added opt-in one-sync overlap to the CPU scheduler. The next computation can run during the prior publication, but its update waits for that publication to finish. Slots remain occupied through synchronization; traces separate compute completion, update completion, and update wait.
- Published [18 reproducible scenarios](docs/cpu-sync-overlap.md) and their CSV generator. At three-second sync and target 3, the simulated total falls from 98 to 75 seconds, with 45 seconds waiting to update and maximum policy age increasing from 3 to 4. These are synthetic results under independent-resource assumptions.
- Verified six tests, including 1,458 parameter combinations and a hand-calculated 14-to-12-second example; rechecked all earlier result CSVs and documentation links. No GPU run. Next: separate trainer push from generator pull before modeling resource contention.
- No new release (v0.4.0). Reviewed [#6321](https://github.com/pytorch/torchtitan/pull/6321), which compiles Qwen3.5 and Flash-Next gating regions. It does not change this CPU scheduler or the pinned Qwen3-0.6B recipe.

### 2026-11-29 (delayed 2026-11-28 scheduled run)

- Separated compute, optimizer, push, and pull in an independent always-ready-batch CPU model. Compared a conservative full-publication barrier, v0.4.0's split barriers, and the inline-push order at `cb790dd`. Documented that actor event-loop delays are outside this model.
- Published [18 scenarios and closed forms](docs/cpu-weight-stages.md). With a one-second compute and optimizer and 24 updates, changing a three-second sync from all-push to one-second push plus two-second pull reduces the ideal split model from 97 to 74 virtual seconds. An instantaneous optimizer removes the combined-versus-split runtime difference.
- Verified four new tests with 729 parameter/order combinations, all six existing scheduler tests, CSV reproduction, command examples, and local documentation links. Results are independent CPU simulations; no GPU measurements.
- No new release (v0.4.0). Reviewed merged [#6428](https://github.com/pytorch/torchtitan/pull/6428), reverting a KV-offload change that had landed before its vLLM upgrade dependencies. Keep the pinned public release and environment together; this does not affect the standard-library models.
- Weekly summary (Nov 23–29): published worker-count controls, failed-pull propagation, blocking sync latency, read deadlines, bounded overlap, and split push/pull timelines. The accumulated checks connect resource limits, policy visibility, error propagation, and wait attribution. Next: integrate split publication events with rollout slots before adding resource contention. This run started after midnight Beijing time; the commit uses its actual Nov 29 timestamp.

### 2026-11-30

- No new release (v0.4.0). Reviewed merged [#6373](https://github.com/pytorch/torchtitan/pull/6373), which excludes current and future checkpoint directories from purge selection and retention counting.
- Added a [checkpoint-retention walkthrough](docs/checkpoint-retention.md) and an executable isolated-method check. It loads only the public parser and purge method at the exact parent/fixed revisions, injects storage/validity fixtures, and verifies four queue-selection results without importing TorchTitan or writing/deleting checkpoint files.
- Verified that the fixed method keeps `step-2` from being displaced by valid future `step-4`, protects future `tmp_step-6`, and continues ignoring noncanonical `tmp_step-02`. Checked the documented output and local links. This is public-source execution with fake dependencies, not a distributed writer or remote-storage race reproduction.
- Next: return to integrating split publication events with rollout slots. GPU measurements and full checkpoint-manager integration remain pending.

### 2026-12-01

- Integrated split weight publication with finite rollout slots, fixed generator workers, stragglers, and version visibility. Reused the stage planner in both models. Slots release at each group's `pull_end`, and generators see that publication's version rather than the latest optimizer update.
- Published [18 integrated scenarios](docs/cpu-rollout-pipeline.md), a CSV generator, and a three-group timeline. Under the default ideal-resource assumptions at target 3, split barriers reduce the conservative control from 99 to 76 virtual seconds while maximum policy age rises from 3 to 4. These include a one-second optimizer, unlike the earlier zero-optimizer scheduler.
- Verified six new tests, including 1,296 invariant combinations and reductions to both earlier models; all ten previous tests passed. Reproduced both stage CSVs and checked documented commands, arithmetic, and internal links. No GPU training or real actor execution.
- Upstream remains at v0.4.0. Reviewed merged [DistMuon TP storage-to-compute layouts](https://github.com/pytorch/torchtitan/pull/5678) and the [64-GPU Muse Spark recipe](https://github.com/pytorch/torchtitan/pull/5882). These optimizer/layout and scale-recipe changes are separate variables from the pinned RL comparison and do not alter the standard-library model.
- Next: model shared-resource constraints before treating ideal overlap as a performance prediction. GPU measurements remain pending.

### 2026-12-03 (delayed 2026-12-02 scheduled run)

- Upstream remains at v0.4.0. Reviewed merged [#6132](https://github.com/pytorch/torchtitan/pull/6132), which overlaps ordinary Trainer metric reads with the next step. Published an [async-metrics guide](docs/async-metrics.md), pinned to `9a03490a`, covering snapshots, device-event windows, deferred output, and normal-end flushes.
- Verified the public call paths and confirmed that the same revision's RL trainer still materializes grad-norm and auxiliary-loss scalars. The ordinary Trainer change must not be interpreted as removing TitanRL's host synchronizations.
- Checked the 4,096-token window example with exact rational arithmetic: 32,000 token/s for the matched window, versus a 20% underestimate or 25% overestimate from mismatched time/count boundaries. Validated local links. These are illustrative calculations and source review, not GPU measurements or upstream test execution.
- Next: continue shared-resource constraints in the rollout model, keeping metric collection separate from output timing. This delayed run uses its actual Dec 3 commit timestamp; no contribution is backdated.

### 2026-12-03 (regular scheduled run)

- Added an [exclusive trainer-resource audit](docs/trainer-resource.md) over the integrated CPU traces. It measures compute/optimizer versus push overlap without changing schedules, and reports a necessary service-time lower bound under an explicit hypothetical exclusive-resource assumption.
- Published nine cases: the all-push, target-3 split schedule needs 120 service seconds inside a 99-second ideal run, exposing 23 seconds of overlap. This falsifies that schedule under the exclusive-resource assumption; it is not a measured bandwidth penalty or a rescheduled runtime prediction.
- Verified three new tests, including interval boundaries, malformed inputs and 54 model settings, plus the 16 prior simulation tests. Reproduced the CSV, checked its article table and local links. All results are CPU calculations; no GPU profiler measurements.
- No new release (v0.4.0). Reviewed merged [#6511](https://github.com/pytorch/torchtitan/pull/6511), which removes a manual dummy forward duplicated by vLLM 0.34. This engine-version correction does not change the pinned baseline or the standard-library resource audit.
- Next: implement an explicit contention policy and re-run slot/version events; do not add overlap duration directly to the old makespan.

### 2026-12-04

- Implemented opt-in `--serialize-push` in the integrated rollout model: each scheduled push finishes before another compute starts, while pull can overlap. Recomputed slot releases, batch waits and published versions under this explicit exclusive-resource policy.
- Published [36 ideal/exclusive scenarios](docs/exclusive-pipeline.md). At target 3, all-push split execution changes from 99 to 122 virtual seconds. With one-second push and two-second pull, removing the same 23 seconds of overlap leaves the total at 76 seconds, showing why overlap cannot simply be added to makespan.
- Verified three new tests including 108 resource configurations, hand timelines, version visibility, accounting and reductions to inline-push/zero-push controls. All 19 prior tests passed; prior CSVs and new CSV/table outputs reproduced. CPU simulation only; no GPU resource contention was measured.
- No new release (v0.4.0). Reviewed merged [#6406](https://github.com/pytorch/torchtitan/pull/6406), which replays top-k/top-p kept sets in policy loss. Sampling-distribution changes remain a separate experiment variable from this resource-policy comparison.
- Next: add a calibrated shared-rate policy before interpreting overlap as hardware performance.

### 2026-12-05

- No new release (v0.4.0). Reviewed merged [DistMuon CPU-offload prefetching #6453](https://github.com/pytorch/torchtitan/pull/6453) at `a6a82b01`. Added a [source walkthrough and staging-slot example](docs/offload-prefetch.md) covering communication lookahead, caller-stream compute, event ordering, host-buffer reuse and retained pinned capacity.
- Ran an independent standard-library example: four H2D/compute/D2H jobs take 24 virtual seconds with one slot and 15 with two under explicitly independent-engine assumptions. Checked six resource/lifetime cases, the hand timeline, memory arithmetic and documentation links. No upstream optimizer, CUDA stream or hardware benchmark ran locally.
- Weekly summary (Nov 30–Dec 5): added checkpoint purge checks, integrated rollout/publication events, metric-window guidance, resource overlap audits, exclusive-resource rescheduling and staging lifetime analysis. The work now separates control dependencies, resource feasibility, and buffer reuse. All published changes use their real commit dates, including the delayed Dec 2 run completed Dec 3.
- Next week: introduce a small shared-rate model with conserved work and buffer lifetime checks; keep hardware calibration and real GPU measurements explicitly pending.

### 2026-12-07

- Added an independent exact-arithmetic processor-sharing model: active jobs split a fixed capacity, and arrival/completion events change their rates. It records per-segment allocations and separates busy service time from elapsed time.
- Published [nine release/capacity scenarios](docs/shared-rate.md). A six-unit compute released at zero and a two-unit push released at two finish at eight and six respectively under capacity one; service sums to eight exactly. A delayed push also demonstrates idle time versus conserved service.
- Verified four tests, including 54 work-conservation cases, simultaneous events, zero work, idle periods and rejected inputs. Reproduced the CSV, article table and internal links. This is a standalone CPU model; rollout slots, buffer lifetimes and hardware calibration are not yet integrated.
- No new release (v0.4.0). Reviewed merged [DistMuon local CUDA Triton kernels #6029](https://github.com/pytorch/torchtitan/pull/6029), which changes local update kernels rather than the modeled resource policy. Keep implementation-specific service demand separate from assumed sharing capacity.
- Next: feed shared-resource completion events into dependency scheduling and verify slot/version lifetimes; no paid compute or GPU runs started.

### 2026-12-08

- No new release (v0.4.0). Reviewed merged [batched generator weight reads #6393](https://github.com/pytorch/torchtitan/pull/6393) at `f02b24fc`. Published a [call-boundary guide](docs/batched-weight-read.md) distinguishing API calls, byte ranges, backend grouping and the existing per-rank deadline.
- Added a five-case isolated execution of the public `read()` method with a fake async transport: unconnected, empty, singleton, multi-range and propagated failure. Confirmed that every nonempty plan uses one batch call, preserves the plan object and forwards the configured timeout. No older-API fallback is present in this final revision.
- Verified the 260-second byte-derived deadline and an independent 16 MB submission-overhead example with exact arithmetic. Checked documented commands and local links. No real tensor transfer, RDMA, backend grouping, or GPU throughput was tested.
- Next: keep fixed submission overhead separate from shared-resource service when integrating completion events with rollout dependencies; hardware calibration remains pending.

### 2026-12-09

- Extended the exact sharing engine with predecessor dependencies and recorded starts. Completion events now unlock ready successors, including zero-work chains; unknown nodes and cycles are rejected before execution.
- Added a [fixed-slot dependency example](docs/shared-dependencies.md) and six settings with 16 per-group CSV rows. Three six-unit compute/two-unit copy groups finish in 24 virtual seconds with either one or two slots; equal sharing doubles first-group completion latency from 8 to 16 seconds with two slots. This is a two-stage abstraction, not yet the full rollout/controller integration.
- Verified three new tests with 243 work/lifetime configurations and the four prior sharing tests; checked exact service conservation, predecessor ordering, slot reuse, the prior CSV, the new table and local links. No hardware or upstream training was run.
- No new release (v0.4.0). Reviewed merged [block-wise FP8 activation retention #6449](https://github.com/pytorch/torchtitan/pull/6449). Quantization can change storage demand and transfer work, but quantization format and numerical effects are outside today's normalized-capacity experiment.
- Next: select the shared-resource stages explicitly before adding trainer serialization, publication and policy versions; keep hardware calibration pending.

### 2026-12-10

- No new release (v0.4.0). Reviewed merged [Verifiers session drain #6601](https://github.com/pytorch/torchtitan/pull/6601) at `6c3fecae`. Published a [session-lifetime guide](docs/session-drain.md) distinguishing agent deadline, in-flight generation completion and routing release.
- Executed the pinned public `end_session` method with controlled in-memory asyncio tasks: checked idle/missing sessions, immediate state removal, partial drain and full drain. Verified original metadata identity and cleaned up all tasks. HTTP disconnection, real routing release, remote abort and GPU generation were not exercised.
- Ran the check with asyncio debug and warnings treated as errors; checked the illustrative max-versus-sum drain calculation and local links.
- Next: use actual task-completion dependencies for resource release when specifying the full shared-resource rollout model; hardware calibration remains pending.

### 2026-12-11

- No new release (v0.4.0). Reviewed merged [native generator cap #6332](https://github.com/pytorch/torchtitan/pull/6332) at `21cc274d`, directly addressing the sequence-cap confound in this project's first experiment.
- Published a [versioned migration guide](docs/native-generator-cap.md). New code uses `generator.max_num_seqs`, whereas our v0.4.0 patch uses Controller's `generator_max_num_seqs`; retained the pinned recipes/patch rather than implying that the whole recipe already works on main.
- Executed the exact public cap resolver with minimal objects: 11 accepted cases and two range rejections, including fixed 128 across differing rollout averages and a valid non-power-of-two override. Rechecked the 72/9 GiB illustrative KV budgets and internal links. No generator, graph capture or GPU training ran.
- Next: validate the native field in a separately versioned recipe and compare resolved configs before any new performance run; continue sharing/control dependencies independently.

### 2026-12-12

- No new release (v0.4.0). Reviewed merged [shared KV page rule #6693](https://github.com/pytorch/torchtitan/pull/6693) at `cdc707a8`. Added a [page-size comparison guide](docs/kv-page-rule.md), separating the shared selector's None from each engine's fallback and explaining why a fixed sequence cap alone is insufficient for a controlled comparison.
- Executed the public selector with injected capabilities across 14 cases, using a Git-blob-verified source from the pinned Contents API. Checked page-allocation and snapshot-tail arithmetic and local links. No real device capability, backend compatibility, allocation, kernel numerics or GPU performance was tested.
- Weekly summary (Dec 7–12): published exact sharing rates, batched-read boundaries, dependency-driven slot reuse, session drain checks, native-cap migration and KV-page rules. The week's reusable checks separate resource service, lifetime completion and engine configuration from real GPU evidence.
- Next week: produce a bounded, separately versioned experiment manifest comparing native-cap and page settings, while continuing shared/control dependency integration. Hardware calibration and GPU measurements remain pending.

### 2026-12-14

- Added a [versioned native-cap/page experiment plan](docs/native-cap-plan.md) and a standard-library consistency checker. Confirmed via the upstream compare API that `cdc707a8` contains both the native-cap interface and shared page selector; kept the existing v0.4.0 recipes unchanged.
- The proposed pair changes rollout target 0 versus 1 while sharing cap 128, token budget 2048, engine and page-rule assumptions. Seven evidence fields remain explicitly unresolved. This is a design-only manifest, not an executable migration, hardware compatibility claim or GPU result.
- Verified four tests covering arm-specific confounds, cap boundaries, page assumptions, version mismatches and unsupported readiness claims. Re-ran 13 cap and 14 page-selector isolated cases on Git-blob-verified public source at the common manifest revision; checked the documented commands and local links. No engine or GPU initialized.
- No new release (v0.4.0). Reviewed merged [GraphTrainer optimizer-step tracing #5626](https://github.com/pytorch/torchtitan/pull/5626): joint tracing, capturable optimizer state and checkpoint-staging ordering are separate variables from this RL scheduling design. No automatic recipe switch or reproduction of upstream performance is claimed.
- Next: resolve model/tokenizer/data revisions and compatible batch/environment settings in a separate new-version recipe before checking actual generator startup and running a controlled GPU comparison. Continue shared-resource/control integration independently.

### 2026-12-15

- Upstream remains at v0.4.0. Reviewed newly merged delta transport/actor wiring [#6624](https://github.com/pytorch/torchtitan/pull/6624) and [#6309](https://github.com/pytorch/torchtitan/pull/6309), pinned the walkthrough to `dc6e0d78`, and kept delta separate from the existing full-sync and native-cap baselines. The later documentation PR #6625 remains open at this check.
- Published a [delta-read planning guide](docs/delta-pull-plan.md) distinguishing full-read fallback, empty change directories, mismatched-push errors, receive budgets and adjacent-record coalescing.
- Executed the exact public `_GeneratorDelta.plan_pull` method from a Git-blob-verified file using only in-memory fixtures. Eleven scenarios passed, including missed baselines, exact/insufficient capacity, rank-wide fallback, multiple ranks and record-slice contents. Checked the 51-byte payload / 88-byte illustrative header arithmetic and local links.
- The public method requires Python >=3.10 for strict zip; used an already installed Python 3.11 and added an explicit version diagnostic. No TorchTitan import, codec, real transport, actor, GPU or hardware performance test ran.
- Next: isolate read/load/write-back ordering and failure propagation before representing delta work in a CPU timeline. New-version recipe/environment evidence and real GPU measurements remain pending.

### 2026-12-16

- Upstream remains at v0.4.0. Reviewed newly merged [GPU direct sync #6237](https://github.com/pytorch/torchtitan/pull/6237) and [bounded reader #6656](https://github.com/pytorch/torchtitan/pull/6656). Pinned today's guide to `d51aa52c`; the actual field is configurable `gpu_staging_nbytes` (default 1 GiB), rather than the constant named in the PR description.
- Added a [gpu_fetch chunk-planning guide](docs/gpu-fetch-chunks.md) and a standard-library check that loads only the public constructor, two record types and alignment constant from a Git-blob-verified file. Eight named scenarios and 600 coverage/bounds/alignment combinations passed.
- Verified the cross-group 32/144/16-byte example with 64-byte buffers, whole-row splits and the 22-byte extent of an alignment example. Distinguish record payload, buffer extent, staging memory and total GPU use; no throughput or allocator peak is inferred from these calculations.
- This is CPU execution of planning logic plus source review. No Torch, tensor copy, transport, CUDA event, actor or GPU benchmark ran; existing baseline recipes were not migrated.
- Next: check buffer reuse and failed-load lifetimes before linking the direct-read and delta read/load/write-back paths. Hardware calibration and real GPU measurements remain pending.

### 2026-12-18 (delayed December 17 run, Beijing time)

- Reviewed TorchTitan [shared generator prefetch storage #6535](https://github.com/pytorch/torchtitan/pull/6535) and the separate [weight-load GC change #6588](https://github.com/pytorch/torchtitan/pull/6588). The [CPU prefetch walkthrough](docs/cpu-prefetch-storage.md) pins the first merge at `65e6abf2`. The v0.4.0 baseline recipes remain unchanged.
- Ran [check_cpu_prefetch.py](check_cpu_prefetch.py) with PyTorch 2.8.0 CPU tensors and a local transport double. For each layout, one 64-byte registration served two 43-byte batches. Row and column shards both reconstructed byte-exact weights. Only the column case required unpacking. All 21 padding bytes stayed intact.
- Verified storage survived the owning tensor until the last view was dropped in an isolated lifetime test. Checked empty reads, separate-storage rejection and source blob mismatch. No real pinning, network, DTensor, GPU or speed measurement.
- Next, hold a read open during shutdown and check when registered memory can be released after failure. Keep delta write-back ordering and real hardware calibration separate.

### 2026-12-18 (evening)

- Reviewed [TorchTitan #6873](https://github.com/pytorch/torchtitan/pull/6873). The RL install script now selects vLLM 0.35.0. The prefetch source blob at `9865c30b4c` still matches `65e6abf2`. Kept the v0.4.0 study recipes unchanged.
- Added a [late-write walkthrough](docs/prefetch-drain.md) and [CPU reproduction](check_prefetch_drain.py). Executed isolated TorchTitan read/close methods and [PyTorch wait_all](https://github.com/pytorch/pytorch/blob/ad511670b9051df70b7dd189d289aecb834ac669/torch/distributed/_transport/_work.py#L233-L273) using real CPU tensors and futures with a simulated backend. Both timeout and cancellation left the old writer pending. It overwrote four bytes of value 9 with 7 before simulated close returned.
- Verified a separate two-work failure case, the 60.04-second input budget and source blob rejection. All three scenarios passed 50 iterations under asyncio debug mode with no leftover tasks. The previous shared-storage checks still pass. No hardware transfer, GPU measurement or full-stack compatibility test ran.
- Next, test close timeout and retry while retaining registration, and check that a failed weight load cannot advance the published version.

### 2026-12-20 (delayed Saturday run, Beijing time)

- Reviewed the [Muse Glimmer 1.5 RL defaults fix](https://github.com/pytorch/torchtitan/pull/6906) for BF16 head expectations and the optional Terminal Bench dependency. At `429b33b9` the model-state transport blob still matches `65e6abf2`. The v0.4.0 scheduling recipes remain unchanged.
- Added a [shutdown troubleshooting guide](docs/close-retry.md) and [CPU check](check_close_retry.py) using isolated TorchTitan and PyTorch methods with simulated driver calls. With work pending, timeout and cancellation retained registrations and blocked bind. Retrying after interruption deregistered once when work completed. A terminal error could surface after cleanup. The injected Mooncake pinned branch retained one registration without deregistering it.
- Ran the documented command, repeated seven scenarios 20 times under asyncio debug mode, rejected two mismatched backend blobs and reran the three read-interruption cases. No native transport, remote access, GPU execution or performance measurement.
- Weekly summary. The study now covers native-cap controls, delta read planning, GPU chunk bounds and CPU prefetch through shutdown. Next week, trace when a generator reports a new policy version and inject a failed load before comparing policy lag across schedules.

### 2026-12-21

- Reviewed the [supported model documentation update #6907](https://github.com/pytorch/torchtitan/pull/6907). The latest release remains v0.4.0. Pinned today's isolated load and router methods to `78e711b4` without changing the baseline recipes.
- Added a [policy-version failure guide](docs/policy-version-load.md) and a [two-process CPU/Gloo check](check_policy_version.py). With one successful generator and a second generator spanning two ranks, all four local failure combinations passed. A failure on either rank kept both versions in the second group at 7. The successful generator reached 8 even when the router reported failure.
- Reproduced the same results with downloaded and local sources. Rejected mismatched source blobs. Gloo collectives and CPU tensors were real. Actor calls, the engine and partial writes were simulated. An unchanged version did not imply rollback in this fixture. No GPU, RDMA, full engine loop or throughput measurement ran.
- Next, test how a successful load affects minimum policy versions for requests admitted across the same rollout group, with and without KV reset.

### 2026-12-22

- Reviewed [TorchStore path removal #6887](https://github.com/pytorch/torchtitan/pull/6887) and [SGLang prefill graphs #6200](https://github.com/pytorch/torchtitan/pull/6200). Updated the [transport guide](docs/weight-transport.md) with the migration boundary. The v0.4.0 baseline recipes remain unchanged.
- Added a [group-version and policy-age walkthrough](docs/group-versions.md) and [CPU reproduction](check_group_versions.py) at `d517bb37`. In this fixture, resetting KV raised the second request's minimum version from 7 to 8. With continuous history the mean age stayed at 1.5 steps. With edited history it changed from 5/3 to 4/3 across three samples.
- Ran isolated admission, dispatcher, sample-building and metric methods with synthetic requests and simulated successful loading. Verified release, age limits 1 and 2, both download and offline modes, four blob mismatch cases and 20 paired asyncio debug iterations. No model, actual KV cache, GPU or throughput test ran.
- Next, compare draining and hot swapping when a request spans a load. Track its admission and completion versions separately from the next group's first admission.

### 2026-12-23

- Reviewed [TorchTitan v0.5.0](https://github.com/pytorch/torchtitan/releases/tag/v0.5.0) and the [SGLang prompt cap change #6952](https://github.com/pytorch/torchtitan/pull/6952). Documented the release's default transport and remaining TorchStore fallback in the [transport guide](docs/weight-transport.md). Kept the v0.4.0 study recipes unchanged.
- Added a [drain versus hot-swap walkthrough](docs/hot-swap.md) and a [CPU replay](check_hot_swap.py). Compared 12 paired cases at release `cfd0d6e1` and main `fc475e1f`. With one active request, hot swapping changed its version range from (7, 7) to (7, 8). The two-sample mean age remained 1.5 steps and the batch version bounds stayed (7, 8).
- Verified online and local execution, rejected ten source mismatches, matched both snapshots under asyncio debug mode and reran the prior group-version checks. Load completion, actor calls and generation were simulated. No GPU, live KV, engine or transport timing was measured.
- Next, use a controlled timeline to separate time spent waiting for admitted work from transfer time and new-request delay. Retain per-sample version ranges alongside policy age.

### 2026-12-24

- Reviewed the merged [Muse Glimmer renderer parity test #6908](https://github.com/pytorch/torchtitan/pull/6908) and the open [Inkling 2 decode proposal #6969](https://github.com/pytorch/torchtitan/pull/6969). At `716a70c5` the router, engine loop, dispatcher and age metric blobs still match yesterday's main snapshot. The latest release remains v0.5.0.
- Added an [interactive CPU prefetch timeline](docs/swap-timeline.md) comparing drain and hot swap on one generator. In the default example B waits 8 fewer ticks while A finishes 3 ticks later. When B arrives after both loads, the waiting benefit disappears while A still finishes later.
- Verified the browser calculation against an [independent discrete clock](test_swap_timeline.cjs) for all 132,600 slider settings and both schedules. This is virtual time with synthetic work, ideal overlap and immediate decisions. No model, transport, GPU or throughput measurement ran.
- Next, account for engine decision intervals and check how a load arriving just after a decision affects admission and version ranges.

### 2026-12-25

- Reviewed the open [router failure tracking proposal #6522](https://github.com/pytorch/torchtitan/pull/6522) and [Monarch CPU thread defaults #6911](https://github.com/pytorch/torchtitan/pull/6911). Neither is merged. Main remains at `716a70c5`, and the latest release is v0.5.0.
- Added a [decision interval guide](docs/decision-burst.md) and [CPU replay](check_decision_burst.py). With seven old-request steps and a four-step burst limit, moving both incoming messages from step four to five erased the three-tick waiting advantage of hot swap. A finished on version 7 before the next load.
- Checked 7,560 replays against a closed form, including both message orders. Online and offline results matched, and the loader rejected both modified source files separately. The pinned loop and dispatcher ran with simulated generation, broadcast, loading and time. No GPU or throughput measurement ran.
- Next, enqueue B ahead of the load and test which decision boundaries allow admission under the old policy.

### 2026-12-26

- Reviewed the open [SGLang public API migration #6989](https://github.com/pytorch/torchtitan/pull/6989) and [kept-set replay gradient fix #6929](https://github.com/pytorch/torchtitan/pull/6929). Neither patch changes the loop or dispatcher used here. Main remains at `716a70c5` and the latest release is v0.5.0.
- Added an [early arrival walkthrough](docs/early-admission.md) and extended the [CPU replay](check_decision_burst.py) with `--early`. With a load queued at step 6, hot swap delayed B's finish by three ticks versus drain when B arrived at step 4, but advanced it by four ticks when B arrived at step 5.
- All 13,728 replays matched the timing and version predictions. Across 6,864 paired inputs B finished earlier in 1,072, later in 2,080 and at the same time in 3,712. Downloaded and local runs matched. All 7,560 simultaneous-arrival results were preserved. These are virtual ticks with simulated engine work, broadcast and installation. No GPU throughput was measured.
- Weekly summary. We traced failed loads, group history and version spans, then tested when engine decisions change admission and completion. Next week, extend the RL simulator with a controlled KV recomputation cost to locate when earlier admission stops improving completion time.

### 2026-12-28

- Reviewed the open [TorchTitan PR #6998](https://github.com/pytorch/torchtitan/pull/6998) and the CPU offload release path at main `e57a7673`. The latest release remains v0.5.0.
- Added a [KV cleanup guide](docs/kv-load-recheck.md) and [CPU replay](check_kv_load_recheck.py). At the first empty queue read, the PR base and main each retained work in 48 of 48 cases where release and load shared a decision and release required further steps. The proposed loop drained all 48 before waiting. All 48 controls passed on each snapshot.
- Verified 288 cases online and offline and rejected a modified source for each pin. The pinned decision and loop methods ran with simulated cleanup, dispatcher, broadcast and installation. The probe observes a wait boundary. It measures neither elapsed time nor GPU performance.
- Next, model KV recomputation separately from cleanup and test when it offsets the four-tick completion advantage in the early-admission example.

### 2026-12-29

- Reviewed the merged [SGLang API update #6989](https://github.com/pytorch/torchtitan/pull/6989) and [TokenEnv context limit #6700](https://github.com/pytorch/torchtitan/pull/6700). The vLLM engine blob at main `55ef5a1a` matches the `716a70c5` replay pin. The latest release is v0.5.0.
- Replayed both revisions of the open [KV cleanup proposal #6998](https://github.com/pytorch/torchtitan/pull/6998). Both drained all 48 positive cases. In six load-only controls the [revised loop](docs/kv-load-recheck.md) checked for work six times, up from zero. The cost of any collective remains unmeasured.
- Added a [KV recomputation walkthrough](docs/kv-recompute.md) and [CPU replay](check_decision_burst.py) with `--recompute`. Across 8,910 hot swaps and 135 drain baselines, B finished earlier in 4,680 comparisons, but waiting for both results finished later in 2,256 of those. These counts describe the input grid.
- Online and offline checks agreed. The pinned loop and dispatcher ran with simulated generation, broadcast, installation and KV work. No GPU or vLLM timing was measured. Next, vary the number of results required to form a batch and test when a slow request delays training.

### 2026-12-30

- Reviewed the merged [KV recheck #6998](https://github.com/pytorch/torchtitan/pull/6998) and [terminal message fix #7019](https://github.com/pytorch/torchtitan/pull/7019). Added main `c440e982` to the [cleanup replay](docs/kv-load-recheck.md). It drained all 48 positive cases and polled once in each load-only control. The queue stayed open during the probe, so it did not exercise shutdown races. Latest release remains v0.5.0.
- Added a [first-batch walkthrough](docs/batch-window.md) and [work buffer replay](check_batch_window.py). With two trainable groups required, widening the window from two to four IDs advanced readiness from tick 21 to 14 in the example. Filtering group 2 moved readiness to 18.
- The formula matched group IDs, order and virtual times in 45,927 grid replays and 10 examples. Online and offline runs agreed, and an altered source failed verification. The pinned buffer methods ran locally with synthetic arrivals, filtering and batch counting. No packing, GPU training or throughput measurement ran.
- Next, refill freed slots after filtering and check which replacement groups can enter the first batch before a straggler finishes.

### 2026-12-31

- Reviewed the open [on-policy distillation proposal #6807](https://github.com/pytorch/torchtitan/pull/6807) and [Inkling 2 generation proposal #6944](https://github.com/pytorch/torchtitan/pull/6944). At main `64072d24`, the controller and work buffer blobs match `c440e982`. The batch builder moved a docstring without changing the trainable group threshold. Latest release remains v0.5.0.
- Added a [slot refill walkthrough](docs/batch-refill.md) and [CPU replay](check_batch_window.py) with `--refill`. With six slots, two trainable groups per batch and one empty group, a four-ID window excluded every replacement from the first batch. With a six-ID window, 63 replacements joined and 60 advanced readiness in the grid.
- Checked 43,740 comparisons against 21,870 no-refill baselines and 12 examples. Online and offline runs agreed. The original 45,927 cases passed. The pinned work buffer ran with virtual arrivals and synthetic filtering. No GPU, packing or training throughput was measured.
- Next, introduce a second empty group and test how repeated releases change which replacement can enter the first batch.

### 2027-01-01

- Reviewed [issue #7046](https://github.com/pytorch/torchtitan/issues/7046) and open [PR #7047](https://github.com/pytorch/torchtitan/pull/7047). The latest release remains v0.5.0. Prioritized the new filtering issue before modeling a second slot refill.
- Added a [zero-advantage metric guide](docs/zero-advantage.md) and [CPU replay](check_zero_advantage.py). In 8,000 paired inputs, the numerator or denominator changed in 2,168 between main `ace930cc` and proposal `2079130a`. In 3,904 inputs the proposal's counts differed from an independent recount after the later length filter. The proposal measures survival at the sample builder.
- Online and offline runs agreed. A modified source was rejected. The replay used synthetic rollouts and pinned filtering and metric methods, stopping before tensor packing. No GPU or training performance was measured.
- Next, drive two consecutive slot refills with groups emptied at different filters and compare readiness with the metric records carried forward.

### 2027-01-02

- Reviewed the open [finished-group restart proposal #6609](https://github.com/pytorch/torchtitan/pull/6609) and [DPPO score-centering proposal #7054](https://github.com/pytorch/torchtitan/pull/7054). [PR #7047](https://github.com/pytorch/torchtitan/pull/7047) remains open. Main `eb8fe12d` matches all four replay files at `ace930cc`. The latest release is v0.5.0.
- Connected the sample builder, work buffer and batch selection in a [two-refill replay](check_double_refill.py) and [walkthrough](docs/double-refill.md). With six slots and two empty groups, a four-ID window admitted the first replacement into the first batch in 12 of 3,840 cases. The second replacement needed a wider window. In the worked example, records from the two empty groups accompanied the batch and the proposed zero-advantage count was 1/7 despite a post-length recount of 0/4.
- Per snapshot, checked 15,360 refill scenarios, 3,840 baselines and six examples. Downloaded and local runs agreed. The earlier window, single-refill and metric checks passed. Arrivals and control flow between components were simulated. Execution stopped before tensor packing or GPU training.
- Weekly summary. We traced KV cleanup and recomputation, then linked first-batch eligibility to filtering and metric scope. Next week, test restart consistency at the first slot release by comparing pending group IDs, retained metrics and the first batch against uninterrupted execution.
