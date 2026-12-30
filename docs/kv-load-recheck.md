---
title: 权重加载已回复，为什么 KV 清理还在等？
---

# 权重加载已回复，为什么 KV 清理还在等？

[手册目录](index.md) · [决策间隔](decision-burst.md) · [提前接纳](early-admission.md)

如果最后一组 rollout 刚结束，训练端已收到新权重的加载回复，生成端却还有 CPU 缓存要释放，谁来驱动下一步？

**观察 rank 0 第一次准备等新消息的时刻，检查引擎还剩几步清理。** 只检查加载回复会漏掉这个问题。即使没有新 token 要生成，清理也可能依赖后续的 `engine.step()`。

## 用两条消息复现

假设 rank 0 上一次检查时引擎空闲，没有在途生成。队列中已有「释放组 7」和「加载版本 8」。此后没有新流量。假设释放产生 5 步待处理工作，加载完整保留这些工作，每轮最多走 2 步。

| 观察点 | 合并前主线 | PR 两版与合并后主线 |
| --- | --- | --- |
| 合并决策 | LOAD 携带组 7 | 相同 |
| 释放组，加载并回复 | 剩 5 步 | 剩 5 步 |
| 下一次决策依据 | 沿用上轮的空闲标记 | 重新检查，发现仍有工作 |
| 首次等待新消息前执行的步数 | 0 | 2 + 2 + 1 |
| 等待时剩余工作 | 5 步 | 0 步 |

PR 仍然先回复加载，再检查引擎。因而即使采用该修改，收到加载回复也无法证明清理已完成。若线上恰好有新消息，循环还可能被唤醒。排查时应保留一段没有新流量的窗口，分别记录加载回复、清理步数和进入等待时的剩余工作。

## 对照公开源码

以下行号对应 2026-12-28 核对的 TorchTitan 主线快照 `e57a7673`。项目原有 v0.4.0 训练配置不参与本实验。

1. [决策函数](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/rl/generator/engine_loop.py#L443-L542) 收齐队列消息，把释放 ID 附在决策上。没有在途生成时，两种 `drain` 设置都允许立即加载。
2. [引擎循环](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/rl/generator/engine_loop.py#L349-L404) 先释放，再执行加载、回复和清空待加载列表。随后直接进入下一轮，跳过步进分支的状态检查。若旧标记仍为假且没有其他工作，rank 0 会调用 [队列的 get](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/rl/generator/engine_loop.py#L690-L699)。
3. [会话 KV 管理器](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/rl/generator/vllm/session_kv_holder.py#L188-L251) 可能要等一批保存操作完成才能发送驱逐提示。启用 KV offload 时，[vLLM 适配器](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/rl/generator/vllm/engine.py#L643-L711) 将这类待处理工作纳入检查，在步进后调用管理器的 `after_step()`。是否留下工作取决于缓存状态。
4. [PR #6998](https://github.com/pytorch/torchtitan/pull/6998) 已于 2026-12-30 合并。[首版加载分支](https://github.com/pytorch/torchtitan/blob/447ef8661ff76c269627cb4738781a9d635102c4/torchtitan/rl/generator/engine_loop.py#L349-L364) 仅在决策带有会话或组 ID 时补查一次。[修订版](https://github.com/pytorch/torchtitan/blob/cc36af4a56879516d9a3e1a3b1c4c9d0625b58b1/torchtitan/rl/generator/engine_loop.py#L349-L362)改成每次成功加载后都检查一次。开启跨 rank 协调时，检查可能包含一次 CPU 集合通信。本实验未测其开销。

## 运行和复算

在仓库根目录运行 [回放脚本](https://github.com/shooterli/torchtitan-rl-lab/blob/main/check_kv_load_recheck.py)。默认下载五个固定版本的 `torchtitan/rl/generator/engine_loop.py`，逐一校验 Git blob，抽取并运行 `_run` 和 `_decide_next_action`。

```bash
uv run --no-project --python 3.11 --with numpy==2.2.6 python check_kv_load_recheck.py
```

离线时追加 `--root DIR`，把五份对应源码分别放在 `DIR/base/generator/engine_loop.py`、`DIR/main/generator/engine_loop.py`、`DIR/pr/generator/engine_loop.py`、`DIR/pr2/generator/engine_loop.py` 和 `DIR/current/generator/engine_loop.py`。

| 固定快照 | 等待时仍有清理工作的用例 | 对照通过 |
| --- | ---: | ---: |
| [base · 716a70c5](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/rl/generator/engine_loop.py#L349-L359) | 48 / 48 | 48 / 48 |
| main · e57a7673 | 48 / 48 | 48 / 48 |
| pr · 447ef866 | 0 / 48 | 48 / 48 |
| pr2 · cc36af4a | 0 / 48 | 48 / 48 |
| [current · c440e982](https://github.com/pytorch/torchtitan/blob/c440e982a41d28f1fd1b5410715a17730180766d/torchtitan/rl/generator/engine_loop.py#L353-L364) | 0 / 48 | 48 / 48 |

每份快照有 48 个清理成本为正的合并用例，来自 2 种释放对象（会话或组）× 2 种消息顺序 × 2 种 drain 设置 × 3 种步进上限（1、2、4）× 2 种清理步数（1、5）。另有 24 个零成本合并用例、18 个仅释放用例和 6 个仅加载用例。仅释放会进入步进分支。仅加载的 6 个用例最能区分两版提案，首版共检查 0 次，修订版和合并后的主线各检查 6 次。

五份快照共 480 次 CPU 回放。脚本在空队列首次调用 `get()` 时记录剩余工作，随后返回关闭消息，因此结果不依赖超时长短。分发器、广播、加载和清理均由脚本模拟。表中比例只描述构造的场景，无法推断生产环境的发生率、停顿时长或 GPU 吞吐。

这里的清理负责释放旧缓存。[下一节](kv-recompute.md)单独模拟新权重下的 KV 重算，检查它占用多少解码时间才会抵消[提前接纳实验](early-admission.md)中的 4 个刻度优势。
