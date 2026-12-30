---
title: KV 重算多久会抵消热切换的收益？
---

# KV 重算多久会抵消热切换的收益？

[手册目录](index.md) · [提前接纳](early-admission.md) · [决策间隔](decision-burst.md) · [KV 清理](kv-load-recheck.md)

**新请求 B 早了 2 个刻度，等两条请求都结束却晚了 1 个刻度。** 如果下一阶段必须等 A、B 全部返回，只看 B 的延迟就会选错策略。

这里复用[提前接纳实验](early-admission.md)中 B 在第 5 步入队的例子。改变一个假设，热切换时旧请求 A 需要在新权重下重算 KV。我们分别控制重算持续多久、其中多少时间会阻塞 B。所有时间都是单 rank CPU 模拟的虚拟刻度。

## 先算出这 1 个刻度

A 在时刻 0 启动，共需 12 步。新组的 B 需要 5 步。加载消息在第 6 步入队，安装耗时 3 个刻度。引擎每轮最多走 4 步，所以第 8 步结束时才一起看到 B 和加载消息。此时 A 还剩 4 步。

- **排空**。A 在 12 完成，加载到 15，B 在 15 接纳，20 完成。加载时没有运行中的请求需要重算。
- **热切换**。从 8 加载到 11，B 在 11 接纳。假设 A 重算 6 步，其中前 2 步独占引擎，后 4 步可与 B 同时进行。B 从 13 开始生成，18 完成。A 到 17 才恢复生成，再走 4 步，21 完成。

| 策略 | A 重算 | 阻塞 B | B 接纳 | A 完成 | B 完成 | 两条都完成 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 排空 | 0 | 0 | 15 | 12 | 20 | 20 |
| 热切换 | 0 | 0 | 11 | 15 | 16 | 16 |
| 热切换 | 4 | 4 | 11 | 19 | 20 | 20 |
| 热切换 | 5 | 5 | 11 | 20 | 21 | 21 |
| 热切换 | 6 | 2 | 11 | 21 | 18 | 21 |
| 热切换 | 6 | 0 | 11 | 21 | 16 | 21 |

最后两行中，改善重算与解码的重叠可以让 B 再早 2 步结束。此时 A 最晚返回，整组等待时间保持不变。这里的「两条都完成」仅描述一个等齐两条结果的假设，实际训练是否等待这两条取决于组装 batch 的方式。

## 两个分界点

以热切换开始加载为时间零点，设 A 尚需 H 步，B 共需 W 步，安装耗时 L。A 的重算耗时 C，其中 X 步会阻塞 B，满足 `0 ≤ X ≤ C`。假设 H 大于零，B 在加载后获准进入引擎，重算从接纳后开始。正常解码时每个活跃请求每步推进一次。

| 比较对象 | 排空完成时间 | 热切换完成时间 | 提前量，正值表示热切换更快 |
| --- | --- | --- | --- |
| B | H + L + W | L + X + W | H − X |
| 两条都完成 | H + L + W | L + max(H + C, X + W) | min(H − X, W − C) |

因此 B 更早完成只需 **X < H**。要让等齐两条结果的时刻也提前，还需 **C < W**。本例 H = 4、W = 5，完全串行时 X = C，重算 4 步就会打平。若 C = 6，即使 X 降到 0，A 仍会让整体晚 1 步。若 H = 0，A 已结束，两种策略都不触发重算，提前量为零。

## 源码边界

固定 TorchTitan `716a70c5`，沿用原回放的[加载决策](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/rl/generator/engine_loop.py#L490-L541)和[步进循环](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/rl/generator/engine_loop.py#L349-L398)。[生成器配置](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/rl/generator/generator.py#L173-L184)默认保留 KV。实验为两种调度都启用 `reset_kv_cache_on_model_state_dict_load=True`。在该版本的 [vLLM 加载路径](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/rl/generator/vllm/engine.py#L724-L738)，重置会覆盖运行中的请求。

[参数检查](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/rl/generator/vllm/engine.py#L267-L280)禁止在这一路径同时启用 KV offload 或 session KV holder。[上一节的缓存清理](kv-load-recheck.md)发生在另一种配置下，两次实验的成本不能相加。核对至主线 [55ef5a1a](https://github.com/pytorch/torchtitan/blob/55ef5a1ab578fbb33f9283ca95bdc0d12b2022a3/torchtitan/rl/generator/vllm/engine.py#L724-L738)，此适配器文件的 Git blob 保持一致。

## 运行和复算

在仓库根目录执行[回放脚本](https://github.com/shooterli/torchtitan-rl-lab/blob/main/check_decision_burst.py)。在线模式校验两份公开源码的 Git blob。离线时可追加 `--rl-dir /path/to/torchtitan/rl`，使用上述固定提交。

```sh
uv run --no-project --python 3.11 --with numpy==2.2.6 python check_decision_burst.py --recompute
```

步进上限取 2、4、8，B 与加载消息都在同一次决策被读到。H 从 0 到 8，W 取 1、4、5、8、10，共 3 × 9 × 5 = 135 个排空基准。每个基准枚举 C 从 0 到 10、X 从 0 到 C，共 66 种组合。排空时没有重算，故同一基准可以复用。

8,910 次热切换回放均与公式一致。B 提前完成的 4,680 组中，两条都完成的时刻有 1,974 组提前、450 组持平、2,256 组推迟。脚本还检查了加载、接纳、完成时刻和两条请求的版本范围。次数取决于枚举范围，不能当作线上概率。

实际执行的是抽取的引擎循环和调度方法。权重安装、广播、生成和重算均由脚本模拟。C 和 X 是实验输入，未运行 vLLM 或 GPU，也没有测量真实吞吐。[首批就绪实验](batch-window.md)继续检查需要收齐不同数量的可训练组时，慢组何时会挡住下一批训练。
