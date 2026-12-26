---
title: 为什么开了热切换，新请求还是要等？
---

# 为什么开了热切换，新请求还是要等？

[手册目录](index.md) · [交互时间轴](swap-timeline.md) · [版本范围与策略滞后](hot-swap.md)

把[时间轴](swap-timeline.md)的四个滑块调到 **7、5、3、0**。按立即响应的模型，新请求 B 可以少等 2 个刻度。现在让引擎最多连续执行 4 步才重新决策。即使加载消息在旧请求 A 结束之前就已入队，**B 在两种策略下都要等 5 个刻度**。差别出在消息入队和引擎读取消息之间。

## 看第 4 步和第 5 步

从 t = 0 开始，A 在版本 7 上需要 7 步。每步耗时 1 个虚拟刻度，加载版本 8 会暂停生成 3 个刻度。B 和加载消息在第 P 步执行期间一起入队，下一次决策才能看见它们。两条请求属于不同组。

| 消息入队 P | 策略 | 加载区间 | B 接纳时刻 | B 等待 | A 完成时刻 | A 版本范围 |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 4 | 排空 | 7 到 10 | 10 | 6 | 7 | (7, 7) |
| 4 | 热切换 | 4 到 7 | 7 | 3 | 10 | (7, 8) |
| 5 | 排空 | 7 到 10 | 10 | 5 | 7 | (7, 7) |
| 5 | 热切换 | 7 到 10 | 10 | 5 | 7 | (7, 7) |

- **第 4 步入队**。引擎在 t = 4 读到消息。热切换立即加载，B 少等 3 个刻度，A 晚完成 3 个刻度。
- **第 5 步入队**。引擎已经开始下一轮生成。A 在 t = 7 完成，此时引擎没有剩余工作，提前退出循环，直接加载。无需等到 t = 8。B 等了 2 个刻度才开始加载，又等了 3 个刻度才获准进入。

这四次运行里，B 的版本范围都是 (8, 8)。只看 B 的版本，无法判断它在队列中等了多久。排查时应分别记录消息入队、加载开始、加载结束和 B 接纳这四个时刻。

## 怎么算出下次决策

用 R 表示 A 的总步数，K 表示每轮最多连续执行的步数。这里只考虑整数 1 ≤ P ≤ R，固定 A 在首轮开始时被接纳，且完成后没有额外 KV 传输。预取已经折算进入队时刻 P。

1. 若一直有活干，第一轮能读到消息的决策时刻为 `C = K × ceil(P / K)`。消息恰好赶上边界时，本轮结束就可见。
2. 热切换在 `S = min(R, C)` 开始加载，排空在 R 开始。B 分别等待 `S + 3 − P` 和 `R + 3 − P`。热切换省下 `R − S` 个刻度。
3. 只有 S 小于 R 时，A 才跨过加载，完成时间变成 R + 3。S 等于 R 时，A 的完成结果先按版本 7 结算。

再把 R 改成 12，P 固定为 5。K = 4 时，S = 8，B 的等待从 10 降到 6。K = 16 时，S = 12，B 两次都等 10。K = 1 时才回到本例的立即响应模型。真实引擎每步的耗时可以不同，不能把 K 直接当作毫秒数，也不能凭本例选择最优 K。

## 对照公开源码

固定 TorchTitan [716a70c5](https://github.com/pytorch/torchtitan/tree/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/rl/generator)。[Generator.Config](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/rl/generator/generator.py#L168-L171) 中 `max_engine_steps_between_decisions` 的默认值为 16，具体配置可以覆盖。批量处理新到请求能减少连续解码中频繁插入预填充的机会。

- [EngineLoop 的步进循环](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/rl/generator/engine_loop.py#L381-L398) 在每步前检查是否还有工作。步后让出事件循环使新消息有机会入队，但不会逐步重新决策。
- [队列读取](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/rl/generator/engine_loop.py#L443-L465) 和[动作选择](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/rl/generator/engine_loop.py#L494-L541) 先收集消息，再决定是否加载。即使 B 先入队，同次决策看到加载时也会暂缓接纳 B。排空时不会把尚未接纳的 B 算进要等待的请求。
- [加载成功后重新决策](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/rl/generator/engine_loop.py#L353-L369)，B 无需再等 K 步。[完成回复](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/rl/generator/dispatcher.py#L255-L289) 分别使用接纳时记录的最小版本和完成时的当前版本。

## 复现与边界

在本仓库根目录运行[检查脚本](https://github.com/shooterli/torchtitan-rl-lab/blob/main/check_decision_burst.py)。默认下载并校验两份公开源码。已有对应提交的本地副本时，可追加 `--rl-dir /path/to/torchtitan/rl`。

```sh
uv run --no-project --python 3.11 --with numpy==2.2.6 python check_decision_burst.py
```

每行结果依次为加载开始时刻、B 等待、A 完成时刻、A 和 B 的版本范围。R 取 1 到 20，P 取 1 到 R，K 取 1 到 8 以及 16。210 组 (R, P) × 9 个 K × 两种策略 × 两种消息入队顺序，共 7,560 次回放，全部与计算式一致。只统计 P 小于 R 的不同 (R, P, K)，1,710 组里有 390 组在热切换加载前 A 已经结束。这个计数取决于枚举范围，不能用作线上概率。

本地 CPU 执行了抽取出的 `EngineLoop._run`、决策与调度回复方法。单 rank 广播、引擎、权重安装和时钟由脚本模拟。B 只需一步，两条请求可同时推进。没有运行真实模型、GPU 或传输，也没有测量吞吐。[下一篇](early-admission.md)让 B 先于加载消息到达，比较它在两种策略下何时获准开始、何时完成。
