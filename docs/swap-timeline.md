---
title: 权重热切换能让新请求少等多久？
swap_timeline: true
---

# 权重热切换能让新请求少等多久？

[手册目录](index.md) · [热切换与策略滞后](hot-swap.md) · [分阶段同步实验](cpu-weight-stages.md)

旧请求 A 正在生成，新请求 B 将在预取结束后到达。**热切换能让 B 更早开始，也可能让 A 更晚结束。** 默认例子里，B 少等 8 个刻度，A 晚 3 个刻度完成。拖动滑块，试试 B 迟到时会发生什么。

<div id="swap-timeline" hidden></div>

两幅图共用时间轴，黑色短线标出每行事件的结束时刻。B 一行只画从到达到获准开始的等待时间，等待为零时只剩短线。所有时间均为模拟刻度。图表未加载时可直接按下表复算。

## 默认例子

从预取开始计时。A 还需要 12 个刻度的生成工作。预取花 4 个刻度，其间 A 继续运行。加载暂停生成 3 个刻度。B 在预取结束后 1 个刻度到达，即 t = 5。

| 事件 | 等 A 结束 | 热切换 |
| --- | --- | --- |
| 权重预取 | 0 到 4 | 0 到 4 |
| A 生成 | 0 到 12 | 0 到 4，7 到 15 |
| 权重加载 | 12 到 15 | 4 到 7 |
| A 完成，最小和最大版本 | t = 12，(7, 7) | t = 15，(7, 8) |
| B 接纳，使用版本 8 | t = 15 | t = 7 |
| B 等待 | 15 − 5 = 10 | 7 − 5 = 2 |

**B 少等的 8 个刻度来自 A 在预取结束时剩下的工作。** A 晚完成的 3 个刻度来自加载暂停。两者衡量不同请求的不同事件，不能相减后称为吞吐收益。图中没有计算 B 开始后的服务时间。

## B 晚到时会怎样

保持前三个输入不变，只调最后一个滑块。热切换在 t = 7 就绪，等待 A 结束的方案在 t = 15 就绪。

| 预取结束后多久到达 | B 到达时刻 | 等 A 结束时 B 等待 | 热切换时 B 等待 | B 少等 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 10 | 2 | 8 |
| 9 | 13 | 2 | 0 | 2 |
| 11 | 15 | 0 | 0 | 0 |

最后一行里 B 已经没有等待收益，A 仍晚完成 3 个刻度。也可以把 A 的剩余工作改成 4，让它恰好在预取结束时完成。模型约定同一时刻先记录 A 完成，再处理加载，此时两种方案完全一致。

## 如何复算

记 A 的剩余工作为 R，预取耗时为 P，加载暂停为 L，B 在预取结束后的到达间隔为 D。B 的到达时刻为 P + D。

- 等 A 结束时，权重就绪时刻为 `max(R, P) + L`，A 完成时刻为 R。
- 热切换时，权重就绪时刻为 `P + L`。若 R 大于 P，A 完成时刻为 R + L，否则仍为 R。
- B 在两种方式下都要等权重就绪。等待时间为 `max(0, 就绪时刻 − 到达时刻)`。两者相减，B 少等 `max(0, R − P − max(0, D − L))` 个刻度。

固定两个独立新组、每组一条单轮样本，假设 B 在下次更新前完成。训练器在版本 9 消费时，A 和 B 的最小版本都是各自开始时的 7 和 8，两种方案的平均策略年龄都是 1.5 步。上一节的时间差无法从这个均值反推。参见[版本范围与年龄的对照实验](hot-swap.md)。

## 源码依据和模型假设

固定 TorchTitan 提交 `716a70c5eb2a45e6eb6c529ea023efc58d530c68`。[路由器](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/rl/routing/inter_generator.py#L201-L223) 在预取返回后传入 `drain = not hot_swap`。[引擎决策](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/rl/generator/engine_loop.py#L494-L541) 优先处理加载，需要排空时继续推进已接纳请求，暂缓新请求。[版本标记](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/rl/generator/dispatcher.py#L255-L289) 分别记录接纳时保存的最小版本和完成版本。

模型限定单生成器、`cpu_prefetch` 和成功加载。B 固定在同一生成器，最早在预取结束时到达。[多生成器路由](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/rl/routing/inter_generator.py#L129-L149) 可能把新请求送到其他生成器。这里还假设预取完全重叠、加载独占、调度立刻响应，B 获准开始后不拖慢 A。真实系统的决策间隔、KV 重算、内存争用和并发容量都可能改变结果。

## 运行独立检查

在仓库根目录执行下列命令，只需 Node.js。第一条调用网页使用的[计算函数](https://github.com/shooterli/torchtitan-rl-lab/blob/main/docs/assets/swap-timeline.js)，第二条用[逐刻度模拟](https://github.com/shooterli/torchtitan-rl-lab/blob/main/test_swap_timeline.cjs)独立核对。

```sh
node -e "console.log(require('./docs/assets/swap-timeline.js')(12, 4, 3, 1))"
node --test test_swap_timeline.cjs
```

本地覆盖 24 × 17 × 13 × 25 = 132,600 组输入，两种方案共 265,200 条时间线。逐刻度结果与公式一致，包括零时长、同时到达和预取先于或晚于 A 完成的情况。这项检查验证模型内部一致性。尚未测量真实 GPU、传输带宽或服务延迟。[下一篇](decision-burst.md)用公开引擎循环回放同一场景，检查错过一次决策后，B 还可以少等多久。
