---
title: 热切换权重时，策略滞后能看出什么？
---

# 热切换权重时，策略滞后能看出什么？

[手册目录](index.md) · [同组请求与 KV 缓存](group-versions.md) · [策略滞后](policy-lag.md)

请求 A 在策略 7 下开始生成。此时版本 8 已经准备好，新请求 B 还在排队。如果训练日志里的平均策略滞后都是 1.5 步，能判断 A 是在切换前还是切换后结束的吗？

**单看平均值无法判断。** 下面的两个例子连最大滞后、超标比例和整批版本上下界都相同。区别保留在 A 自己的完成记录里。

## 两种时序，一组相同的年龄指标

每个请求来自一个新组，各自生成一条单轮训练样本。测试固定训练器消费版本为 9、目标滞后为 1 步。B 在加载消息之前入队，两条消息在同一次决策中被处理。

| 观察点 | 先等旧请求结束，`hot_swap=False` | 热切换，`hot_swap=True` |
| --- | --- | --- |
| 预取返回后的首次决策 | 继续推进 A，暂不接纳 B | 加载 8，暂不接纳 B |
| A 完成时 | 仍是版本 7，随后加载 8 | 已经加载 8 |
| B 获准开始时 | 版本 8 | 版本 8 |
| A 的最小、最大版本 | (7, 7) | (7, 8) |
| B 的最小、最大版本 | (8, 8) | (8, 8) |
| 两条样本的年龄 | 2、1 | 2、1 |
| 最小版本小于最大版本的样本数 | 0 | 1 |

[策略年龄函数](https://github.com/pytorch/torchtitan/blob/cfd0d6e12a137fd36175b5fa3a69d240705894da/torchtitan/rl/controller/metrics.py#L171-L236) 在消费时使用每条训练样本的最小版本。两组中 A 的年龄都是 9 − 7 = 2，B 的年龄都是 9 − 8 = 1。平均为 1.5，最大为 2，严格超过 1 步的样本占 50%。如果误用完成版本，热切换组就会被算成平均 1 步。

同样，把整批最小版本 7 和最大版本 8 相减，也无法分辨这两种时序。前一组的两个端点来自不同样本。保留每条样本的一对版本，才能检查它们是否相等。

## 从路由到样本的四个检查点

1. [路由配置](https://github.com/pytorch/torchtitan/blob/cfd0d6e12a137fd36175b5fa3a69d240705894da/torchtitan/rl/routing/inter_generator.py#L94-L106) 默认开启热切换。[拉取逻辑](https://github.com/pytorch/torchtitan/blob/cfd0d6e12a137fd36175b5fa3a69d240705894da/torchtitan/rl/routing/inter_generator.py#L211-L223) 先调用预取，再把 `drain = not hot_swap` 交给加载操作。关闭热切换只要求已接纳的请求结束，多轮 rollout 仍可在两轮之间更新权重。
2. [引擎决策](https://github.com/pytorch/torchtitan/blob/cfd0d6e12a137fd36175b5fa3a69d240705894da/torchtitan/rl/generator/engine_loop.py#L487-L540) 用已登记未完成数减去待接纳数。例中 A 和 B 都已登记，只有 B 待接纳，所以需要等的请求数为 2 − 1 = 1。A 结束后，B 不会阻塞加载。等待期间的 `STEP` 携带空的新请求列表。
3. [请求接纳](https://github.com/pytorch/torchtitan/blob/cfd0d6e12a137fd36175b5fa3a69d240705894da/torchtitan/rl/generator/dispatcher.py#L161-L174) 时保存最小版本，[完成回复](https://github.com/pytorch/torchtitan/blob/cfd0d6e12a137fd36175b5fa3a69d240705894da/torchtitan/rl/generator/dispatcher.py#L255-L288) 使用结束时安装的版本作为最大版本。测试把 A 的完成放在一个可控的生成步骤中，具体先后顺序由调度决策和测试给定的完成事件共同决定。
4. [构建训练样本](https://github.com/pytorch/torchtitan/blob/cfd0d6e12a137fd36175b5fa3a69d240705894da/torchtitan/rl/trainer/training_sample_builder.py#L478-L483) 时跨轮取最小和最大值。本例每条样本只有一轮。实际多轮请求还可能继承组内较早的 KV 版本，因此版本范围有跨度，不能单独证明某个 token 在哪次切换前后生成。参见[同组请求实验](group-versions.md)。

## 再加一个旧请求

设已接纳的请求数为 n，另有一个新请求 B。测试让每次等待时的生成步骤完成一个旧请求。所有旧请求的年龄均为 2，新请求为 1，所以平均年龄为 (2n + 1) / (n + 1)。

| 旧请求数 | 两种方式的平均年龄 | 最大年龄 | 超过目标 | 先等旧请求结束时有跨度的样本数 | 热切换时有跨度的样本数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.00 | 1 | 0% | 0 | 0 |
| 1 | 1.50 | 2 | 50% | 0 | 1 |
| 2 | 1.67 | 2 | 66.67% | 0 | 2 |

这里的跨度计数是脚本额外计算的诊断值 `changed`。它在样本上逐个比较版本上下界。三种负载下都分别打开、关闭了 KV 重置。由于没有复用旧组，新请求的最小版本始终是 8。

## 复现和版本边界

对照 [TorchTitan v0.5.0 发布版](https://github.com/pytorch/torchtitan/releases/tag/v0.5.0) 的 `cfd0d6e12a137fd36175b5fa3a69d240705894da` 和[主分支快照](https://github.com/pytorch/torchtitan/tree/fc475e1f87130d592c99ab3d42b7e216748ec310/torchtitan/rl) `fc475e1f87130d592c99ab3d42b7e216748ec310`。在本仓库根目录运行[实验脚本](https://github.com/shooterli/torchtitan-rl-lab/blob/main/check_hot_swap.py)。

```sh
uv run --no-project --python 3.11 --with numpy==2.2.6 python check_hot_swap.py
```

脚本从每个版本读取五份源码并逐一校验 Git blob。离线运行可在命令后追加 `--release-dir /path/to/release/torchtitan/rl --main-dir /path/to/main/torchtitan/rl`。每个版本各执行 2 种切换方式 × 2 种 KV 设置 × 3 种负载，两套快照的事件顺序、版本范围和指标逐项一致。

```text
PASS: 12 paired cases across two revisions (24 CPU replays).
```

本地使用 Python 3.11 和 NumPy 2.2.6，执行抽取出的路由、引擎决策、调度回复、样本构建和指标计算方法。Actor、预取、权重安装、生成结束事件和指标容器由测试提供。没有运行 GPU、推理引擎或真实传输，不能从这些事件推断速度收益。下一篇用[交互时间轴](swap-timeline.md)分别考察加载耗时、旧请求完成时间和新请求等待时间。
