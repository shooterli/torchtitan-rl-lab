---
title: 重置 KV 缓存后，为什么策略滞后可能不变？
---

# 重置 KV 缓存后，为什么策略滞后可能不变？

[手册目录](index.md) · [策略滞后](policy-lag.md) · [加载失败与版本更新](policy-version-load.md)

在同一个生成器上，A 组的第一轮使用策略 7，第二轮在策略 8 加载成功后开始。开启 KV 缓存重置后，第二轮记录的最小版本从 7 升到 8，训练时的平均策略滞后会下降吗？

**取决于这两轮怎样组成训练样本。** 本例把两轮合在一起时，平均滞后始终是 1.5 步。拆开后，平均值从 1.67 步降到 1.33 步。这个差异来自版本记录和样本划分，实验没有测量缓存命中率或生成速度。

## 入队、接纳和完成是三个时刻

本文固定 TorchTitan 提交 `d517bb37168456950619f2b8c302a3447721f6e6`。在单个生成器上执行以下顺序。

1. A1 在版本 7 获准开始生成并完成。随后，同组的 A2 和新组的 B1 先入队，版本 8 的加载请求紧接着入队。
2. [引擎循环](https://github.com/pytorch/torchtitan/blob/d517bb37168456950619f2b8c302a3447721f6e6/torchtitan/rl/generator/engine_loop.py#L486-L541) 在一次决策里看到了三条消息。此时两个请求已经登记，尚未接纳的也有两个，正在生成的数量为 2 − 2 = 0。即便加载要求先等旧请求结束，也可以直接加载。测试断言 A2 和 B1 此时都还没有最小版本。
3. 脚本模拟加载成功，将当前版本更新为 8。下一次决策才接纳 A2 和 B1。调度器[记录接纳时的最小版本](https://github.com/pytorch/torchtitan/blob/d517bb37168456950619f2b8c302a3447721f6e6/torchtitan/rl/generator/dispatcher.py#L161-L174)，再在[返回结果时写入完成版本](https://github.com/pytorch/torchtitan/blob/d517bb37168456950619f2b8c302a3447721f6e6/torchtitan/rl/generator/dispatcher.py#L255-L288)。

表中每格依次为 `min_policy_version` 和 `max_policy_version`。两种设置都使用同样的队列顺序。

| 加载时重置 KV | A1 | A2 | B1 |
| --- | --- | --- | --- |
| 关闭，默认 | (7, 7) | (7, 8) | (8, 8) |
| 开启 | (7, 7) | (8, 8) | (8, 8) |

[生成器配置](https://github.com/pytorch/torchtitan/blob/d517bb37168456950619f2b8c302a3447721f6e6/torchtitan/rl/generator/generator.py#L173-L184) 的 `reset_kv_cache_on_model_state_dict_load` 默认为 `False`。保留缓存时，同一组在该生成器上沿用第一次接纳时记录的版本，因为后续请求可能复用先前的 KV。A2 的 7 表示最早可能依赖的版本，不能据此断言发生了缓存命中。开启重置后，新接纳的请求使用当前版本。

脚本还在 A 组结束后调用 [release_groups](https://github.com/pytorch/torchtitan/blob/d517bb37168456950619f2b8c302a3447721f6e6/torchtitan/rl/generator/engine_loop.py#L218-L226)，再用相同组号发出一次测试请求。两种设置下都得到最小版本 8。这个探针只验证旧记录已清除，不模拟组释放和接纳并发发生的情况。

## 用同样的三次生成复算样本年龄

固定训练器消费版本为 9，目标滞后为 1 步。A1 的提示和回答各有一个 token，合起来是 `[1, 42]`。B1 独立产生一条样本。我们只改变 A2 如何接续 A1。

- **延续历史**。A2 复用前两个 token，再追加提示和回答 `[2, 42]`。得到一条 A 组样本 `[1, 42, 2, 42]`，只有两个回答 token 参与训练。两轮取最小版本，开启重置后仍是 min(7, 8) = 7。
- **改写历史**。A2 的提示从第一个 token 起就发生变化，复用长度为 0。[构建器会另起一条样本](https://github.com/pytorch/torchtitan/blob/d517bb37168456950619f2b8c302a3447721f6e6/torchtitan/rl/trainer/training_sample_builder.py#L411-L457)，A1 和 A2 各自保留自己的版本。两种情况下都按[每条样本内各轮的最小和最大值](https://github.com/pytorch/torchtitan/blob/d517bb37168456950619f2b8c302a3447721f6e6/torchtitan/rl/trainer/training_sample_builder.py#L486-L496)汇总。

| A 组历史 | 重置 KV | 全部样本的最小版本 | 年龄，单位为步 | 平均 | 最大 | 超过 1 步 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 延续 | 关 | 7、8 | 2、1 | 1.50 | 2 | 50% |
| 延续 | 开 | 7、8 | 2、1 | 1.50 | 2 | 50% |
| 改写 | 关 | 7、7、8 | 2、2、1 | 1.67 | 2 | 66.67% |
| 改写 | 开 | 7、8、8 | 2、1、1 | 1.33 | 2 | 33.33% |

最后一行平均值为 (2 + 1 + 1) / 3，只有第一条严格超过目标，因此超标比例为 1 / 3。对比开关时要固定历史处理方式。跨行比较延续与改写时，分母也从两条变成了三条。

[指标函数](https://github.com/pytorch/torchtitan/blob/d517bb37168456950619f2b8c302a3447721f6e6/torchtitan/rl/controller/metrics.py#L171-L236) 还区分目标和硬上限。四行的最大年龄都是 2。将 `max_offpolicy_steps` 设为 2 均通过，设为 1 均触发异常。脚本直接把合成样本交给指标函数，跳过上游调度窗口，借此核对边界条件。这个反例不能用于断言实际调度器会放行超限样本。

## 在 CPU 上复现

在仓库根目录运行 [check_group_versions.py](https://github.com/shooterli/torchtitan-rl-lab/blob/main/check_group_versions.py)。

```sh
uv run --no-project --python 3.11 --with numpy==2.2.6 python check_group_versions.py
```

脚本读取四份固定版本的公开源码并核对 Git blob。已有本地副本时可在命令末尾追加 `--rl-dir /path/to/torchtitan/rl`。输出中的 `joined` 和 `split` 分别对应延续和改写，括号内依次为平均步数、最大步数、超标百分比。

```text
reset=False A2=(7,8) B1=(8,8) joined=(1.5, 2.0, 50.0) split=(1.67, 2.0, 66.67) released=8
reset=True A2=(8,8) B1=(8,8) joined=(1.5, 2.0, 50.0) split=(1.33, 2.0, 33.33) released=8
```

本地用 Python 3.11 和 NumPy 2.2.6 执行提取的决策、版本标注、完成回复、样本构建和年龄计算逻辑。请求与完成数据、加载成功、指标容器及日志由测试提供。没有运行真实推理引擎、分布式通信、KV 分配或 GPU。下一篇对照[等待旧请求完成与热切换权重](hot-swap.md)，比较同一请求在更新前后记录的版本范围。
