---
title: 权重加载失败后，策略版本会前进吗？
---

# 权重加载失败后，策略版本会前进吗？

[手册目录](index.md) · [策略滞后](policy-lag.md) · [拉取失败的传播](pull-failure.md) · [传输关闭与重试](close-retry.md)

训练器要求两个生成器从版本 7 切换到 8。生成器 A 成功，生成器 B 有一个 rank 在写入途中报错。路由器报告整次拉取失败。此时 A 和 B 各是什么版本？还能根据版本号判断权重内容吗？

本机双进程实验得到 **A 为 8，B 的两个 rank 都为 7**。B 中成功完成写入的 rank 已拿到全部新值，报错的 rank 留下了部分新值。版本号可以帮助定位加载流程停在哪一步，单看它无法确认权重已经回滚。

## 一次加载有两层错误处理

本文固定 TorchTitan 提交 `78e711b483c3bdd2085d59c6f399cd03500f328e`。生成器的 [policy_version 属性](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/torchtitan/rl/generator/generator.py#L424-L427) 读取引擎循环保存的版本。

**同一个生成器内**，[加载方法](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/torchtitan/rl/generator/engine_loop.py#L544-L567) 先调用引擎写权重。捕获本地异常的 rank 把错误标记设为 1，其他 rank 设为 0。各 rank 在本生成器的通信组内通过 `all_reduce` 求和。本地发生错误时重新抛出原异常，其余 rank 看到非零总数时报告同组失败。只有归约成功且总数为零，才执行 `self.policy_version = version`。

**多个生成器之间**，[路由器](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/torchtitan/rl/routing/inter_generator.py#L201-L251) 并发发起预取和加载，收齐结果后按生成器索引汇报失败。它没有在这个方法里把成功的生成器恢复到旧版本。报错里的 `Generators [1]` 指第二个生成器 B，即使出错的是 B 的 rank 0，也会出现这个索引。

## 四组 CPU 实验

每组都重新创建引擎状态。初始权重是两个整数 `[7, 7]`，加载函数逐项写入 8。故障注入点在第一项写完后。A 固定成功，B 穷举两个 rank 的四种结果。

| B 中报错的 rank | 错误标记之和 | A 版本 | B 两个版本 | B 的 rank 0 权重 | B 的 rank 1 权重 | 路由结果 |
| --- | ---: | ---: | --- | --- | --- | --- |
| 无 | 0 | 8 | [8, 8] | [8, 8] | [8, 8] | 成功 |
| 0 | 1 | 8 | [7, 7] | [8, 7] | [8, 8] | B 失败 |
| 1 | 1 | 8 | [7, 7] | [8, 8] | [8, 7] | B 失败 |
| 0 和 1 | 2 | 8 | [7, 7] | [8, 7] | [8, 7] | B 失败 |

以第三行为例，B 的 rank 0 先写完两项，随后收到的错误总数为 0 + 1 = 1，所以跳过版本赋值。rank 1 保留自己的原始异常。路由器通过 rank 0 收到同组失败的异常，并将它保留在汇总异常的原因链中。表中错误总数由注入条件复算，权重和版本由进程实际收集并断言。

## 在本机复现

在仓库根目录运行 [检查脚本](https://github.com/shooterli/torchtitan-rl-lab/blob/main/check_policy_version.py)。需要带 Gloo 的 PyTorch，可在 macOS 或 Linux 上使用本机回环接口。

```sh
uv run --no-project --python 3.11 --with torch==2.8.0 --with numpy==2.2.6 python check_policy_version.py
```

默认下载固定提交的 `generator/engine_loop.py` 和 `routing/inter_generator.py`。已备好本地源码时，在命令末尾加 `--rl-dir /path/to/torchtitan/rl`。脚本核对两个 Git blob，抽取加载与路由方法，移除跟踪装饰器。使用下载和本地两种方式运行均得到上表结果，最后一行应为以下内容。

```text
PASS: four CPU/Gloo cases with simulated engines and actor calls.
```

- **实际执行**。Python 3.11、PyTorch 2.8.0、两个本机进程和真实 CPU 张量。A 使用仅含进程 0 的子组，B 使用两个进程组成的组。源码里的 `all_reduce` 汇总错误，脚本另用 `all_gather` 收集 B 的观测值。
- **模拟范围**。两个逻辑生成器共享进程 0。预取为空操作，actor 调用由本地函数替代，进程 1 直接执行 B 的加载。部分写入是人为构造的反例。未运行真实推理引擎、GPU、RDMA 或完整队列，也未模拟进程退出和集合通信卡死。
- **失败后的处理**。[引擎循环](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/torchtitan/rl/generator/engine_loop.py#L349-L359) 在加载返回后才回复成功。[外层异常处理](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/torchtitan/rl/generator/engine_loop.py#L400-L408) 会让待处理请求失败并清理资源。表格描述的是隔离方法退出时的状态，不能据此推断故障生成器仍能提供服务。

## 如何分析策略滞后

对失败的拉取，分别记录目标版本、生成器索引、出错的 rank 和最后成功加载的版本。例中 B 报告 7，不能据此给一条假想样本记上 8 − 7 = 1 步的滞后。计算样本年龄需要真实完成的 rollout 及其版本记录。下一篇跟踪[同一组请求跨过一次成功加载的情况](group-versions.md)，从[接纳时的版本标注](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/torchtitan/rl/generator/engine_loop.py#L494-L539)一直算到训练样本的策略滞后。
