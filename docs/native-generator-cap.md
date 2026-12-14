---
title: 用上游正式配置固定生成器并发上限
---

# 用上游正式配置固定生成器并发上限

[手册目录](index.md) · [吞吐对照](throughput.md) · [运行配置记录](run-records.md)

本项目最初发现：改变 rollout 缓冲深度时，生成器的派生 sequence cap 也会变，吞吐对照就混入了第二个变量。因此 v0.4.0 实验用了本地固定上限补丁。上游 #6332 现在提供正式字段 `generator.max_num_seqs`；本文核对合并提交 `21cc274d`，说明如何与原基线区分。 [官方改动](https://github.com/pytorch/torchtitan/pull/6332)

## 两个版本各用哪个字段

| 实验版本 | 固定上限的方式 |
| --- | --- |
| 本项目固定的 v0.4.0，附本地补丁 | `config.generator_max_num_seqs = 128` |
| 上游 `21cc274d` 的新配置接口 | `config.generator.max_num_seqs = 128` |

新字段属于 Generator.Config，由 generator 在初始化引擎前解析。Controller 只提供每个 generator DP rank 平均分到的在途 rollout 数。原补丁的字段属于 Controller，两者不能互换；本仓库现有 smoke recipe 仍按 v0.4.0 编写，尚未整体迁移到 main。 [新字段与解析方法](https://github.com/pytorch/torchtitan/blob/21cc274d9a96fc36fe1c6e6688965bab30dad83d/torchtitan/rl/generator/generator.py#L150-L158) · [初始化时解析](https://github.com/pytorch/torchtitan/blob/21cc274d9a96fc36fe1c6e6688965bab30dad83d/torchtitan/rl/generator/generator.py#L306-L307)

在该新版本、由相应 recipe 构造出的配置上，可设置：

```python
config.generator.max_num_seqs = 128
```

这是新字段的赋值方式，不是一条可以把旧版 recipe 自动迁移到 main 的启动命令。迁移还需核对依赖、数据和其他配置接口；两条对照必须使用同一个上游版本。

## 默认派生值与显式覆盖不同

设平均在途数为 A，token budget 为 B。B 未设置时按 2048 处理。默认上限来自 `2 × A`，至少满足 `B / 64`，向上取二的幂后再限制到 B。显式覆盖则直接使用给定值，但必须处于 `[B / 64, B]`，越界抛出 ValueError。检查在解析方法中进行，因此配置构造后再赋值也受检查。

| B=2048 的输入 | 默认或指定值 | 解析结果 |
| --- | --- | --- |
| A=8 | 不覆盖 | 32，下界生效 |
| A=22 | 不覆盖 | 64，向上取二的幂 |
| A=32 / 64 | 不覆盖 | 64 / 128 |
| A=32 / 64 | 都覆盖为 128 | 都为 128 |
| A=192 | 覆盖为 33 | 33，覆盖值不必是二的幂 |
| A=192 | 覆盖为 31 或 2049 | 拒绝，超出 32–2048 |

这张表对应新方法的输入，不等于已经运行新的同步/异步 GPU recipe。固定 cap 只消除了一个配置差异，实际活跃 sequence 数还可能受 KV cache 容量和请求长度影响。 [完整解析实现](https://github.com/pytorch/torchtitan/blob/21cc274d9a96fc36fe1c6e6688965bab30dad83d/torchtitan/rl/generator/generator.py#L234-L275) · [上游 CPU 测试](https://github.com/pytorch/torchtitan/blob/21cc274d9a96fc36fe1c6e6688965bab30dad83d/tests/rl/unit_tests/cpu/test_generator.py)

## 启动显存也可能受 cap 影响

上游问题说明指出，CUDA graph profile 的最小 KV 分配会受到 sequence cap、capture size 和每页 token 数影响。假设 profile 覆盖 2048 个 sequence，每页 256 token，每 token KV 为 144 KiB，则这部分预算为 `2048 × 256 × 144 KiB = 72 GiB`；cap 降至 256 时变为 9 GiB。这是复算给定参数的 KV 项，不包含权重、其他工作区或完整运行峰值，也不保证设成 256 就适合任何模型。 [启动 OOM 背景与适用条件](https://github.com/pytorch/torchtitan/pull/6332)

## 本地验证和迁移边界

```bash
python3 check_generator_cap.py
```

脚本下载固定提交，仅提取公开 `resolve_max_num_seqs` 方法，使用最小配置对象检查 11 个接受案例和两个越界拒绝案例，包括默认上下界、非二次幂覆盖和两组固定为 128 的对照。它不导入 TorchTitan，不初始化 vLLM 或 GPU。内存算例另以整数单位复算。

若 raw GitHub 下载不可用，可用 `--source-file` 指定已固定在 `21cc274d` 的公开 checkout 中的 `torchtitan/rl/generator/generator.py`。本次验证通过 GitHub Contents API 获取同一固定提交的文件、核对 blob 哈希后使用此入口执行；未读取其他项目的源文件。

目前保留 v0.4.0 recipe 与补丁以便复现历史实验。后续在独立的新版本对照中使用原生字段，保存解析配置和 generator 启动日志，再验证实际 `max_num_seqs`、CUDA graph 行为、显存和吞吐。今天完成的是源码与配置边界核对，尚无新版训练实测。

固定 cap 后，还需核对 [KV page size、batch-invariant 模式与引擎默认值](kv-page-rule.md)，避免继续混入 attention 路径和分配粒度的变化。

下一步的 [双组实验清单](native-cap-plan.md) 将共同版本、cap 与页规则写成可在 CPU 上检查的设计文件，并单列启动前仍缺少的证据。
