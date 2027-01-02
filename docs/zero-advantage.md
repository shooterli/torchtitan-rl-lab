---
title: 样本被过滤后，零优势比例的分母是谁？
---

# 样本被过滤后，零优势比例的分母是谁？

[手册目录](index.md) · [空组与槽位补入](batch-refill.md) · [首批就绪时间](batch-window.md)

三个 rollout 的优势分别为 +0.5、−0.5 和 0。如果最后一个 rollout 的样本全被过滤，日志里的零优势比例应该是 1/3 还是 0/2？

**读这个指标时，先确认在哪一步计数。** 2027-01-01 核对的 TorchTitan 主线在有效 loss token 过滤前确定分母。[Issue #7046](https://github.com/pytorch/torchtitan/issues/7046) 记录了这个问题。[PR #7047](https://github.com/pytorch/torchtitan/pull/7047) 提议只计还有样本的 rollout，核对时尚未合并。后续构批器还会单独丢弃超长样本，这一步也会影响最后留下的 rollout。

## 两个相同的 0/2，来自两条路径

固定奖励为 1、0、0.5，直接给定上述优势。每条样本有一个 prompt token。先让前两个 rollout 各产生一个有效的短样本，只改变第三个 rollout。

| 第三个 rollout 的样本 | 主线记录 | PR 记录 | 长度检查后按 rollout ID 重算 |
| --- | ---: | ---: | ---: |
| 唯一的 completion logprob 是 NaN | 1/3 | 0/2 | 0/2 |
| 同一样本有一个 NaN 和一个有限值 | 1/3 | 1/3 | 1/3 |
| 两个分支，一个有效，一个全是 NaN | 1/3 | 1/3 | 1/3 |
| 唯一样本有效，但长度超过上限 | 1/3 | 1/3 | 0/2 |

第一行复现了上游问题。最后一行说明了提案的边界。构批器把原来的指标随组保留，额外记录丢弃的超长样本数。最右列由实验脚本根据长度检查后留下的样本去重计算，属于诊断用的对照值。

再把第二个 rollout 设成全无效，让第三个产生两个有效分支。留下的样本对应 ID 为 `[0, 2, 2]`。按样本算有 2/3 的样本优势为零，按 rollout 算则是 **1/2**。回放得到主线 1/3，PR 1/2。排查时应在同一组内按 rollout ID 去重，跨组时还要带上 group ID。

## 沿着源码定位分母

1. [主线样本构建器](https://github.com/pytorch/torchtitan/blob/ace930cca935696c234e1e93e7784cd435949956/torchtitan/rl/trainer/training_sample_builder.py#L257-L307)对已通过初选的 rollout 构建样本。[有效性检查](https://github.com/pytorch/torchtitan/blob/ace930cca935696c234e1e93e7784cd435949956/torchtitan/rl/trainer/training_sample_builder.py#L146-L149)在移位后寻找至少一个 loss mask 为真且 logprob 有限的 token。主线仍用初选时的 rollout 列表计算 `training_sample_builder/zero_advantage_frac`。
2. [PR 快照](https://github.com/pytorch/torchtitan/blob/2079130a0d475c8a766c0f59d6c0b8be97288018/torchtitan/rl/trainer/training_sample_builder.py#L257-L311)只在至少保留一个分支时加入该 rollout 的优势值。零值判断的绝对容差是 `1e-9`。单独的 `advantage` 汇总仍覆盖初选列表。
3. [构批器](https://github.com/pytorch/torchtitan/blob/ace930cca935696c234e1e93e7784cd435949956/torchtitan/rl/trainer/training_batch_builder.py#L475-L511)继续检查[打包长度](https://github.com/pytorch/torchtitan/blob/ace930cca935696c234e1e93e7784cd435949956/torchtitan/rl/trainer/training_batch_builder.py#L927-L939)。本例填充倍数为 1，上限为 3。一个 prompt token 加四个 completion token，移位后长度为 4，超过上限。若所有样本在这里被丢弃，组会标记为不可训练。
4. [Mean 的归约规则](https://github.com/pytorch/torchtitan/blob/ace930cca935696c234e1e93e7784cd435949956/torchtitan/rl/observability/metrics/types.py#L139-L154)将分子和分母分别相加。当三个 rollout 都没有有效样本时，PR 记录的计数对为 `(0, 0)`。单独归约得到 NaN，与计数对 `(1, 3)` 合并得到 1/3。这里不能把空组当成一个零比例观测。

## 可复算的 CPU 回放

在仓库根目录运行[检查脚本](https://github.com/shooterli/torchtitan-rl-lab/blob/main/check_zero_advantage.py)。默认从两个提交下载并校验公开源码的 Git blob。离线运行可加 `--root DIR`，将主线 `ace930cc` 和提案 `2079130a` 的 `torchtitan/rl` 目录分别放在 `DIR/main` 和 `DIR/pr` 下。两份目录均需包含 `trainer/training_sample_builder.py`、`trainer/training_batch_builder.py` 和 `observability/metrics/types.py`。

```sh
uv run --no-project --python 3.11 --with numpy==2.2.6 python check_zero_advantage.py
```

分支类型有四种。V 是有效短样本，N 只有 NaN，M 同时有 NaN 和有限值，L 有四个有限值且超长。每条 rollout 取一个或两个有序分支，共 4 + 16 = 20 种。三条 rollout 组合出 8,000 个输入，每个输入分别在两份快照运行。

| 检查项 | 输入数 | 复算方法 |
| --- | ---: | --- |
| 主线与提案的计数对不同 | 2,168 | 20³ − 18³ |
| 提案与长度检查后重算的计数对不同 | 3,904 | 20³ − 16³ |
| 有效性检查后整组已空 | 8 | 2³ |
| 仅在长度检查后整组变空 | 208 | 6³ − 2³ |

N、NN 两种组合在有效性检查后为空。L、LL、LN、NL 四种组合在下一步才变空。因此第二行统计至少有一条 rollout 属于这四种组合的输入。表中各行可能重叠，计数对变化也可能伴随相同的比例值。

回放实际执行了抽取的样本构建、过滤、长度判断和指标归约方法。输入、状态和日志是模拟的。每次只送入一个组，构批门槛设为两组，因此停在张量打包之前。这里没有 GPU 训练、梯度或线上发生率测量。[连续补入实验](double-refill.md)把两种空组接入工作缓冲区，核对首批就绪时间和随批保留的指标。
