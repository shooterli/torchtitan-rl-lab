---
title: 连续两个空组，为什么第二个补入组反而先进入首批？
---

# 连续两个空组，为什么第二个补入组反而先进入首批？

[手册目录](index.md) · [单次补入](batch-refill.md) · [零优势计数](zero-advantage.md) · [窗口取组](batch-window.md)

当首批迟迟凑不齐时，可以先查两件事。补入组完成时，窗口是否已经覆盖它？已经释放槽位的空组，有哪些指标仍跟着首批走？

[单次补入实验](batch-refill.md)里，六个槽位、每批两个可训练组、窗口宽度为 4 时，组 6 无法进入首批。**多一个空组就能改变这个结论。** 这次把上游样本过滤、缓冲区取组和构批器放到同一次 CPU 回放中，观察两次释放带来的变化。

## 用一条时间线复算

初始组 0 到 5 的就绪时刻是 `[1, 2, 3, 9, 10, 11]`。组 0 没有有效的 loss token，组 1 的样本全部超长。其余组都有可训练样本。每取走一个空组，就释放一个槽位并立即加入下一组。所有时间均为虚拟刻度。

- 时刻 1 取走组 0，补入组 6，耗时 3，预计在 4 完成。
- 时刻 2 取走组 1，补入组 7，耗时 1，预计在 3 完成。
- 时刻 3 先登记组 2 和 7 的完成事件。组 2 编号较小，先被取走。此时最老的未取组是组 3，首批还差一个可训练组。

| 窗口宽度 W | 取走组 2 后的组号范围 | 首批可训练组 | 凑齐时刻 |
| ---: | --- | --- | ---: |
| 2 | 3 到 4 | 2、3 | 9 |
| 4 | 3 到 6 | 2、6 | 4 |
| 6 | 3 到 8 | 2、7 | 3 |
| 8 | 3 到 10 | 2、7 | 3 |

W = 4 时，组 7 已完成却在窗口外，组 6 在时刻 4 先被取走。W = 6 时，组 7 在时刻 3 就能被取走，首批无需再等组 6。

**为什么增加一个空组就能让组 6 进入宽度为 4 的窗口？** 组 6 可见之前，组 0、1、2 必须都被取走。只有一个空组时，这三个组至少贡献两个可训练组，首批已经凑齐。有两个空组时，三个组可能只贡献一个可训练组。若还想看到组 7，则必须先取走组 0 到 3。四个组里即使有两个空组，首批也已经凑齐。

## 槽位已释放，指标还在吗？

每组放入三条 rollout，优势依次为 +0.5、−0.5、0。沿用[零优势实验](zero-advantage.md)的输入约定。N 表示唯一的 completion logprob 为 NaN，L 表示样本有效但超长，V 表示有效短样本。每个样本有一个 prompt token，移位后长度上限为 3，填充倍数为 1。

首个例子中，构批器取走四个组的记录。它们在 `zero_advantage_frac` 中的贡献可以逐项相加。

- 组 0 是 NNN。三个样本都在有效性检查时被过滤。主线计数对为 `(1, 3)`，PR 为 `(0, 0)`。
- 组 1 是 LLL。三个样本在计算指标之后才因超长被丢弃。两个快照都保留 `(1, 3)`。
- 两个可训练组都是 VVN。各保留两条非零优势的 rollout。主线每组计 `(1, 3)`，PR 每组计 `(0, 2)`。

所以主线合计 **4/12**，PR 合计 **1/7**，按长度过滤后实际留下的 rollout 去重重算则为 **0/4**。这里用随批记录调用上游 Mean 归约。三种结果对应不同的统计范围。两份快照取到的训练样本一致。

再把原始就绪时刻改成 `[1, 5, 1, 5, 5, 5]`，窗口宽度取 8。不补入时，首批等到时刻 5，包含组 1 的指标。若组 6 在时刻 2 完成，首批已由组 2、6 凑齐，组 1 尚未被取走。PR 的计数随之从 1/7 变为 0/4。**只改取组顺序和时机，就可能改变这一批的指标。** 这个变化本身不能说明模型学得更好。

## 回放范围与结果

固定六个初始槽位，`num_prompts_per_train_step=2`、`target_offpolicy_steps=2`。把 `windowed_fifo_batches` 依次设为 1、2、3、4，对应 W 为 2、4、6、8。每个初始组在时刻 1 或 5 完成。从六个组中选两个空组，编号较小的设为 NNN，较大的设为 LLL。两次补入按实际释放顺序各耗时 1 或 2。

每个窗口有 64 × 15 × 4 = 3,840 种输入。对照组保留相同的完成事件和过滤结果，释放后不补入。两次补入未必都会触发，首批凑齐即停止。

| W | 触发两次释放 | 组 6 入批 | 组 7 入批 | 首批提前 | PR 计数对改变 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 768 | 0 | 0 | 0 | 0 |
| 4 | 768 | 12 | 0 | 12 | 0 |
| 6 | 724 | 308 | 16 | 284 | 28 |
| 8 | 624 | 840 | 120 | 780 | 32 |

最后两列都与同窗口下不补入的对照比较。两个补入组可能同时入批。每个源码快照运行了 15,360 个补入场景、3,840 个不补入基准和 6 个示例。脚本用就绪时刻和窗口前缀约束独立推算可取顺序，每次释放后重新计算截点，并核对实际取组、释放、样本 ID 和随批指标。表中次数只描述这个枚举范围。

## 源码与复现

2027-01-02 核对了主线 [ace930cc](https://github.com/pytorch/torchtitan/blob/ace930cca935696c234e1e93e7784cd435949956/torchtitan/rl/trainer/training_sample_builder.py#L257-L307) 和尚未合并的 [PR #7047 快照](https://github.com/pytorch/torchtitan/blob/2079130a0d475c8a766c0f59d6c0b8be97288018/torchtitan/rl/trainer/training_sample_builder.py#L257-L311)。当天主线 [eb8fe12d](https://github.com/pytorch/torchtitan/blob/eb8fe12d034994add0e9d53be8de28ece2d914a6/torchtitan/rl/trainer/training_batch_builder.py#L633-L666) 的四份回放源码与 ace930cc 对应文件的 Git blob 一致。

[缓冲区](https://github.com/pytorch/torchtitan/blob/ace930cca935696c234e1e93e7784cd435949956/torchtitan/rl/controller/work_buffer.py#L194-L238)约束组号的可见范围。[控制器](https://github.com/pytorch/torchtitan/blob/ace930cca935696c234e1e93e7784cd435949956/torchtitan/rl/controller/controller.py#L1433-L1452)依据[构批器的返回值](https://github.com/pytorch/torchtitan/blob/ace930cca935696c234e1e93e7784cd435949956/torchtitan/rl/trainer/training_batch_builder.py#L475-L514)释放槽位。[取组方法](https://github.com/pytorch/torchtitan/blob/ace930cca935696c234e1e93e7784cd435949956/torchtitan/rl/trainer/training_batch_builder.py#L633-L666)累积所有已取组的指标，只用含样本的组满足批次门槛。

在仓库根目录运行[联合回放脚本](https://github.com/shooterli/torchtitan-rl-lab/blob/main/check_double_refill.py)。默认下载并校验两份快照。离线可追加 `--root DIR`，将两份快照的 `torchtitan/rl` 分别放在 `DIR/main` 和 `DIR/pr` 下。除[上一节](zero-advantage.md)的三份文件外，每份还需 `controller/work_buffer.py`。

```sh
uv run --no-project --python 3.11 --with numpy==2.2.6 python check_double_refill.py
```

回放执行了抽取的样本构建、缓冲区和构批方法。输入数据、生产者、控制器调用和时钟由脚本模拟。构批过程停在 `_take_groups()` 返回处，没有运行张量打包、GPU 或优化器。下一步可在第一个空组释放后暂停，比较重启前后尚未训练的组 ID 与指标是否完整保留。
