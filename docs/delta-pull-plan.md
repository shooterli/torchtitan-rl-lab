---
title: Delta 权重同步何时回退全量读取
---

# Delta 权重同步何时回退全量读取

[手册目录](index.md) · [权重读取批处理](batched-weight-read.md) · [分阶段同步](cpu-weight-stages.md)

生成器缓存了旧权重，就一定能使用下次 delta 吗？需要先确认旧快照恰好对应上一轮 push，再核对每个 trainer rank 的记录和接收预算。少传字节只在这些条件满足时成立。

本文固定 TorchTitan `dc6e0d78107bc6e2dba95e1cda7645e590e189fb`，对应 2026-12-15 合并的 actor 接线 #6309。配套 transport #6624、codec #6623 已进入该版本；后续说明文档 #6625 在本次检查时仍开放。这里阅读已固定的代码，并在 CPU 上隔离执行读取计划方法，不复现上游硬件性能。 [actor 接线](https://github.com/pytorch/torchtitan/pull/6309) · [transport](https://github.com/pytorch/torchtitan/pull/6624) · [codec](https://github.com/pytorch/torchtitan/pull/6623)

## 先读 header，再决定读什么

trainer 为每个 generator rank 写 header，包含 push 序号和该 rank 所需 piece 的 record 目录。generator 从各 trainer rank 读取自己的 header；Controller 不承担逐条目录分发。生成器得到的 record 是某个 piece 的改动，不等于整个 tensor，也不等于一个 RDMA read。 [header 与目录实现](https://github.com/pytorch/torchtitan/blob/dc6e0d78107bc6e2dba95e1cda7645e590e189fb/torchtitan/rl/transport/model_state_dict_delta_transport.py#L54)

`_GeneratorDelta.plan_pull()` 的决定如下。这里的 push 是传输序号，不能直接当作 optimizer step 或样本的策略年龄。

| 输入状态 | 方法结果 | 调用方行为 |
| --- | --- | --- |
| 不同 trainer 的 header push 不一致 | 抛出 RuntimeError | 报错，不能将其解释成普通全量回退 |
| 本地 `prefetched_push` 不是 `push - 1`，包括新 generator 没有基线 | None | 走全量读取 |
| 任意 rank 的 `records` 为 None | None | 走全量读取 |
| 某 rank 所需 record 的总字节数超过该 rank 的接收预算 | None | 走全量读取 |
| 条件都满足，但没有所需改动 | `([], [])` | 不读 record；header 已经读过 |
| 条件满足且存在改动 | reads 与 records | 读取合并后的字节范围，按 piece 解码 |

任意一个 rank 触发 None，调用方就放弃此次 delta 计划，读取全部计划中的完整 pieces，并非只对那个 rank 回退。`records=None` 的含义也不同于空字典：前者要求全量，后者表示没有改动记录。 [完整计划方法](https://github.com/pytorch/torchtitan/blob/dc6e0d78107bc6e2dba95e1cda7645e590e189fb/torchtitan/rl/transport/model_state_dict_delta_transport.py#L411)

## 两条 record 不一定要读两次

使用公开方法注释中的字节范围作算例：piece 的 staging offset 分别为 0 和 16，它们的 record 位于 trainer delta buffer 的 `[300,318)` 和 `[318,351)`，共 18+33=51 字节。两段在源端相邻，可以合并成一次 `[300,351)` 读取。接收位置若从 88 开始，两条 record 仍分别对应 `[88,106)` 与 `[106,139)`，保持各自的 key 和解码边界。

若第二条改到 `[330,363)`，中间有 12 字节不需要的数据，方法产生两次读取；接收端仍紧接着放入 18 和 33 字节，不把源端的洞也传过来。不同 trainer 的 buffer 即使 offset 一样，也分别规划读取。 [相邻范围合并逻辑](https://github.com/pytorch/torchtitan/blob/dc6e0d78107bc6e2dba95e1cda7645e590e189fb/torchtitan/rl/transport/model_state_dict_delta_transport.py#L472)

接收预算为 51 时可以容纳此例，50 时回退。另设 header 为三条 piece 预留目录空间，按源码格式计算是 `8 × (2 + 3 × 3) = 88` 字节。于是单 trainer 的这个示例共读 88+51=139 字节；没有改动时依然需要 88 字节的 header。这个算例不含传输协议开销，不是完整模型的测量。脚本只测试显式给定的 record/receive offset，不执行 header 编解码或真实 buffer 布局构造。

## CPU 隔离检查

需要 **Python 3.10 或以上**，因为公开方法使用 `zip(strict=True)`。在仓库根目录运行：

```bash
python3 check_delta_pull_plan.py
```

脚本下载固定公开文件，核对 Git blob SHA-1 `927bdcb414869d6391a3e740f2d97f99a25bf415`，仅提取 `_GeneratorDelta.plan_pull`。它用内存 fixture 表示 header、plan 和 buffer 切片，检查 11 个场景：无基线、漏过 push、全量标记、容量不足、无改动、非本 rank 所需 piece、相邻与非相邻记录、两个 rank、单 rank 要求全量，以及混合 push 报错。还按返回范围复制合成字节，核对两条 record 的切片内容和 51 字节总量。

如果默认下载不可用，可对同一固定公开 checkout 使用：

```bash
python3 check_delta_pull_plan.py --source-file /path/to/public-checkout/torchtitan/rl/transport/model_state_dict_delta_transport.py
```

文件入口也检查完整 blob，其他版本会被拒绝。本次通过 GitHub Contents API 获取并核对文件，使用本机已有 Python 3.11 运行，11 个场景通过。系统默认 Python 3.9 不满足要求，脚本会直接说明所需版本。没有导入 Torch、执行 XOR codec、调用 RDMA、启动 actor 或使用 GPU。

## 计划通过之后还不能省略什么

实际 `read()` 会先检查上一轮是否已被加载、CPU write-back 是否失败；全量覆盖前等待 write-back。delta 读取/解码可以与旧 write-back 交叠，但发布新 batch 前也必须等待它，最后才更新 `prefetched_push`。因此只有序号检查不够，还需要完整加载和回写顺序维护真实 CPU 基线。本次隔离检查没有执行这些异步阶段，也没有验证权重重建数值。 [实际读取与等待顺序](https://github.com/pytorch/torchtitan/blob/dc6e0d78107bc6e2dba95e1cda7645e590e189fb/torchtitan/rl/transport/model_state_dict_delta_transport.py#L730)

full sync 仍是默认，delta 是单独选择的 transport。编码、解码、接收缓冲与后台回写也有成本；不能把减少的字节比例直接当作训练吞吐增益。当前 v0.4.0 smoke recipe 和 [native-cap 设计清单](native-cap-plan.md) 均未切换 delta。下一步先独立核对 read/load/write-back 的失败顺序，再考虑把这些阶段接入 CPU 时间线；真实 GPU 收益仍待受控实验。
