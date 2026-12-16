---
title: gpu_fetch 的有界 staging 与跨组分块
---

# gpu_fetch 的有界 staging 与跨组分块

[手册目录](index.md) · [权重读取批处理](batched-weight-read.md) · [双槽位生命周期](offload-prefetch.md)

大 load group 是否一定需要同样大的 staging buffer？TorchTitan 2026-12-16 合并的 #6237 接通 GPU direct weight sync，随后 #6656 将读取分成有界 chunks。本文固定后者的提交 `d51aa52c90f6392b716f36dca194fa360bee4577`，核对分块与缓冲区复用的区别，并在 CPU 上执行公开构造器中的计划逻辑。 [GPU direct 接线](https://github.com/pytorch/torchtitan/pull/6237) · [分块改动](https://github.com/pytorch/torchtitan/pull/6656)

## 先看实际配置与内存边界

在固定源码中，每个 staging buffer 的上限来自 `ModelStateDictTransport.Config.gpu_staging_nbytes`，默认 `1 * 1024 * 1024 * 1024`，即 1 GiB，可以配置。PR 描述提到的固定常量不是该提交最终的配置接口。 [配置定义](https://github.com/pytorch/torchtitan/blob/d51aa52c90f6392b716f36dca194fa360bee4577/torchtitan/rl/transport/model_state_dict.py#L390)

`DoubleBufferedReader` 把多个 group 的 reads 展平后按行切分，chunk 可以跨过 group 边界。每个 buffer 实际计划大小 S 是最大 chunk 的末端位置，不一定填满配置上限 B。

| 一轮读取的 chunk 数 | 源码计划的 staging tensor 字节量 |
| --- | --- |
| 0 | 0，不分配 |
| 1 | S，使用一个 buffer |
| 2 或更多 | 2 × S，交替使用两个 buffer，S ≤ B |

默认值因此约束的是 staging tensors 至多 2 GiB，不能把它理解成生成器总显存上限。模型权重、KV cache、其他工作区和分配器开销需要另算。分配、注册和释放发生在读取一轮数据期间；单纯构造计划不会分配这些 GPU tensors。 [构造器](https://github.com/pytorch/torchtitan/blob/d51aa52c90f6392b716f36dca194fa360bee4577/torchtitan/rl/transport/_double_buffered_reader.py#L97) · [实际分配方法](https://github.com/pytorch/torchtitan/blob/d51aa52c90f6392b716f36dca194fa360bee4577/torchtitan/rl/transport/_double_buffered_reader.py#L255)

## 一个跨 group 的可复算例子

设 B=64 字节，三个 reads 对应 g0=32、g1=144、g2=16 字节，行宽均为 8 字节。这里的微型尺寸用于检查切片，不表示实际模型大小或传输时间。

| chunk / buffer | 内容 | staging 位置 | payload 字节数 |
| --- | --- | --- | --- |
| c0 / A | g0 全部；g1 的行 0–3 | `[0,32)`；`[32,64)` | 64 |
| c1 / B | g1 的行 4–11 | `[0,64)` | 64 |
| c2 / A | g1 的行 12–17；g2 全部 | `[0,48)`；`[48,64)` | 64 |

g1 的 18 行被分为 4+8+6 行，远端起点按 `first_row × row_nbytes` 前移，没有拆开单行。只比较这个例子的 staging tensor 容量：按最大 group 各分配一个 buffer 会需要 `2 × 144 = 288` 字节；有界方案需要 `2 × 64 = 128` 字节。该差值是计划算术，不能当作真实显存峰值或速度收益。

调用方仍按 load group 顺序消费。reader 在遇到属于后续调用的 key 时暂停，所以一个 chunk 可在两个调用之间保留未消费部分，下一 chunk 的预取也可保持在途。group 的最后一个 piece 完成复制后，调用方继续既有 all-gather。本文没有执行这条 tensor 加载路径。 [按 key 消费](https://github.com/pytorch/torchtitan/blob/d51aa52c90f6392b716f36dca194fa360bee4577/torchtitan/rl/transport/_double_buffered_reader.py#L171) · [展平 group 与 read_into 顺序](https://github.com/pytorch/torchtitan/blob/d51aa52c90f6392b716f36dca194fa360bee4577/torchtitan/rl/transport/model_state_dict.py#L602)

## payload、对齐和行宽是三个不同约束

每个 part 的 staging 起点按 16 字节对齐。B=32 时，连续三个 reads 为 10、6、8 字节，行宽均为 2：第一 chunk 的 10 字节放在 `[0,10)`，6 字节放在 `[16,22)`；下一个 part 已没有可用的对齐位置，8 字节进入第二 chunk。两个 chunk 的 payload 分别为 16 和 8，最大 extent 却是 22，计划的两个 buffer 因而各为 22 字节。**不能只累加 payload 来估计 staging 布局。**

若一个 row 自身比 B 大，构造器抛出 ValueError；read 字节数不是整行时由 assert 拒绝。96 字节、行宽 24、B=64 的 read 会变成两个 48 字节 chunk，而不是切成 64+32。连续 shard 可按元素切，packed/strided piece 则需沿第一维的完整切片切分；实际 `row_nbytes` 由 transport 计算。 [行宽与 packed key](https://github.com/pytorch/torchtitan/blob/d51aa52c90f6392b716f36dca194fa360bee4577/torchtitan/rl/transport/model_state_dict.py#L592)

## 分块正确不等于可以立即覆写 buffer

源码在 `_land` 等当前 chunk 到达后，启动另一 buffer 的下一 chunk 读取；`_start` 在重用同一 buffer 前同步其复制完成事件。最终释放注册前也等待复制完成。读取或复制失败后 reader 标记为 failed，后续调用被拒绝；失败的等待本身不能证明 RDMA 已停止写入，因此注册保持到 transport 关闭。以下隔离检查只覆盖计划，未执行这些事件、失败处理或真实 DMA。 [预取与复用顺序](https://github.com/pytorch/torchtitan/blob/d51aa52c90f6392b716f36dca194fa360bee4577/torchtitan/rl/transport/_double_buffered_reader.py#L229) · [重用前的等待](https://github.com/pytorch/torchtitan/blob/d51aa52c90f6392b716f36dca194fa360bee4577/torchtitan/rl/transport/_double_buffered_reader.py#L276)

## 在本地检查计划

在仓库根目录运行，只使用 Python 标准库：

```bash
python3 check_reader_chunks.py
```

脚本核对公开文件的 Git blob SHA-1 `55bc6a796969aa21fa08f085dcd02815de10d2dc`，只载入实际的 `RemoteRead`、`_Part`、`_ALIGNMENT` 和 `DoubleBufferedReader.__init__`。remote slice 使用内存中的描述对象，不下载权重，也不调用传输接口。

八个具名案例覆盖空计划、零字节、恰好填满、跨组、对齐空洞、整行切分及两个拒绝条件。另遍历 600 组小尺寸输入，独立核对每个 read 的行恰好覆盖一次、源偏移保持、part 有序且不重叠、起点对齐、末端不越界，以及构造期间未分配 buffer。输出中的五元组为 `(read序号, first_row, num_rows, staging_offset, nbytes)`。

下载不可用时，可使用该固定公开 checkout 的文件，入口仍检查完整 blob：

```bash
python3 check_reader_chunks.py --source-file /path/to/public-checkout/torchtitan/rl/transport/_double_buffered_reader.py
```

本次检查完成的是 **CPU 上的公开计划逻辑执行和源码阅读**，没有执行 tensor copy、CUDA event、RDMA 或 GPU benchmark。既有 v0.4.0 smoke recipe、native-cap 设计和前一篇 delta 检查保留各自版本；不能仅凭这次 full-sync `gpu_fetch` 接线，就认定 delta + `gpu_fetch` 也已经验证。下一步将 buffer 复用和失败后的资源生命周期作为独立检查，再衔接 delta 的 read/load/write-back 顺序。
