---
title: CPU 权重预取中的共享内存与分片还原
---

# CPU 权重预取中的共享内存与分片还原

[手册目录](index.md) · [跨布局的权重传输](weight-transport.md) · [gpu_fetch 的有界分块](gpu-fetch-chunks.md)

生成器预取三份权重，为什么只注册一次内存，却仍要处理四段数据？本文用一个 2 × 4 的矩阵，跟踪权重从训练器分片到生成器还原的过程。对应 TorchTitan [PR #6535](https://github.com/pytorch/torchtitan/pull/6535) 合并提交 `65e6abf2` 的 `cpu_prefetch` 路径。这里的共享指多个张量视图共用一块底层存储，范围是一个生成器 rank。

## 一块 64 字节的存储，每轮只读 43 字节

按表中顺序传入三个张量。`prefetch_buffers` 按每个本地张量的字节数向上取整到 16 的倍数，累加得到总容量，再用原来的类型和形状创建视图。下表区间均含左端、不含右端。[分配和视图构造](https://github.com/pytorch/torchtitan/blob/65e6abf25f0bd89a66edd34373e7676fa36a3d0c/torchtitan/rl/transport/model_state_dict.py#L155-L181)

| 键 | 类型与形状 | 有效字节区间 | 末尾填充 |
| --- | --- | --- | --- |
| bias | int16，3 | [0, 6) | 10 B |
| weight | float32，2 × 4 | [16, 48) | 0 B |
| tail | uint8，5 | [48, 53) | 11 B |

总容量为 16 + 32 + 16 = 64 B。将矩阵分给两个来源，每个来源提供 16 B。连接时，`connect_generator` 为非空读取计划注册整块存储一次。它把每段在张量内的偏移加到张量起点相对存储的偏移上。例如第二段矩阵的目标起点是 16 + 16 = 32 B，该段在第二个来源中的起点可以是 0 B。[注册与偏移计算](https://github.com/pytorch/torchtitan/blob/65e6abf25f0bd89a66edd34373e7676fa36a3d0c/torchtitan/rl/transport/model_state_dict.py#L576-L615)

每轮批量读取包含四段，合计 6 + 16 + 16 + 5 = 43 B。测试把最低读取速率设为 100 B/s，传给后端的超时参数为 60 + 43 / 100 = 60.43 秒。这里用的是有效载荷，21 B 填充始终保持初始值 `0xA5`。超时参数只规定等待预算，实际耗时需要另测。[读取与超时](https://github.com/pytorch/torchtitan/blob/65e6abf25f0bd89a66edd34373e7676fa36a3d0c/torchtitan/rl/transport/model_state_dict.py#L700-L715)

## 为什么读完还要还原矩阵

第一轮的目标矩阵上行为 0、1、2、3，下行为 4、5、6、7。测试特意把第二个来源先交给计划器，检查它能否根据分片坐标恢复顺序。[读取计划](https://github.com/pytorch/torchtitan/blob/65e6abf25f0bd89a66edd34373e7676fa36a3d0c/torchtitan/rl/transport/model_state_dict.py#L321-L401)

| 来源各提供什么 | 读取完成后按内存顺序看到的值 | 写入目标矩阵 |
| --- | --- | --- |
| 一整行 | 0 1 2 3 4 5 6 7 | 直接复制 |
| 相邻两列 | 0 1 4 5 2 3 6 7 | 分别写入左、右两列 |

按列切分时，左半块连续保存了两行的前两项。如果直接按每四项一行解释，第一行就会变成 0、1、4、5。计划器把该键标为 packed，`_copy_staged_` 根据各块的目标切片写回。第二轮将所有值加 10，复用同一份读取计划，逐字节检查三份目标张量，从而排除读到上一轮旧值的情况。[分片视图和写回](https://github.com/pytorch/torchtitan/blob/65e6abf25f0bd89a66edd34373e7676fa36a3d0c/torchtitan/rl/transport/model_state_dict.py#L184-L232)

## 最后一个视图还在，存储就要保留

在 CUDA 分支中，解除页锁定的回调挂在 `untyped_storage()` 上。原始张量对象可能比它派生出的视图更早销毁。[锁页与释放](https://github.com/pytorch/torchtitan/blob/65e6abf25f0bd89a66edd34373e7676fa36a3d0c/torchtitan/rl/transport/model_state_dict.py#L131-L148)

在独立的 CPU 用例里，我们给张量和存储分别挂上记录事件的回调。丢弃原始张量和其余视图后，只有张量回调触发，最后一个视图仍可写入并读回两个 7。删除最后一个视图后，存储回调才触发。这个用例排除了传输对象持有的额外引用。

真实传输还要考虑未结束的读取。上游明确说明超时后传输可能仍在进行，缓冲区内容未定义，作业需要重启。`close` 会等待未完成的读取结束。仅凭 Python 对象的生命周期无法推断设备或网络已停止写入。[超时约定和关闭顺序](https://github.com/pytorch/torchtitan/blob/65e6abf25f0bd89a66edd34373e7676fa36a3d0c/torchtitan/rl/transport/model_state_dict.py#L700-L719)

## 在 CPU 上复现

在仓库根目录用 [检查脚本](https://github.com/shooterli/torchtitan-rl-lab/blob/main/check_cpu_prefetch.py) 运行以下命令。

```sh
uv run --no-project --python 3.11 --with torch==2.8.0 --with numpy==2.2.6 python check_cpu_prefetch.py
```

脚本默认下载固定版本的公开源码，核对 Git blob 后通过 AST 提取相关函数和方法。也可在命令末尾追加 `--source-file /path/to/model_state_dict.py` 读取相同版本的本地文件。请保留 Python 断言。

```text
PASS: storage survives the owner tensor until the last CPU view is dropped.
rows: 1 registration, 64 bytes, 2 x 43 bytes, exact
columns: 1 registration, 64 bytes, 2 x 43 bytes, exact
PASS: empty plan and separate-storage rejection. CPU tensors, local transport.
```

两种分片各自建立连接，每种连接两轮共读 86 B。空计划跳过注册和读取，传入分属两块存储的张量会被拒绝。源码版本不符也会在执行前拒绝。

本地使用 PyTorch 2.8.0 的真实 CPU 张量，用普通内存和本地复制替代锁页分配与网络传输。注册次数来自模拟后端的调用记录。没有运行 DTensor、Mooncake 或 GPU，也没有测量初始化提速和训练吞吐。下一篇用可控的延迟写入检查[读取超时后缓冲区何时才能复用](prefetch-drain.md)。
