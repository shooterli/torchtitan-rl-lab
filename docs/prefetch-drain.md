---
title: 权重读取超时后，谁还在写缓冲区？
---

# 权重读取超时后，谁还在写缓冲区？

[手册目录](index.md) · [CPU 预取与分片还原](cpu-prefetch-storage.md) · [读取预算](weight-read-deadline.md) · [拉取失败的传播](pull-failure.md)

生成器拉取版本 A 的权重时超时了。如果立即把版本 B 写入同一块内存，会发生什么？**版本 A 的迟到写入仍可能覆盖 B。** 上一篇验证了视图能延长存储的寿命，这一篇检查另一件事，即旧操作何时停止写入。

## 用四个字节复现一次覆盖

实验用一个事件挡住已提交的 CPU 写入，让等待方先超时或被取消。每格只列出四个相同字节中的一个。165 是初始标记 `0xA5` 的十进制值，7 和 9 分别代表旧数据和新数据。

| 时序 | 等待方与模拟后端 | 目标字节 | 模拟注册数 |
| --- | --- | ---: | ---: |
| 1 | 提交写入 7 的任务，暂时挡住它 | 165 | 1 |
| 2 | 读取协程抛出超时或取消异常，底层 Future 仍未完成 | 165 | 1 |
| 3 | 实验故意提前写入 9，随后发起关闭，关闭仍在等待 | 9 | 1 |
| 4 | 放行旧写入，旧任务写回 7 并完成，关闭才返回 | 7 | 0 |

第 3 步是用来暴露错误的反例。两个中断用例都观察到了 9 变回 7。第 4 步模拟后端清空注册列表后，测试仍持有视图，因而可以读回 7。注册数归零只描述模拟后端的状态，不能据此断言物理内存已释放。

## 从两层源码看等待边界

1. **TorchTitan** 固定在 `65e6abf2`。[读取与关闭](https://github.com/pytorch/torchtitan/blob/65e6abf25f0bd89a66edd34373e7676fa36a3d0c/torchtitan/rl/transport/model_state_dict.py#L700-L718) 通过 `read_batch_async` 等待读取，通过 `close_async` 关闭传输。此版本规定超时后预取内容未定义，作业需要重启。不要把迟到的完成信号当成一次成功的权重更新。
2. **PyTorch** 单独固定在 `ad511670`。[批量异步读取](https://github.com/pytorch/pytorch/blob/ad511670b9051df70b7dd189d289aecb834ac669/torch/distributed/_transport/_api.py#L958-L986) 会从总预算里扣掉排队和提交时间，然后等待返回的 Work。[wait_all](https://github.com/pytorch/pytorch/blob/ad511670b9051df70b7dd189d289aecb834ac669/torch/distributed/_transport/_work.py#L189-L273) 为后端 Future 创建本地等待对象。超时或取消会结束本次等待，清理时取消的是尚未完成的本地对象。原来的后端 Future 仍可完成。
3. **关闭也可能失败。** 按 [传输接口约定](https://github.com/pytorch/pytorch/blob/ad511670b9051df70b7dd189d289aecb834ac669/torch/distributed/_transport/_api.py#L279-L313)，调用方应保留缓冲区，等待相关工作结束或成功关闭传输。若关闭本身超时，资源仍被保留，需要重试关闭。此条来自源码阅读，本实验只模拟关闭成功的路径。

还有一种容易混淆的情形。第三个测试直接把两个工作项交给 `wait_all`，第一个已经失败，第二个尚未完成。没有超时或取消时，等待方会等到第二个结束，才报告第一个错误。这是等待多个工作项的独立对照，单次批量读取在上述 PyTorch 实现中交给 `wait_all` 的是一个批次工作项。

## 运行与核对

在仓库根目录执行 [检查脚本](https://github.com/shooterli/torchtitan-rl-lab/blob/main/check_prefetch_drain.py)。它会下载两个固定版本的公开文件，校验 Git blob 后提取所需函数。离线运行可追加 `--source-file /path/to/model_state_dict.py --work-file /path/to/_work.py`。

```sh
uv run --no-project --python 3.11 --with torch==2.8.0 --with numpy==2.2.6 python check_prefetch_drain.py
```

```text
timeout: pending after interruption, 9 -> 7, close waited for writer
cancel: pending after interruption, 9 -> 7, close waited for writer
error: wait_all reported failure after the other work finished
```

- **预算核对**。测试设最低速率为 100 B/s，4 B 的计划得到 60 + 4 / 100 = 60.04 秒。脚本断言 TorchTitan 传入这个值，再由模拟后端把第一次等待预算压到零来触发超时。取消用例等到已取得后端 Future 后才取消读取协程。两者都用事件控制先后顺序。
- **实际执行**。Python 3.11 和 PyTorch 2.8.0 提供真实的 CPU 张量和 Future。执行的是上述两个固定版本中抽取的读取、关闭和等待逻辑。三个用例在 asyncio 调试模式下重复 50 轮，每轮结束均无遗留任务。
- **模拟边界**。数据写入、注册列表和关闭时再次等待由本地后端实现。未运行完整训练环境、RDMA、CUDA 或任何真实网络故障测试。两份源码独立选取，未验证整套版本兼容性。

排查时分别记录读取报错、最后一次传输完成、关闭成功三个时刻。如果只有第一个时间戳，不能据此计算缓冲区的可复用时间。下一篇通过[关闭超时和重试实验](close-retry.md)检查 NIXL 与 Mooncake 何时注销内存。
