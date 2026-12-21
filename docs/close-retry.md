---
title: 权重传输关闭失败后，内存还注册着吗？
---

# 权重传输关闭失败后，内存还注册着吗？

[手册目录](index.md) · [读取超时与迟到写入](prefetch-drain.md) · [共享预取存储](cpu-prefetch-storage.md)

生成器退出时，`close_async()` 抛出了异常。此时该重试关闭，还是查看传输本身的错误？先看**报错时是否仍有未完成的工作**，再看**后端是否已经执行清理**。只凭一条异常日志无法判断内存是否已注销。

本文沿用 TorchTitan `65e6abf2` 的 [模型权重传输入口](https://github.com/pytorch/torchtitan/blob/65e6abf25f0bd89a66edd34373e7676fa36a3d0c/torchtitan/rl/transport/model_state_dict.py#L700-L718)，单独核对 PyTorch `ad511670` 的两种后端。该 TorchTitan 版本[默认采用 NIXL，也支持 Mooncake](https://github.com/pytorch/torchtitan/blob/65e6abf25f0bd89a66edd34373e7676fa36a3d0c/torchtitan/rl/transport/model_state_dict.py#L424-L426)。以下结果来自抽取的 Python 方法和模拟驱动。

## 先区分三条退出路径

每个用例从一个工作项和一条普通内存注册开始。表中数字表示模拟驱动累计收到的注销调用次数。

| 条件 | 首次关闭返回时 | 后续观察 |
| --- | --- | --- |
| 等待超时，工作仍在进行 | 0 次，注册仍有效，新的 `bind()` 被拒绝 | 重试关闭，放行工作后累计 1 次 |
| 在等待工作时取消关闭协程 | 0 次，注册仍有效，新的 `bind()` 被拒绝 | 重试关闭，放行工作后累计 1 次 |
| 已进入关闭等待，随后工作以错误结束 | 1 次，传输已关闭，调用方收到原错误 | 再次关闭仍为 1 次 |

两种后端在这三组条件下得到相同结果。前两组的第二次关闭在旧工作完成前启动，断言它仍在等待，再完成 Future。所有用例最后都额外调用一次关闭，检查是否重复注销。

第三组的时间顺序很重要。关闭先取得未完成工作的快照，实验再让其中的工作失败。此时没有剩余工作，关闭逻辑会保存错误、清理资源，再把错误抛给调用方。如果工作在取得快照前就已移除，这个例子不能预测关闭会报告什么。

- [NIXL 的关闭路径](https://github.com/pytorch/pytorch/blob/ad511670b9051df70b7dd189d289aecb834ac669/torch/distributed/_transport/nixl/_transport.py#L1243-L1298) 在异步锁内取得快照，等待后重新取得锁，清理注册等资源。
- [Mooncake 的关闭路径](https://github.com/pytorch/pytorch/blob/ad511670b9051df70b7dd189d289aecb834ac669/torch/distributed/_transport/mooncake/_transport.py#L903-L1001) 通过工作线程获取快照和执行清理。快照还包括发送中的通知。本例只放入一个传输工作项。
- 两者都调用 [wait_all](https://github.com/pytorch/pytorch/blob/ad511670b9051df70b7dd189d289aecb834ac669/torch/distributed/_transport/_work.py#L233-L273)。在等待阶段被取消，或捕获异常时还有未完成的工作，都会在进入清理之前抛出异常。这里没有测试原生清理执行期间的取消。

## Mooncake 的保留分支

第七个用例有意把模拟注册的 `pinned` 标记设置为真，再让工作以错误结束。此时关闭逻辑将注册从活跃表移除，把引擎和注册对象一起放入保留列表。观察到的计数是 **活跃 0，保留 1，注销调用 0**。即使传输对象已经关闭，也不能从活跃表为空推出底层内存已经释放。

这个标记来自 [Mooncake 轮询错误处理](https://github.com/pytorch/pytorch/blob/ad511670b9051df70b7dd189d289aecb834ac669/torch/distributed/_transport/mooncake/_transport.py#L737-L759) 对潜在未结束访问的保护。它和 [TorchTitan 的 CPU 锁页分配](https://github.com/pytorch/torchtitan/blob/65e6abf25f0bd89a66edd34373e7676fa36a3d0c/torchtitan/rl/transport/model_state_dict.py#L131-L148) 分属不同层次。实验直接注入标记，执行[保留分支](https://github.com/pytorch/pytorch/blob/ad511670b9051df70b7dd189d289aecb834ac669/torch/distributed/_transport/mooncake/_transport.py#L969-L1001)，没有复现硬件状态码或真实锁页行为。

## 复现与检查

在项目根目录运行 [check_close_retry.py](https://github.com/shooterli/torchtitan-rl-lab/blob/main/check_close_retry.py)。

```sh
uv run --no-project --python 3.11 --with torch==2.8.0 --with numpy==2.2.6 python check_close_retry.py
```

脚本默认下载四份固定版本的公开文件，核对 Git blob 后用 AST 提取方法。离线时在命令末尾追加下列四项，两个同名文件分别来自各自的后端目录。

| 参数 | 对应源文件 |
| --- | --- |
| `--source-file` | TorchTitan 的 `torchtitan/rl/transport/model_state_dict.py` |
| `--work-file` | PyTorch 的 `torch/distributed/_transport/_work.py` |
| `--nixl-file` | PyTorch 的 `torch/distributed/_transport/nixl/_transport.py` |
| `--mooncake-file` | PyTorch 的 `torch/distributed/_transport/mooncake/_transport.py` |

运行一次应输出七行。两种后端各有三行 `unregister calls=1, retained=0`，最后一行是 `mooncake pinned: closed, unregister calls=0, retained=1`。脚本用零秒预算触发第一次关闭超时，其余关闭设置 5 秒作为测试保护。这些数字是故障注入参数，与读取的字节预算无关。

本地使用 Python 3.11 和 PyTorch 2.8.0 的 CPU Future，执行抽取的等待、锁、关闭和清理逻辑。调试模式下重复 20 轮，共 140 个用例，未遗留 asyncio 任务。工作完成、注册记录和驱动接口由测试控制。没有加载原生 NIXL 或 Mooncake，也没有测量 GPU、网络时延或显存释放。

排错时分别记录首次关闭异常、快照中工作是否已结束、重试结果和实际注销记录。对端访问需要在外部协调停止。即使本地清理成功，读取超时后的权重内容依然未定义，上述 TorchTitan 版本要求重启作业。下一篇用[双进程 Gloo 实验](policy-version-load.md)检查加载失败时生成器的策略版本和权重内容。
