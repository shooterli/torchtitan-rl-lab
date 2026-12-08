---
title: 权重读取批处理的调用边界
---

# 权重读取批处理的调用边界

[手册目录](index.md) · [权重读取的超时预算](weight-read-deadline.md) · [共享速率模型](shared-rate.md)

同样的字节范围计划，逐条提交和一次提交全部范围，可能有不同的启动开销。TorchTitan #6393 把每个生成器 rank 的非空读取计划交给一次 `read_batch_async`。本文以合并提交 `f02b24fc` 为准，重点核对调用次数、deadline 和兼容条件；这不是项目固定 v0.4.0 的行为。 [官方改动](https://github.com/pytorch/torchtitan/pull/6393)

## 最终代码的三个边界

| 读取计划 | 该版本 `read()` 的行为 |
| --- | --- |
| `_reads is None` | 断言失败，要求先执行连接建计划 |
| 空列表 | 直接返回，不调用 transport |
| 单条或多条范围 | 均调用一次 `read_batch_async(plan, timeout=...)` |

最终实现没有对单条范围保留旧式逐条读取分支，也没有探测旧 transport API 后回退。适用环境需要包含 batch-read API；版本文档要求 PyTorch nightly 2026-12-04 或更新。升级时应把 TorchTitan 提交和 PyTorch transport 能力一起核对。 [固定版本实现](https://github.com/pytorch/torchtitan/blob/f02b24fcae85b82e2f7caa6fc418edaec3ccfb5b/torchtitan/rl/transport/model_state_dict.py#L491-L502) · [环境与生命周期说明](https://github.com/pytorch/torchtitan/blob/f02b24fcae85b82e2f7caa6fc418edaec3ccfb5b/torchtitan/rl/transport/MODEL_STATE_DICT_TRANSPORT.md)

一次 API 调用也不代表网络上只有一个请求。该版本文档说明，NIXL 按 trainer、local memory type 与 remote memory type 对范围分组；同一计划可以含多个分组。因此比较时至少记录总范围数、总字节数和兼容分组数。

## 原计划与超时预算继续传递

批处理改变提交方式，不改变这段方法已经持有的范围计划。它把 `_read_timeout_s` 原样作为 `timeout` 传入；该预算此前按本 rank 读取量计算，为 `60 秒 + 字节数 / min_read_bytes_per_s`。例如十进制 20 GB、100 MB/s，仍是 `60 + 200 = 260` 秒，不能用调用次数从多次变一次来缩小这个字节预算。 [连接时的预算计算与读取](https://github.com/pytorch/torchtitan/blob/f02b24fcae85b82e2f7caa6fc418edaec3ccfb5b/torchtitan/rl/transport/model_state_dict.py#L480-L502)

超时或取消之后，读取仍可能在进行；上游生命周期说明仍要求重启作业。批量提交没有自动解决缓冲区在失败后的复用问题。

## 一个独立的启动开销算例

假设 8 个兼容范围，每个 2 MB，总量为十进制 16 MB；有效带宽为 1 GB/s，数据传输部分为 16 毫秒。另假设单次提交开销 0.1 毫秒，逐条调用的开销串行累加，而一次 batch 提交只付一次。

| 假设模型 | 提交开销 | 数据时间 | 合计 |
| --- | --- | --- | --- |
| 逐条提交 | `8 × 0.1 = 0.8 ms` | 16 ms | 16.8 ms |
| 单次批量提交 | 0.1 ms | 16 ms | 16.1 ms |

差值为 0.7 毫秒，字节量和带宽假设都没有变化。它只说明固定提交成本可能怎样进入模型，未模拟真实异步发起、后端分组开销或请求竞争。不能把这个数值当成 TorchTitan 或 NIXL 的实测收益，也不能单凭 API 调用次数推算网络请求数。

## 隔离执行公开方法

```bash
python3 check_batched_weight_read.py
```

脚本下载固定提交的公开源文件，仅提取 `read()` 方法，用内存中的 async transport 执行五组检查：未连接、空计划、单条、多条、后端异常。非空情况下检查列表对象原样传递、260 秒 timeout 不变，后端异常也按原对象传播。它不导入 TorchTitan，不复制 tensor，不启动 RDMA，也没有验证 NIXL 的实际分组或数据正确性。 [上游更完整的 transport 测试](https://github.com/pytorch/torchtitan/blob/f02b24fcae85b82e2f7caa6fc418edaec3ccfb5b/tests/rl/unit_tests/cpu/transport/test_model_state_dict.py)

本页已核对最终公开实现，运行五组隔离检查，并复算超时与开销算例。当前共享速率模型只有工作量和容量，尚未区分固定提交成本；后续接入依赖调度时，应把 API 发起、资源服务与完成事件分开记录，再考察真实硬件校准。
