---
title: KV 页大小与引擎对照的隐藏变量
---

# KV 页大小与引擎对照的隐藏变量

[手册目录](index.md) · [固定生成器并发上限](native-generator-cap.md) · [吞吐对照](throughput.md)

两次实验使用相同 sequence cap，并不代表生成器配置已经可比。KV 页大小还会影响可选 attention kernel、页尾浪费和前缀重用边界。TorchTitan #6693 把页选择规则提取为 vLLM/SGLang 共用函数；本文核对合并提交 `cdc707a8`，不将其套用到原 v0.4.0 基线。 [官方改动](https://github.com/pytorch/torchtitan/pull/6693)

## 返回 None 不等于一 token 一页

| 输入条件 | `kv_page_size` 普通模式 | batch-invariant 模式 |
| --- | --- | --- |
| FA4，device capability 的 major 为 10 | 128 | 16 |
| FA4，major 为 12 | None | None |
| FA3 | None | 16 |
| 未选中 FA3/FA4，即传入 None | None | None |

实现对 FA4 使用 `major == 10` 判断，已注入检查 `(10,0)`、`(10,3)` 等分支。这个方法接收已选定的 backend，不负责证明某个平台支持该 backend；伪造输入只能测试选择逻辑，不能作为硬件兼容证明。 [共享选择器](https://github.com/pytorch/torchtitan/blob/cdc707a8032d7aea46b50123c5b7e29fdadc17f1/torchtitan/rl/generator/attention/attention.py)

None 表示把决定留给调用方。SGLang 用 `kv_page_size(...) or 1`，因此未命中的情形仍采用 1。vLLM wrapper 在 FlashAttention 实现选择器返回 None 时要求 `MultipleOf(256)`，其他返回 None 的情形再走它自己的默认逻辑。共用函数并不意味着所有 backend 和模式最终都用同样大小的页。 [SGLang 参数构造](https://github.com/pytorch/torchtitan/blob/cdc707a8032d7aea46b50123c5b7e29fdadc17f1/torchtitan/rl/generator/sglang/engine.py) · [vLLM wrapper](https://github.com/pytorch/torchtitan/blob/cdc707a8032d7aea46b50123c5b7e29fdadc17f1/torchtitan/rl/generator/vllm/attention/attention.py)

## 页大小是性能与数值路径的一部分

上游说明，FA4 在 SM100/SM103 上的 SwapAB decode 路径需要页大小为 128 的倍数；普通模式采用 128，batch-invariant 模式则选 16 以控制 decode/prefill 的归约路径。较小页不能直接被理解为“只省内存，计算不变”。本项目没有执行这些 kernel，也没有复现上游硬件性能或 bitwise parity 结果。 [规则背景与上游验证边界](https://github.com/pytorch/torchtitan/pull/6693)

对照运行应同时记录 upstream SHA、引擎版本、实际 FlashAttention 实现、device capability、batch-invariant 开关、最终 page/block size、sequence cap 和 capture 设置。尤其不能把普通模式和 batch-invariant 模式的性能差异全部归因于 rollout 调度。

## 两个可复算的边界案例

假设只计算完整 KV 页容量，不考虑共享前缀、额外块和模型其他状态。长度为 129 token 的一条序列，页大小为 P 时，容量为 `ceil(129 / P) × P`。

| 每页 token 数 | 分配的 token 槽位 | 页尾未使用槽位 |
| --- | --- | --- |
| 1 | 129 | 0 |
| 16 | 144 | 15 |
| 128 | 256 | 127 |

这只是分配粒度算例，不等于完整 KV 内存或真实显存峰值。上游的 SGLang 参数还设置 `mamba_track_interval = max(64, page_size)`。假设状态只在完整 snapshot 间隔保存，前一轮长度为 255 时：间隔 64 的最后边界为 192，尾部需重算 63；间隔 128 的边界为 128，尾部为 127。该线性 attention 状态边界需要与普通 KV 页尾浪费分开记录。

## 隔离检查公开选择器

```bash
python3 check_kv_page_rule.py
```

脚本只提取固定版本的 `kv_page_size`，注入 capability 返回值，检查 14 个 backend、capability 与模式组合。没有导入 Torch、vLLM 或 SGLang。若 raw GitHub 下载不可用，可用 `--source-file` 指定固定公开 checkout 的 `torchtitan/rl/generator/attention/attention.py`。

本次通过 GitHub Contents API 获取同一提交并核对 blob 哈希后执行本地文件入口；页容量和 snapshot 算例也已复算。完整引擎启动、真实页分配、attention 数值与 GPU 吞吐仍待验证。
