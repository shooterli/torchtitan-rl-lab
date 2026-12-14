---
title: 固定 native cap 与 KV 页规则的双组实验设计
---

# 固定 native cap 与 KV 页规则的双组实验设计

[手册目录](index.md) · [原生 cap 接口](native-generator-cap.md) · [KV 页规则](kv-page-rule.md)

问题是：改变 rollout target 后，时间和策略年龄的变化，究竟来自调度，还是同时变化的生成器容量？这一页把下一次对照写成可检查的实验清单。当前状态为 **design_only**：清单可以在 CPU 上检查一致性，尚未构成可启动的新版本 recipe，也没有 GPU 测量。

## 先固定共同版本

新设计统一使用 TorchTitan `cdc707a8032d7aea46b50123c5b7e29fdadc17f1`。GitHub compare API 核对：相对原生 cap 合并提交 `21cc274d9a96fc36fe1c6e6688965bab30dad83d`，该版本 `ahead_by=1`、`behind_by=0`，因此同时包含 cap 接口和后续 KV 页规则。不是用两个日期推断代码兼容。 [版本关系](https://github.com/pytorch/torchtitan/compare/21cc274d9a96fc36fe1c6e6688965bab30dad83d...cdc707a8032d7aea46b50123c5b7e29fdadc17f1)

仓库原有 `smoke_recipe.py` 和本地补丁仍针对 v0.4.0。不能拿 v0.4.0 的同步结果与新提交的异步结果直接做调度对照；升级带来的其他变化也会进入差值。现有 recipe 不因新增这份清单而自动兼容新版本。

## 两组只改变 rollout target

清单文件为 [experiments/native_cap_page_plan.json](https://github.com/shooterli/torchtitan-rl-lab/blob/main/experiments/native_cap_page_plan.json)。以下值是拟定的共同条件，不是已观测的运行配置。

| 条件 | sync | overlap |
| --- | --- | --- |
| `target_offpolicy_steps` | 0 | 1 |
| 原生 `generator.max_num_seqs` | 128 | 128 |
| `max_num_batched_tokens` | 2048 | 2048 |
| 生成引擎 | vLLM | vLLM |
| 拟选 attention 条件 | FA4、capability (10,0)、非 batch-invariant | 相同 |
| 选择器预期每页 token 数 | 128 | 128 |
| 拟用模型 / 任务 | Qwen/Qwen3-0.6B / alphabet_sort | 相同 |

模型、tokenizer 和数据的精确 revision 尚未锁定。这里没有认定上述模型、引擎、kernel、设备和训练配置已经可共同启动。cap=128 在 B=2048 对应的合法范围 `[32,2048]` 内；预期 page=128 来自已核对的 FA4、major=10、非 batch-invariant 分支。前者是配置解析检查，后者是规则分支检查，两者都不是实际引擎启动结果。 [原生解析方法](https://github.com/pytorch/torchtitan/blob/cdc707a8032d7aea46b50123c5b7e29fdadc17f1/torchtitan/rl/generator/generator.py) · [页选择器](https://github.com/pytorch/torchtitan/blob/cdc707a8032d7aea46b50123c5b7e29fdadc17f1/torchtitan/rl/generator/attention/attention.py)

JSON 的 `generator_max_num_seqs` 是本清单的标签；`generator_cap_field` 指定它将来应映射到的原生字段 `generator.max_num_seqs`，不是旧 Controller 补丁字段。`flash_impl`、`planned_device_capability` 等也属于设计记录，不能把整个 JSON 直接传给 TorchTitan 当配置。

## 在 CPU 上检查哪些错误

在仓库根目录运行，无需下载模型或安装 Torch：

```bash
python3 validate_native_cap_plan.py
python3 -m unittest test_native_cap_plan -v
```

校验器接受当前未完成清单，并输出七项待补证据；`PASS` 仅表示设计约束一致。检查覆盖共同版本、cap 范围、特定页规则假设和 target 0/1，同时禁止单独给某一组增加版本、cap 或页大小覆盖。

例如，将 overlap 组 cap 改为 64，会混入容量变量；该组增加 `generator_max_num_seqs` 会被拒绝。将共同 cap 改为 33 则仍满足解析范围，两组仍共用该值，检查可以通过，但这并不证明 33 有性能优势。将预期页大小改成 16 也会被拒绝：若研究 batch-invariant 模式，需建立另一份对应假设的实验，而不是改一格数字沿用当前解释。

四个测试方法覆盖有效草案、组内覆盖、cap 边界与页假设、错误版本和未经验证的 ready/实测声明。这个校验器只面向当前草案；不能靠填满空项让它认证硬件兼容或实验完成。

本次还通过 GitHub Contents API 下载共同固定版本的两个公开源文件，核对 Git blob 哈希后，分别用仓库中 `check_generator_cap.py --source-file` 和 `check_kv_page_rule.py --source-file` 执行隔离检查：cap 的 13 个接受/拒绝案例和页选择器的 14 个注入案例均通过。这是在新共同版本上重新核对方法行为，没有导入 TorchTitan、启动生成引擎或查询真实设备。默认不带 `--source-file` 的 cap 脚本仍下载它原先固定的 `21cc274d`，需区分两种检查入口。

## 启动之前还缺什么

| 清单中保留为 null 的证据 | 必须回答的问题 |
| --- | --- |
| `model_and_tokenizer_revision` | 两组是否使用同一权重与 tokenizer 快照？ |
| `dataset_and_seed_manifest` | 样本、顺序、seed 和生成限制是否一致？ |
| `compatible_recipe_and_batch_settings` | 新版 recipe、batch、验证频率、capture 设置等能否正确组合，且两组一致？ |
| `hardware_topology_and_placement` | 实际 GPU、capability、互连和 trainer/generator 放置是什么？ |
| `environment_lock` | Torch、引擎、attention kernel 等依赖是否匹配固定源码？ |
| `resolved_configs_and_startup_logs` | 引擎最终采用的 cap、backend 和 page/block size 是否符合预期？ |
| `gpu_measurements` | 相同稳态窗口的时间、生成吞吐、策略年龄和 reward 检查结果是什么？ |

前六项用于建立并核对可运行对照，最后一项留待真实运行后填写。即使两组 cap 都是 128，实际在途 sequence 数仍可能受 KV 容量和请求长度限制。需结合解析配置与启动日志判定，不能把“cap 一样”当作所有生成条件相同。

下一步先在独立新版 recipe 中补齐模型/数据快照、batch 和环境，再核对启动配置；保留旧版实验可复现。当前结果是**版本关系核对、实验设计和本地清单检查**，没有执行训练、测量 GPU 吞吐或验证 FA4 硬件兼容性。
