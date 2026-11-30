---
title: 后台清理 checkpoint 的步数边界
---

# 后台清理 checkpoint 的步数边界

[手册目录](index.md) · [保存运行配置](run-records.md)

恢复训练后，目录里可能同时存在较早的有效 checkpoint、当前保存目录，以及旧任务遗留的更大步数目录。此时 `keep_latest_k=2` 应该保留哪两份？后台清理如果提前对未来会重用的路径排队删除，会发生什么？TorchTitan #6373 调整了这条边界，本文核对其合并提交 `076f2e88` 和直接父提交 `1a2d68e8`。 [官方修复](https://github.com/pytorch/torchtitan/pull/6373)

## 删除入队与实际执行是两件事

修复前只跳过当前 `saving_step` 的目录。较大步数的临时目录会被当作遗留项排队删除；较大步数的有效 checkpoint 还可能占用保留名额。

例如当前保存第 3 步，目录里已有旧任务留下的 `tmp_step-6`。若删除任务较慢，训练推进到第 6 步并重用这个路径时，旧删除仍可能作用于新写入的内容。目录名相同不代表内容仍属于原来的保存操作。这个时序来自上游问题说明，本项目没有执行真实存储上的删除竞争。 [问题与修复背景](https://github.com/pytorch/torchtitan/pull/6373)

新代码先解析步数，再跳过 `step >= saving_step` 的所有发布目录和 staging 目录。只有严格早于当前保存步的条目，才进入后续有效性检查、保留计数或遗留项清理。 [固定版本的清理方法](https://github.com/pytorch/torchtitan/blob/076f2e88b243b819be6cecfee212807b5605ab2c/torchtitan/components/checkpointer/base.py)

## 用两组目录核对选择结果

本项目的 `check_checkpoint_retention.py` 下载两个固定提交的公开 `base.py`，提取 `_parse_step` 和 `_purge_stale_checkpoints`。它给方法注入目录列表、有效性判断和内存队列，检查哪些名字会入队；不导入 TorchTitan，不访问真实 checkpoint，不启动清理线程。

两组案例都使用 `saving_step=3`、`keep_latest_k=2`，并假设允许清理、没有额外豁免步数。

| 案例 | 输入目录与有效性 | 修复前入队 | 修复后入队 |
| --- | --- | --- | --- |
| 保留计数 | `step-1`、`step-2`、`step-4` 有效；`step-3`、`step-5` 不完整 | `step-1`、`step-2`、`step-5` | `step-1` |
| 临时目录 | `tmp_step-02`、`tmp_step-2`、`tmp_step-3`、`tmp_step-6`，前缀为 `tmp_` | `tmp_step-2`、`tmp_step-6` | `tmp_step-2` |

第一组中，保留策略先为即将完成的保存预留一个名额，历史有效项只保留 `keep_latest_k − 1 = 1` 个。旧逻辑把未来的 `step-4` 算入历史队列，挤掉了 `step-2`。新逻辑只在 `step-1`、`step-2` 中保留较新的 `step-2`。`step-4` 和 `step-5` 此时都不参与计数或清理。因此在这类目录布局下，`keep_latest_k` 并不保证整个文件夹立刻只剩 K 个子目录。

第二组中，`tmp_step-02` 不符合规范的步数名称，两个版本都忽略它。`tmp_step-3` 是当前保存路径，两个版本也都跳过；新修复另外保护未来的 `tmp_step-6`。 [上游保留计数测试](https://github.com/pytorch/torchtitan/blob/076f2e88b243b819be6cecfee212807b5605ab2c/tests/unit_tests/cpu/components/checkpointer/test_checkpoint.py) · [上游 staging 边界测试](https://github.com/pytorch/torchtitan/blob/076f2e88b243b819be6cecfee212807b5605ab2c/tests/unit_tests/cpu/components/checkpointer/test_torch_checkpointing.py)

## 运行这个隔离检查

在本项目根目录执行，需要 Python 3.9+ 和网络访问 GitHub 的公开源码。

```bash
python3 check_checkpoint_retention.py
```

预期输出：

```text
before retention queued: step-1, step-2, step-5
before staging   queued: tmp_step-2, tmp_step-6
fixed  retention queued: step-1
fixed  staging   queued: tmp_step-2
PASS: two fixtures at both revisions; no storage writes or deletes.
```

脚本直接执行这两个公开方法的函数体，存储和 checkpoint 有效性由夹具提供。四个结果均已本地核对；完整管理器、分布式 collective、保存提交、后台线程与远端存储行为没有在本项目中运行。修复清理候选范围，也不能据此推断中断后的目标路径覆盖、原子提交或恢复加载已经全部正确。

对于当前 rollout 对照实验，应把恢复来源、保存步数、保存间隔与保留策略一起记入运行记录。跟随主分支时需要保留准确提交号；本页的修复结论对应 `076f2e88`，不能直接套用到项目原先固定的 v0.4.0。后续仍将把 push/pull 事件接回 rollout 槽位模型，单独核对同步等待与新版本可见时刻。
