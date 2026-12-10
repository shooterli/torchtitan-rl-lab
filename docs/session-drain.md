---
title: Agent 超时后，routing session 何时能释放
---

# Agent 超时后，routing session 何时能释放

[手册目录](index.md) · [共享事件与生命周期](shared-dependencies.md) · [权重拉取失败](pull-failure.md)

Agent 已经停止等待回复，生成器是否也停止了？TorchTitan #6601 修复了 Verifiers rollout 的会话释放顺序：先拒绝该 session 的后续调用，再等已在进行的 model call 返回，最后释放 routing session。本页核对合并提交 `6c3fecae`，适用于该提交的 Verifiers 路径，不是项目固定 v0.4.0 的通用行为。 [官方修复](https://github.com/pytorch/torchtitan/pull/6601)

## 三种结束时刻

Agent 的 deadline、生成请求结束、routing session 释放是不同事件。客户端停止等待时，请求处理和生成工作仍可能继续。如果 worker 先释放 session，迟到的请求又使用同一个 routing session，就可能重新固定路由，却没有下一次 release 与之配对。

这个修复把资源释放依赖于实际调用结束。等待可能包含排队和生成，因而 rollout worker 的槽位会持有更久；资源生命周期正确，不等于 rollout 总耗时必然下降。 [上游问题与取舍说明](https://github.com/pytorch/torchtitan/pull/6601)

## 公开实现中的顺序

| 位置 | 该版本的行为 |
| --- | --- |
| 请求 handler | 在 await 前，把 `generate_fn` task 加入该 session 的在途集合，结束回调移除它 |
| `end_session` 入口 | 移除 session 的路由输入状态与计数，取出已有 metadata 和在途集合 |
| `end_session` 等待 | 集合非空时 `await asyncio.wait(calls)`，等待全部调用结束，再返回先前取出的 metadata |
| Rollout worker 的 finally | 先 gather 所有 session 的 `end_session`，再 gather routing release |

`asyncio.wait` 的作用是等调用完成，不会向远端生成器发起 abort，也不能据此推断所有调用成功。该版本仍把迟到调用的 metadata 丢弃；等待不是把 agent 不再使用的 token 重新加入训练样本。 [GenerationServer](https://github.com/pytorch/torchtitan/blob/6c3fecaeaab2bc93feea02b83685ff8f015add72/torchtitan/rl/examples/verifiers/generation_server.py) · [worker 的 finally](https://github.com/pytorch/torchtitan/blob/6c3fecaeaab2bc93feea02b83685ff8f015add72/torchtitan/rl/examples/verifiers/rollouter.py)

## 手算一个等待区间

以下为假设时刻，不是 GPU 测量：agent 在时刻 10 超时，grading 等工作后，worker 在时刻 12 开始 `end_session`。两个仍在进行的请求分别在时刻 14 和 18 返回。

| 时刻 | 会话状态 |
| --- | --- |
| 12 | 移除接纳新调用所用的状态，开始等已有两次调用 |
| 14 | 第一条结束，第二条仍在运行，尚不能 release |
| 18 | 两条均结束，`end_session` 可以返回，worker 随后 release |

本例的 drain 等待为 `max(14, 18) − 12 = 6`，不是两条剩余时间 `2 + 6 = 8` 的和。真正运行时还要看排队、权重加载等是否阻塞生成，不能把 agent deadline 当作资源已经释放的时间。

## 隔离执行检查

```bash
PYTHONASYNCIODEBUG=1 python3 -W error check_session_drain.py
```

脚本下载固定提交，单独执行公开 `end_session` 方法，用两个受 `asyncio.Event` 控制的内存 task 验证：空会话直接返回 metadata；缺失会话返回 None；开始 drain 后状态立即移除；只结束一条调用时仍在等；两条均结束后才返回原 metadata。脚本用 finally 回收 task，检查期间没有启动 HTTP server、Verifiers、真实 routing release 或 GPU 生成。

这个检查覆盖方法的等待边界，完整请求注册、断线、worker finally、失败调用和 shutdown 仍由更广的集成验证负责。 [上游测试](https://github.com/pytorch/torchtitan/blob/6c3fecaeaab2bc93feea02b83685ff8f015add72/tests/rl/unit_tests/cpu/test_verifiers.py)

这也给 CPU 依赖模型一个具体约束：资源释放节点应依赖实际在途调用完成，而非客户端停止等待。当前方法检查未把该约束接入完整 rollout 模型；下一步仍需明确计算、发布、生成各阶段的资源归属和生命周期。
