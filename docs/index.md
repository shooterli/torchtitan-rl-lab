---
title: yuanY · TitanRL 研究笔记
description: 清华大学软件学院，关注 RL、DiT 和分布式训练加速。这里记录我的 TorchTitan 源码阅读和可复现实验。
image: /assets/sakura-night.webp
handbook: true
---

| 阅读顺序 | 读完能回答的问题 |
| --- | --- |
| [Rollout 调度](rollout-scheduling.md) | 生成器和训练器如何共享样本？调大缓冲区为什么可能减少空等？ |
| [策略滞后](policy-lag.md) | 如何从权重版本算出滞后？为什么有时均值不高，个别样本却很旧？ |
| [吞吐测量与对照实验](throughput.md) | 训练 token/s 和生成 token/s 分别测什么？如何只改变调度深度？ |
| [权重同步耗时](weight-sync.md) | 一次权重传输花了多久？训练器实际等了多久？ |
| [跨布局的权重传输](weight-transport.md) | 训练器和生成器的分片方向不同时，在哪里重新拼好权重？ |
| [FLUX 并行配置检查](flux-parallelism.md) | 为什么填了 TP=2，权重仍可能占满单卡？启动前该验证哪些布局？ |
| [保存可复现的运行配置](run-records.md) | 两条相同的启动命令，为什么可能跑出不同配置？该保存哪些证据？ |
| [Activation offload 的带宽与时序](activation-offload.md) | 用 CPU 内存换显存时，为什么 H2D 的先后顺序会影响等待？ |
| [截断奖励与部分得分](truncation-reward.md) | 生成被截断时，如何保留部分得分，又给未完成的回答扣分？ |
| [CPU 调度实验](cpu-scheduling.md) | 实际运行一个慢任务案例，观察缓冲深度、等待与策略年龄怎样一起变化 |
| [缓冲深度与生成并发的对照](cpu-worker-sweep.md) | 缓冲加深的收益有多少来自利用更多生成 worker？ |
| [权重拉取失败为何会卡住训练](pull-failure.md) | 后台任务已经报错，训练器为什么还在等 batch？如何传播异常？ |
| [CPU 实验中的权重同步延迟](cpu-sync-latency.md) | 延迟发布权重与释放槽位后，深缓冲还能减少多少等待？ |
| [权重读取的超时预算](weight-read-deadline.md) | 多大的权重该等多久？多个生成器失败时，什么时候报出哪一个？ |
| [一次在途同步的 CPU 重叠实验](cpu-sync-overlap.md) | 计算提前开始后，等待是否转移到参数更新？槽位够用吗？ |
| [分开 push 和 pull 后的等待](cpu-weight-stages.md) | 同样三秒同步，为何不同阶段会改变优化器的等待与重叠？ |
| [后台清理 checkpoint 的步数边界](checkpoint-retention.md) | 恢复训练后，未来目录为何会挤掉历史 checkpoint 或被误删？ |
| [把分阶段同步接回 rollout 槽位](cpu-rollout-pipeline.md) | 何时释放槽位、何时看到新版本？batch 等待如何与同步等待交织？ |
| [异步日志的采集窗口与输出时刻](async-metrics.md) | 日志晚一步出现，吞吐应按哪个时刻、哪些 token 计算？ |
| [理想重叠的资源可行性检查](trainer-resource.md) | 99 秒的时间线为何可能需要 120 秒资源服务？ |
| [独占训练器资源后的重新调度](exclusive-pipeline.md) | 禁止计算与 push 交叠后，槽位、等待和总时间如何变化？ |
| [DistMuon offload 预取与双槽位](offload-prefetch.md) | 传输与计算怎样衔接？一个 staging buffer 何时才能重用？ |
| [守恒工作量的共享速率模型](shared-rate.md) | 多任务分同一份容量时，完成时刻与服务总量怎样核对？ |
| [权重读取批处理的调用边界](batched-weight-read.md) | 单次 batch 调用改变了什么？范围、字节量与 deadline 如何保留？ |
| [共享完成事件与槽位复用](shared-dependencies.md) | 任务完成时间变化后，后继和同槽位下一组如何被解锁？ |
| [Agent 超时后的 session 释放](session-drain.md) | 客户端已停止等待，为什么 routing session 仍需等 model call 结束？ |
| [上游原生生成器并发上限](native-generator-cap.md) | 如何用正式配置替代新版本中的本地 cap 补丁，并保留可比性？ |
| [KV 页大小与引擎对照](kv-page-rule.md) | 相同 sequence cap 下，页大小、kernel 与前缀边界还有哪些差异？ |
| [native cap 与页规则的实验清单](native-cap-plan.md) | 如何在共同版本上固定生成条件，检查双组设计并保留待补证据？ |
| [Delta pull 的全量回退与读范围](delta-pull-plan.md) | 旧快照何时能用 delta？何时必须读全量，或直接报错？ |
| [gpu_fetch 的有界分块](gpu-fetch-chunks.md) | 大 load group 如何跨 chunk 读取？对齐、行宽与双 buffer 各约束什么？ |
| [CPU 权重预取与分片还原](cpu-prefetch-storage.md) | 为什么注册 64 字节却只读 43 字节？按列切分的权重怎样还原？ |
| [权重读取超时后，谁还在写缓冲区？](prefetch-drain.md) | 等待已取消，旧数据为何还能覆盖新权重？怎样区分读取报错与传输结束？ |
| [权重传输关闭失败后，内存还注册着吗？](close-retry.md) | NIXL 和 Mooncake 如何处理关闭重试？为什么报错时可能已经注销？ |
| [权重加载失败后，策略版本会前进吗？](policy-version-load.md) | 两个 CPU 进程怎样复现同组失败？版本没变，权重是否已经回滚？ |
| [重置 KV 缓存后，为什么策略滞后可能不变？](group-versions.md) | 从请求接纳到训练样本，如何复算同组多轮请求的版本和年龄？ |
| [热切换权重时，策略滞后能看出什么？](hot-swap.md) | 对照 v0.5.0 和主分支，为什么请求跨过一次更新，平均年龄却相同？ |
| [权重热切换能让新请求少等多久？](swap-timeline.md) | 拖动时间轴上的参数，比较旧请求完成和新请求接纳的时间。 |
| [为什么开了热切换，新请求还是要等？](decision-burst.md) | 消息晚到一步，为什么旧请求的版本范围和新请求的等待收益都会改变？ |
| [新请求早到一步，热切换为什么反而拖慢它？](early-admission.md) | 分开记录入队、接纳和完成，判断 B 会少等还是被暂停。 |
| [权重加载已回复，为什么 KV 清理还在等？](kv-load-recheck.md) | 对照五个引擎循环快照，检查空队列等待前能否完成清理。 |
| [KV 重算多久会抵消热切换的收益？](kv-recompute.md) | 新请求提前完成，为什么等齐两条请求反而更慢？ |
| [已有两组结果，为什么还凑不齐一个 batch？](batch-window.md) | 用窗口位置和可训练组数复算首批就绪时间。 |
| [空组释放槽位后，补进来的组能赶上首批吗？](batch-refill.md) | 区分槽位释放、窗口可取和首批提前，复算一次补入的收益。 |
| [样本被过滤后，零优势比例的分母是谁？](zero-advantage.md) | 对照主线和 PR #7047，核对 zero_advantage_frac 在两次过滤后的计数。 |
| [连续两个空组，为什么第二个补入组反而先进入首批？](double-refill.md) | 对照窗口宽度，检查补入顺序、训练样本和随批指标。 |

手册以 [TorchTitan v0.4.0](https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan/rl/README.md) 为基线，后续改动在各篇中标注版本。现有结果来自源码核对、CPU 模拟和合成日志，GPU 实测待完成。 [实验代码和运行方法](https://github.com/shooterli/torchtitan-rl-lab#smoke-test)
