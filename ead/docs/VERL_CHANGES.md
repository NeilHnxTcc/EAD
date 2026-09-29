# EAD 实现细节与框架接入

[返回项目 README](../../README.md)

上游版本见 [provenance.json](provenance.json)。算法与配套工具集中在 `ead/`，
`verl/` 中的六个文件通过 `ead_enabled` 接入 EAD；未启用时保留上游行为。
本文按类、函数与字段定位，不依赖容易失效的源码行号。

## 1. 生成前缀

文件：[single_turn_agent_loop.py](../../verl/experimental/agent_loop/single_turn_agent_loop.py)，
类：`SingleTurnAgentLoop`。

- 训练时调用 `ead.opening.prepare_prefix`，将单个 `The` token 追加到 prompt，
  并从 response 总预算扣除一个 token；validation 模式不强制前缀。
- 生成结束后将前缀回填到 response IDs，并为其 rollout log-prob 填占位值。
- 首 token 保留 attention、供后续位置使用，但不接受监督；mask 在 loss 中处理。

支持的 tokenizer 中 `The` 是单个 token，ID 为 760；1024-token 总预算包含该前缀，
因此最多续写 1023 个 token。首 token 计入记录的生成长度，不计入 loss 分母。

## 2. 蒸馏损失

文件：[core_algos.py](../../verl/trainer/ppo/core_algos.py)，
函数：`compute_self_distillation_loss`。

- 在现有 API 末尾接收 `masked_topk_log_probs`，保持原位置参数兼容。
- 复制 loss mask 并屏蔽首位置；Teacher 分布显式 detach。
- 三分支使用相同 Student Top-100 IDs 和 tail，调用
  [cosine_weights](../loss.py) 计算 detached 正截断 cosine 权重，乘到逐 token JS。
- Gate 在 FP32 下计算，两个概率差向量共用 `sqrt(max(p, 1e-12))` 分母；
  `p` 是当前 Student 的完整图分布。零向量的权重为零。
- 继续复用上游 JS、importance correction 和 `seq-mean-token-mean` 聚合。
- 首位置不进入有效 token 分母；其余位置即使权重为零也保留在分母中。
  全空监督行贡献零，并保持微批次累积的一致序列预算。

公式见[根 README](../../README.md#evidence-aligned-supervision)。局部 JS 近似
`JS(p, p + delta) ≈ sum(delta² / p) / 8` 对应论文的 local JS scaling，
也就是此处的 Fisher-normalized 坐标。训练不额外归一化权重，不增加 CE 或 reference KL。

## 3. 数据与训练生命周期

文件：[ray_trainer.py](../../verl/trainer/ppo/ray_trainer.py)。

| 接入点 | 作用 |
| --- | --- |
| `_get_gen_batch` | 保留 `negative_bbox_images` 等配对字段 |
| Teacher batch 组装后 | 调用 `ead.batch.build_negative_batch`，复用相同 rollout 文本构造 masked 输入，并检查 full/masked 的 `image_grid_thw` 一致 |
| response mask 建立后 | 记录全 rollout batch 的正确率、抽取比例和 token／字符长度；这些指标不参与 loss 或回答筛选 |
| `_save_checkpoint` | 完成 Student、EMA、数据状态保存后，用 `commit_latest` 校验并原子更新 latest 指针 |
| `_load_checkpoint` | 用 `require_checkpoint` 拒绝缺失 EMA 等必要状态的 checkpoint |
| `ead_verify_stop_step` | 仅供显式短程自检提前停止，保留正式 scheduler horizon；普通训练不设置 |

数据集字段由已有 non-tensor 数据通道保留，不新增 dataset 框架改动。

## 4. 当前 Student 的 masked forward

文件：[dp_actor.py](../../verl/workers/actor/dp_actor.py)，
函数：`DataParallelPPOActor.update_policy`。

校验负分支的 input IDs、attention/position IDs、response 起点及图像输入。
在 `torch.no_grad()` 下调用已有 `_forward_micro_batch`，使用
`module=self.actor_module` 和 `topk_indices=student_topk_indices`。
结果传给蒸馏 loss；不新增第三套模型权重，也不对负分支反传。

## 5. 配置约束

文件：[workers/config/actor.py](../../verl/workers/config/actor.py)，
类：`SelfDistillationConfig`。

增加 `ead_enabled=False`。启用时校验 full-logit JS、`alpha=0.5`、Top-100 + tail、
EMA、`teacher_always_on=True` 和 `teacher_image_key=bbox_images` 等固定约束。
缺少 Teacher 图像不允许静默退回 policy loss。

## 6. EMA checkpoint

文件：[fsdp_workers.py](../../verl/workers/fsdp_workers.py)，
类：`ActorRolloutRefWorker`。

为现有 `ref_module_fsdp` 增加 model-only checkpoint manager，将 EMA shards
保存在 Actor checkpoint 的 `ema_teacher/` 中，并在 resume 时恢复。
EMA 更新算法不变；Student、optimizer、scheduler、RNG 及 dataloader 状态仍复用上游机制。
此扩展使用本地或共享文件系统，不支持该入口的 HDFS EMA 保存。

## 指标口径

- 权重统计先在 Actor microbatch 上计算，再由框架归约；记录的 ESS fraction
  不等于把整个 batch 的权重拼接后计算的全局 ESS。
- Rollout 正确率和长度在 Actor 拆分前按完整 rollout batch 计算，使用 typed parser。
  正确率只用于诊断，不作为奖励或筛选条件；正式 benchmark 采用独立的
  [hybrid 评分协议](evaluation.md#scoring-protocols)。
- 生成长度、有效监督 token 数和权重 ESS 是不同指标；首 token 与零权重位置的
  分母处理见上文，不能把 ESS 当作实际保留 token 的比例。

## 配套入口

`pyproject.toml` 将 `ead/` 及其运行资源纳入同一安装包；配置、数据准备、训练、
导出和评测入口均位于该模块。数据格式见 [data.md](data.md)，
恢复、导出和自检命令统一见[根 README](../../README.md#development-checks)。
