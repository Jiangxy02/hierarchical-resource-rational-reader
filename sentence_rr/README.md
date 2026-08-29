# `sentence_rr`

**模型范围声明：本模型是“用于解释句内视觉信息采样、跳读、回视和停止决策的单层资源理性阅读模型”。它不是完整篇章阅读理解模型；不是完整人类语言理解模型；不是词—句—篇章统一模型。**

> **本项目不是最终科学结论。** 冻结 v1 的 60000-step smoke 曾退化为全 SKIP；
> T7a `v2_ideal` 已修复信息语义并通过精确门禁，但 rational learned policy 的
> 三 seed 决策边界仍不稳定。两者都不能作为人类行为拟合或机制证据。

`sentence_rr` 提供一个独立的 Gymnasium 句子环境。唯一决策层在
READ、SKIP、REGRESS、STOP 之间分配时间；感知噪声、bounded belief update、
容量受限 LRU memory、逐步 decay、动作成本和 terminal utility 都显式配置。
ordinary comprehension 与 time pressure 复用同一环境，只改变任务与估值配置。

## 目录

```text
sentence_rr/
├── configs/       严格 dataclass schema 与三份新模式 YAML
├── data/          句子 loader、固定 180/60/60 split 与 manifest
├── envs/          SentenceResourceRationalEnv 和 reward
├── mechanisms/    perception、belief update、memory；motor noise 占位
├── tasks/         ordinary/time-pressure registry；information-seeking 占位
├── training/      SB3 PPO 构造与有界 smoke training
├── evaluation/    rollout、固定策略、指标和统一产物 I/O
├── scripts/       check_env、train、evaluate、sensitivity、legacy CLI
├── legacy/        冻结 checkpoint 的加载、推理与统计
└── tests/         21 条验收需求的 pytest 覆盖与 TEST_MAP
```

运行产物位于仓库根 `artifacts/`；设计、参数、运行和问题说明位于 `docs/`。

## 快速开始：v1 历史管线

以下是本轮实际跑通过的 2048-step connectivity 路径。它会写入已有
`artifacts/_pipeline_probe/`；若要保留现有证据，请先在命令中换一个
`--out` 目录。

1. 进入 worktree：

   ```bash
   cd /home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/code/wt-sentence-rr
   ```

2. 检查 ordinary 环境：

   ```bash
   /home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/.conda-envs/nhb_reader/bin/python -m sentence_rr.scripts.check_env --config sentence_rr/configs/mechanism_v1_ordinary.yaml
   ```

3. 运行测试全集：

   ```bash
   /home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/.conda-envs/nhb_reader/bin/python -m pytest sentence_rr/tests -q
   ```

4. 跑 2048-step 管线冒烟并保存 checkpoint：

   ```bash
   /home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/.conda-envs/nhb_reader/bin/python sentence_rr/scripts/train.py --config sentence_rr/configs/mechanism_v1_smoke.yaml --out artifacts/_pipeline_probe/train --total-timesteps 2048
   ```

5. 重载 checkpoint，在 test split 跑 5 episodes：

   ```bash
   /home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/.conda-envs/nhb_reader/bin/python sentence_rr/scripts/evaluate.py --config sentence_rr/configs/mechanism_v1_smoke.yaml --checkpoint artifacts/_pipeline_probe/train/model.zip --split test --episodes 5 --out artifacts/_pipeline_probe/evaluate
   ```

2048 小于 `n_steps×num_envs=512×8=4096`，所以第 4 条只验证
train→save→load 的连通性，最终 partial rollout 不做 PPO 更新。正式 smoke 的
两个 60000-step 命令、time-pressure、legacy 与 sensitivity 流程见 RUNBOOK。

## T7a：理想参考读者

T7a 严格区分三类读者：

- **omniscient oracle** 初始即知全文，只是理论上界，不作为人的模型；
- **unbounded reference reader** 是本轮实现：认知加工取中性限制，但仍须 READ
  才获得 full 词信息；
- **bounded reader** 是后续在同一 perception→belief→memory→policy→action 架构
  中逐项加入认知限制的 agent。

两套 `v2_ideal` 配置是：

| 配置 | 用途 | Preview | Utility | 实际训练 |
|---|---|---|---|---|
| `sentence_rr/configs/ideal_accuracy_sanity.yaml` | 验证 READ 才能得到 full 信息 | `none` | `mean`、无时间/effort 成本 | 42/43/44 各 100000 steps，exact agreement 均 20/20 |
| `sentence_rr/configs/ideal_rational_reader.yaml` | 在统一 reward 下学习选择性 READ/SKIP | 词长/词频 causal placeholder | `per_word=2.0`、`time_cost_per_ms=0.00513` | 42/43/44 各 20480 steps；只有 seed 43 同时通过两个 90% 一致率门槛 |

两者都取 `perception_noise_sigma=0`、`memory_capacity_k=65`、
`memory_retention_lambda=1`、`gamma=1`，并使用 env 内 action mask 的
`MaskablePPO`。这些是理想基线与内部标定，不是人类参数。

### T7a 快速开始：仅列本轮实际跑过的命令

```bash
cd /home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/code/wt-sentence-rr
```

```bash
/home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/.conda-envs/nhb_reader/bin/python -m pytest sentence_rr/tests -q
```

```bash
/home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/.conda-envs/nhb_reader/bin/python -c "import json;d=json.load(open('artifacts/ideal_reference/exact_solver/gate.json'));print(d['pass'], d.get('b7_satisfied'), len(d['checks']))"
```

下列两条训练命令来自 seed 42 的实际 `run_manifest.json`。现有 `--out` 是保留证据
目录；**不要在未备份产物时原地重跑**。

```bash
/home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/.conda-envs/nhb_reader/bin/python sentence_rr/scripts/train.py --config sentence_rr/configs/ideal_accuracy_sanity.yaml --out artifacts/ideal_reference/seed_42/ideal_accuracy --seed 42
```

```bash
/home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/.conda-envs/nhb_reader/bin/python sentence_rr/scripts/train.py --config sentence_rr/configs/ideal_rational_reader.yaml --out artifacts/ideal_reference/seed_42/ideal_rational --seed 42
```

完整语义、参数来源和下一阶段顺序见：

- [理想参考读者规范](../docs/IDEAL_READER_SPEC.md)
- [下一阶段有界机制计划](../docs/NEXT_BOUNDED_MECHANISM_PLAN.md)
- [T7a 精确策略与训练诊断](../docs/IDEAL_POLICY_SANITY_CHECK.md)
- [T7a 信息核算](../docs/INFORMATION_ACCOUNTING.md)
- [开放问题与阻塞项](../docs/OPEN_ISSUES.md)

> **显著状态声明：本轮是理想基线验证，不是人类行为拟合。当前状态为
> `NOT_READY_FOR_ADDING_COGNITIVE_BOUNDS`。**

## 文档

- [理想参考读者规范](../docs/IDEAL_READER_SPEC.md)
- [下一阶段有界机制计划](../docs/NEXT_BOUNDED_MECHANISM_PLAN.md)
- [模型形式规范](../docs/SINGLE_LEVEL_MODEL_SPEC.md)
- [机制与参数语义](../docs/MECHANISM_PARAMETER_SEMANTICS.md)
- [完整运行手册](../docs/RUNBOOK.md)
- [开放问题与下一步](../docs/OPEN_ISSUES.md)

补充审计：

- [Legacy 句子层代码审计](../docs/AUDIT_SENTENCE_LAYER.md)
- [数据字段来源](../docs/DATA_FIELD_PROVENANCE.md)
- [Legacy 推理复现](../docs/LEGACY_REPRODUCTION.md)

## 解读边界

- 默认 evidence 来自双向 BERT MLM，包含目标词右侧未来上下文；
  `evidence_source="causal_left_context"` 尚未实现。
- motor/action noise、information seeking 和 `perceptual_span_words>1` 尚未实现。
- 训练超参（包括 `learning_rate`、`gamma`、`policy`、`net_arch`）绝不是人类
  认知机制。
- fixed-policy sensitivity 冻结 checkpoint；adapted-policy manifest 的
  `executed` 仍是 false。

**因此，本目录当前交付的是可审计、可运行的单层环境与理想参考基线，不是完整
阅读理解系统，不是人类行为拟合，也尚未准备好加入认知限制。**
