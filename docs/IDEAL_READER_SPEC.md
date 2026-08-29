# T7a 理想参考读者规范

## 三类读者：先分清理论上界、当前实现与后续目标

| 读者 | 何时获得词信息 | 认知限制 | 本项目中的角色 |
|---|---|---|---|
| **omniscient oracle（全知 oracle）** | episode 开始时已经知道全文 | 不适用 | 只给理论上界；**不是人的模型，也不是 T7a 实现** |
| **unbounded reference reader（无约束参考读者）** | **仍必须执行 READ 才能获得 full 词信息**；SKIP 最多得到 preview | 感知、记忆和执行限制取中性值 | **T7a 本轮实现的 ideal reference**，用于验证任务、信息核算、精确最优与 learned policy |
| **bounded reader（有界读者）** | 与 reference reader 使用同一信息获取规则 | 后续依次加入感知噪声、记忆容量和记忆衰减 | 下一阶段目标；必须在当前 learned-policy 阻塞解除后才进入 |

因此，“ideal”不等于“初始知道答案”，也不等于“人类理想化身”。当前实现的读者
即使认知加工无误，仍要经过环境中的 READ/SKIP/REGRESS/STOP 决策才能获得信息。
T7a 是理想基线验证，不是人类行为拟合；当前 learned rational policy 的跨 seed
边界校准尚未达标。

## 架构保留与理想参数

完整处理链仍是：

```text
perception → belief → memory → policy → action
```

没有删除 perception、belief、memory、policy 或 action 模块。理想配置只是把限制
参数设为中性值，因而可以把后续任一认知限制作为同一架构内的单独实验因子。

| 理想条件 | T7a 操作定义 | 实际实现状态 |
|---|---|---|
| `perception_noise_sigma = 0` | evidence 不加随机扰动 | 两份 ideal config 均为 0；`additive_clipped` 模型仍保留但不触发随机采样 |
| `memory_capacity_k >= 最大句长` | 没有词因容量上限被逐出 | `k=65`；实际读取 300 句、6,589 词的数据得到最大句长 65 |
| `memory_retention_lambda = 1` | 每步不衰减已存信息 | 两份 ideal config 均为 1；memory update 模块仍执行中性变换 |
| `motor_noise = 0` | 动作不发生随机落点扰动 | 当前动作空间没有空间落点表示，运行中不施加 motor noise；`motor_noise.py` 接口仍保留。这里是操作上的中性条件，不是已标定的运动模型 |
| `action_delay = 0` | 不添加动作选择后的随机/额外延迟 | 环境仍收取 READ/SKIP/REGRESS 的确定性动作时长；“0”不表示动作本身耗时为 0 |
| `time_estimation_noise = 0` | 时间累计与预算比较完全确定 | `time_spent_ms` 使用确定性时钟；当前任务还设置 `remaining_time_observable=false` |

`perceptual_span_words=1` 仍是当前实现约束，不应被误写成无限知觉跨度。真正的
`perceptual_span_words>1` 和空间 motor noise 都属于未来扩展。

## `v1` 与 `v2_ideal` 的环境语义边界

`environment_semantics_version` 锁定整套环境契约；缺少该字段的旧 resolved config
会硬报错，不能静默套用新语义。

| 契约 | `v1` | `v2_ideal` |
|---|---|---|
| SKIP 游标语义 | 游标 `+2` | 游标 `+1` |
| SKIP 信息语义 | 同一步给跨过词 preview，并给落点词 READ 级 evidence | 只对当前跳过词给至多 preview；绝不免费获得 full evidence |
| 重复 SKIP | belief 可继续累积 | 已为信息格 1 或 2 时不再增加 acquired information |
| READ evidence | legacy 双向 BERT ranked q | `ideal_full_read=1.0`；仍须 READ/REGRESS 才取得 full 信息 |
| preview 来源 | deprecated `legacy_bidirectional_q` | sanity 用 `none`；rational 用 `length_frequency_causal_placeholder` |
| 覆盖量 | `coverage = 比例(belief>0)` | frontier、cursor、information 分开；`coverage` 仅作 information alias |
| comprehension 来源 | posterior belief 算术均值 | task-weighted acquired information；不读 frontier/cursor/prior |
| observation schema | `srr-obs-v1`，`(9,) float32` | `srr-obs-v2`，`(10,) float32` |
| 动作合法性 | 环境对非法动作显式计数并收费 | 同一直接调用契约，另由 env 内 `action_masks()` 给 MaskablePPO 使用 |
| 训练入口 | `PPO` | `MaskablePPO`；训练、predict 与 evaluation 都显式传 action mask |

旧 all-SKIP 缺陷的冻结证据在 `docs/ALL_SKIP_ROOT_CAUSE.md` 和
`artifacts/ideal_reference/all_skip_reward_ledger/`。v1 中一次 SKIP 同时获得两份
证据并推进两个词位；v2_ideal 把它改成一次只推进一个词位、只取得当前词 preview。

## Frontier、cursor、information 与 comprehension

设句长为 \(L\)，词权重 \(w_i\ge 0\) 且 \(\sum_i w_i>0\)，
`ever_reached_i` 是显式历史位图，`acquired_i` 是本轮实际取得的信息量：

\[
frontier\_coverage = \frac{\sum_i 1[ever\_reached_i]}{L}
\]

它表示“历史上到达过多少词位”，单调不降；回视不会擦除历史。

\[
cursor\_position = clip\left(\frac{cursor+1}{L},0,1\right)
\]

它表示“现在在哪里”，REGRESS 后可以下降。

\[
information\_coverage =
\frac{\sum_i w_i\,acquired_i}{\sum_i w_i}
\]

它表示“实际获得多少任务相关信息”。v2 第一版定义：

\[
comprehension\_score = information\_coverage.
\]

这四个量必须分离，因为“到过”“当前停在”“获得信息”和“理解得分”不是同一事实。
尤其是 `frontier_coverage` **不进入 reward**。sanity 配置已有真实轨迹：全 SKIP
可以令 `frontier_coverage=1`、`cursor_position=1`，同时因 preview 关闭而保持
`information_coverage=comprehension_score=0`。相关公式、回归测试和轨迹证据见
`docs/INFORMATION_ACCOUNTING.md`、`test_skip_semantics.py` 与
`test_acceptance_greps.py`。

## 有限信息格 `{0,1,2}`

每个词位使用独立于 posterior belief 的有限信息状态：

| level | 含义 | 进入方式 | `acquired_i` 映射 |
|---:|---|---|---:|
| 0 | 未获取 | episode 初态 | `0` |
| 1 | preview | 该词原为 0，且 SKIP 时有 preview | `preview_strength × preview_quality_i` |
| 2 | full | READ 或 REGRESS | `1` |

`has_preview=false` 时 SKIP 严格保持 0，不加噪也不调用 RNG。READ/REGRESS 把目标词
升级为 2。SKIP 作用于已为 1 或 2 的词时信息格不变，即：

> 同一相对位置的第二次旁中央凹瞥视不增加信息。

这是 T7a 的显式建模假设，不是已证实的人类知觉事实。它避免把重复瞥视当成独立
样本，并使 Fraction 动态规划具有有限状态空间；将来若允许多次 preview 累积，必须
升级环境语义版本并重新建立精确门禁。

## `comprehension_utility_mode`

令 \(A=\sum_i w_i acquired_i\)，\(W=\sum_i w_i\)。当前支持两种严格模式：

- `mean`：在线性 shape 下，\(U=utility\_weight\times A/W\)。它保留 v1 与
  `ideal_accuracy_sanity` 的旧语义。
- `per_word`：仅允许 linear shape，
  \(U=utility\_weight\_per\_word\times A\)。当前 rational 配置取每词 2.0。

在等权句子中，`mean` 模式把单词从 0 提升到 full 的 utility 边际价值缩成
`utility_weight/L`，而 READ/SKIP 的动作成本不随句长除以 L。因此同一标定不能跨
句长迁移。S4c 用实际产物
`artifacts/ideal_reference/exact_solver/length_scaling_diagnosis.json` 得到旧 mean
配置的精确曲线（gap 为 `V* - V(policy)`）：

| L | 精确最优动作序列 | all-SKIP gap | all-READ gap | 是否含 READ |
|---:|---|---:|---:|---|
| 2 | READ, SKIP, STOP | 35.624935 | 4.426046 | 是 |
| 3 | SKIP, READ, READ, STOP | 21.096369 | 9.206880 | 是 |
| 4 | READ, SKIP, READ, SKIP, STOP | 12.652546 | 24.748347 | 是 |
| 5 | SKIP, SKIP, READ, SKIP, SKIP, STOP | 1.124935 | 35.943989 | 是 |
| 6 | SKIP × 6, STOP | 0 | 58.145704 | 否 |
| 7 | SKIP × 7, STOP | 0 | 79.423068 | 否 |
| 8 | SKIP × 7, STOP | 3.400010 | 105.625534 | 否；提前 STOP |

同一诊断还对 train split 中 7 个真实 L=22 句给出精确支配证书：**7/7 的精确最优
均不含 READ**，最优 SKIP-prefix 长度为 `0,1,0,0,2,0,0`。当时单词最大终局收益
只有 `115/22=5.227273`，而 READ 相对 SKIP 多花 `21.875065`，所以旧结果是 reward
标度的必然结果，不只是 PPO 训练失败。当前 rational 改用 `per_word` 后，L=2..8
的精确最优重新保持混合 READ/SKIP，门禁 A1--A4、B1--B10 为 14/14 PASS。

## 两套理想配置：完整参数与来源

数字以当前 YAML、seed 42 的 `resolved_config.yaml` 和实际 artifacts 为准。来源标签
“provisional”表示内部非退化/门禁/训练标定，**不是人类行为参数**；“inactive”表示
字段为兼容性保留但在该配置的实际 reward/transition 中不生效。

### 共同语义、认知边界与数据参数

| 参数 | 两配置实际值 | 来源与状态 |
|---|---|---|
| `environment_semantics_version` | `v2_ideal` | T7a 环境契约 |
| `env_version` | `srr-env-v2` | 与语义版本绑定 |
| `observation_schema_version` | `srr-obs-v2` | T7a 十维 observation 契约 |
| `perception_noise_sigma` | `0.0` | 理想中性值 |
| `perception_noise_model` | `additive_clipped` | inactive：sigma=0；保留同一 perception 模块 |
| `skip_noise_multiplier` | `1.0` | inactive：sigma=0；provisional 兼容字段 |
| `memory_capacity_k` | `65` | 实测 processed dataset 最大句长为 65 |
| `memory_retention_lambda` | `1.0` | 理想中性值 |
| `out_of_memory_decay_exponent` | `1.0` | inactive：没有容量逐出且 retention=1 |
| `perceptual_span_words` | `1` | 当前实现约束；未来扩展，不是人类拟合值 |
| `read_gain` | `1.0` | 理想 full-read 定义 |
| `skip_gain` | `0.35` | inactive under v2；冻结 v1 兼容、provisional |
| `preview_strength` | `0.75` | S2 非退化设计，后续 gate 保留；provisional |
| `data.dataset_source` | `processed` | 冻结数据入口 |
| `data.dataset_path` | `step5/modules/rl_envs/sentence_read_v0319/assets/sentences_dataset_processed.json` | 现有 300 句/6,589 词数据；文件未由 T7a 修改 |
| `data.split_manifest_path` | `sentence_rr/data/splits/split_manifest_seed20260828.json` | 固定 180/60/60 split manifest |
| `data.split_seed` | `20260828` | split manifest 锁定 seed |
| `data.micro_task_name` | `null` | 正式训练使用 processed split；exact gate 另用显式 fixtures |
| `evidence_source` | `ideal_full_read` | reference-reader 定义：READ/REGRESS full evidence=1 |
| `legacy_feature_mode` | `false` | v2 隔离边界 |
| `auto_return_after_regression` | `false` | v2 动作语义契约 |

### `ideal_accuracy_sanity.yaml`

| 参数 | 实际值 | 来源与状态 |
|---|---:|---|
| `preview_quality_source` | `none` | sanity 定义：SKIP 不获 preview |
| `task.task_name` | `ideal_accuracy_sanity` | sanity 任务定义 |
| `task.time_budget_ms_per_word` | `600` | provisional 任务框架；overtime 不截断 |
| `task.remaining_time_observable` | `false` | 任务接口定义 |
| `task.stopping_allowed` | `true` | 四动作任务定义 |
| `task.target_coverage` | `null` | 不用 coverage 强制终止 |
| `task.overtime_is_truncation` | `false` | sanity 定义 |
| `task.max_steps_per_word` | `3.0` | provisional 安全上限 |
| `valuation.time_cost_per_ms` | `0.0` | accuracy sanity 中性资源成本 |
| `valuation.read_effort_cost` | `0.0` | accuracy sanity 中性资源成本 |
| `valuation.skip_effort_cost` | `0.0` | accuracy sanity 中性资源成本 |
| `valuation.regression_effort_cost` | `0.0` | accuracy sanity 中性资源成本 |
| `valuation.stop_effort_cost` | `0.0` | accuracy sanity 中性资源成本 |
| `valuation.missed_information_cost` | `15.0` | provisional；沿用任务估值，确保遗漏仍可审计 |
| `valuation.comprehension_utility_mode` | `mean` | schema 默认；sanity 旧语义 |
| `valuation.comprehension_utility_weight` | `100.0` | sanity 标度，不是人类效用 |
| `valuation.comprehension_utility_weight_per_word` | `1.0` | inactive schema 默认 |
| `valuation.comprehension_utility_shape` | `linear` | sanity 定义 |
| `valuation.comprehension_sigmoid_scale` | `20.0` | inactive：linear shape；兼容字段 |
| `valuation.comprehension_sigmoid_shift` | `0.3` | inactive：linear shape；兼容字段 |
| `valuation.understood_threshold` | `0.45` | S2 非退化 hinge；provisional |
| `valuation.overtime_cost` | `0.0` | sanity 中性值 |
| `valuation.deadline_miss_cost` | `0.0` | sanity 中性值 |
| `valuation.read_duration_ms` | `225` | transition 时长；reward 中因 time cost=0 而 inactive，provisional |
| `valuation.skip_duration_ms` | `30` | transition 时长；reward 中因 time cost=0 而 inactive，provisional |
| `valuation.regress_duration_ms` | `275` | transition 时长；reward 中因 time cost=0 而 inactive，provisional |
| `valuation.stop_duration_ms` | `0` | 动作定义 |
| `training.algorithm` | `MaskablePPO` | v2 训练契约 |
| `training.policy` | `MlpPolicy` | RL 超参，不是认知参数 |
| `training.net_arch` | `[64,64]` | 锁定 RL 容量，不是认知参数 |
| `training.learning_rate` | `3e-4` | sanity 训练设置 |
| `training.gamma` | `1.0` | 消除隐含折扣时间偏好；不是记忆参数 |
| `training.n_steps` | `512` | RL 超参 |
| `training.batch_size` | `256` | RL 超参 |
| `training.total_timesteps` | `100000` | S4a 实跑上限与实际步数 |
| `training.seed` | `42` | YAML 默认；正式产物另以 CLI 跑 42/43/44 |
| `training.device` | `auto` | RL 运行设置 |
| `training.num_envs` | `8` | RL 运行设置 |
| `training.n_epochs` | `5` | RL 超参 |
| `training.ent_coef` | `0.01` | RL 超参 |

### `ideal_rational_reader.yaml`

| 参数 | 实际值 | 来源与状态 |
|---|---:|---|
| `preview_quality_source` | `length_frequency_causal_placeholder` | 只用词长/词频；**provisional 占位，不是经验估计** |
| `task.task_name` | `ideal_rational_reader` | T7a rational 任务定义 |
| `task.time_budget_ms_per_word` | `600` | provisional 任务框架；overtime 不截断 |
| `task.remaining_time_observable` | `false` | 任务接口定义 |
| `task.stopping_allowed` | `true` | 四动作任务定义 |
| `task.target_coverage` | `null` | 不用 coverage 强制终止 |
| `task.overtime_is_truncation` | `false` | rational 任务定义 |
| `task.max_steps_per_word` | `3.0` | provisional 安全上限 |
| `valuation.time_cost_per_ms` | `0.00513` | S4c per-word 内部门禁标定；provisional，未用行为数据 |
| `valuation.read_effort_cost` | `0.15` | T7a 动作 effort；provisional |
| `valuation.skip_effort_cost` | `0.05` | T7a 动作 effort；provisional |
| `valuation.regression_effort_cost` | `0.30` | T7a 动作 effort；provisional |
| `valuation.stop_effort_cost` | `0.0` | 动作定义 |
| `valuation.missed_information_cost` | `15.0` | provisional |
| `valuation.comprehension_utility_mode` | `per_word` | S4c 句长标度修复 |
| `valuation.comprehension_utility_weight_per_word` | `2.0` | S4c 内部门禁标定；provisional，未用行为数据 |
| `valuation.comprehension_utility_weight` | `100.0` | inactive：per-word 模式的 resolved-config 兼容字段 |
| `valuation.comprehension_utility_shape` | `linear` | per-word 模式的已定义组合 |
| `valuation.comprehension_sigmoid_scale` | `20.0` | inactive：linear shape |
| `valuation.comprehension_sigmoid_shift` | `0.3` | inactive：linear shape |
| `valuation.understood_threshold` | `0.45` | S2 非退化 hinge；provisional，S4c 未降低 |
| `valuation.overtime_cost` | `0.0` | rational 当前定义 |
| `valuation.deadline_miss_cost` | `0.0` | rational 当前定义 |
| `valuation.read_duration_ms` | `225` | 一次 fixation dwell；provisional，非人类拟合 |
| `valuation.skip_duration_ms` | `30` | 无 fixation dwell 的扫视代价；provisional，参考 20--50 ms 范围 |
| `valuation.regress_duration_ms` | `250` | 5 ms 格上保留 B3 witness 的内部门禁值；provisional |
| `valuation.stop_duration_ms` | `0` | 动作定义 |
| `training.algorithm` | `MaskablePPO` | v2 训练契约 |
| `training.policy` | `MlpPolicy` | RL 超参，不是认知参数 |
| `training.net_arch` | `[64,64]` | 锁定 RL 容量，不是认知参数 |
| `training.learning_rate` | `0.005` | S4d 三 seed 公共选择性窗口；训练超参 |
| `training.gamma` | `1.0` | 消除隐含折扣时间偏好；不是记忆参数 |
| `training.n_steps` | `256` | S4d 训练超参 |
| `training.batch_size` | `256` | RL 超参 |
| `training.total_timesteps` | `20480` | S4d 当前有效公共 checkpoint；远低于 300000 上限 |
| `training.seed` | `42` | YAML 默认；正式产物另以 CLI 跑 42/43/44 |
| `training.device` | `cpu` | S4d 可复现运行设置 |
| `training.num_envs` | `8` | RL 运行设置 |
| `training.n_epochs` | `10` | S4d 训练超参 |
| `training.ent_coef` | `0.01` | S4d 训练超参 |

## 已知限制与当前判定

Rational preview 质量目前只来自词长与 unigram `log_frequency` 的单调 logistic
映射。它不用右侧上下文，但只是等待 causal LM 预处理完成前的占位，**不是经验
估计，更不是人类 preview 质量参数**。替换为版本化 causal-LM 字段后，必须从
估值标定、exact gate、三 seed 训练与评价全部重跑。

此外，精确环境已 14/14 PASS，三 seed learned policy 也都有零无效动作和真实
READ/SKIP 选择性，但经验 q 阈值为 0.405947、0.472627、0.691581，而理论阈值为
0.5997667；micro 一致率为 80%/95%/85%。只有 seed 43 同时通过 micro 与 L=2..8
两种 90% 口径。因此当前状态是：

**NOT_READY_FOR_ADDING_COGNITIVE_BOUNDS**

详细阻塞与下一步见 `docs/OPEN_ISSUES.md` 和
`docs/NEXT_BOUNDED_MECHANISM_PLAN.md`。
