**模型范围声明：本模型是“用于解释句内视觉信息采样、跳读、回视和停止决策的单层资源理性阅读模型”。它不是完整篇章阅读理解模型；不是完整人类语言理解模型；不是词—句—篇章统一模型。**

# 单层句子阅读模型规范

本文描述 `SentenceResourceRationalEnv`（`env_version="srr-env-v1"`，
`observation_schema_version="srr-obs-v1"`）的实际实现。规范依据
`sentence_rr/envs/sentence_rr_env.py`、`sentence_rr/envs/reward.py`、
`sentence_rr/mechanisms/` 和三份 `mechanism_v1_*.yaml`。模型只有一个句内
决策层和一个策略；词识别与篇章理解没有被委托给其他环境。

## POMDP 形式定义

可将一个 episode 写成有限时域 POMDP

```text
M = (S, A, T, Ω, O, R, γ, ρ0)
```

其中一句话就是一个 episode。`γ` 只用于 PPO 的优化回报；环境返回的是每步
未折扣 reward。

### State

时刻 `t` 的环境状态可写为：

```text
s_t = (x, L, idx_t, prev_t, b_t, V_t, M_t,
       time_t, step_t, counters_t, done_t)
```

- `x` 是当前句及其离线 evidence truth，包括每词
  `ranked_word_integration_probability`、preview evidence 和
  `has_preview`；`L` 是句长。
- `idx_t ∈ {-1, 0, ..., L-1}` 是游标，reset 后为 `-1`；
  `prev_t` 是上一个游标位置或 `None`。
- `b_t ∈ [0,1]^L` 是逐词理解 belief；reset 后全零。它是环境内的有界理解
  状态，不是对完整潜在 POMDP state 做精确 Bayesian posterior 的声明。
- `V_t` 是曾经取得 evidence 的词下标集合；`M_t` 是容量受限的 LRU working
  memory。
- `time_t`、`step_t`、动作计数、无效动作计数及终止标记构成任务状态。

当前 `MlpPolicy` 是前馈网络，没有独立的 recurrent policy memory。历史只会
通过环境维护的 `b_t`、`M_t`、位置、时间和计数的观测摘要影响后续决策。

### Observation

观测空间是 `Box(low=0, high=1, shape=(9,), dtype=np.float32)`。每次 reset
和 step 都逐维 clip 到 `[0,1]`，再显式转换为 `float32`。记
`coverage_t = #{i:b_{t,i}>0}/L`，则九维依次为：

| 维 | 实际定义 | 边界与可观测性 |
|---:|---|---|
| 0 | `(idx+1)/L` | reset 时为 0 |
| 1 | `coverage_t` | 未取得正 belief 时为 0 |
| 2 | `b[idx]` | `idx<0` 时为 0 |
| 3 | `b[previous_cursor_idx]` | 无上一个游标时为 0 |
| 4 | 下一词的 preview signal，经配置的 preview 感知噪声重新采样 | 越界或 `has_preview=False` 时严格为 0，不加噪 |
| 5 | `mean_i b_i` | 包含未读词的 0 |
| 6 | 已访问词中的 `min b_i` | 尚无已访问词时为 1 |
| 7 | `clip(1-time_spent/time_budget,0,1)` | `remaining_time_observable=False` 时恒为 1 |
| 8 | `clip(steps/max_steps,0,1)` | `max_steps=max(10,round(max_steps_per_word·L))` |

维 4 所称“preview”只描述运行接口，并不消除数据来源限制：当前候选的 ranked
integration 值仍含 BERT 右侧上下文。完整字段链见
`docs/DATA_FIELD_PROVENANCE.md`。

### Action

新环境与 legacy 的离散编号不同，不能直接复用 legacy action integer：

| 语义 | 新模式 `srr-env-v1` | legacy sentence reader |
|---|---:|---:|
| READ | 0 | 1 |
| SKIP | 1 | 2 |
| REGRESS | 2 | 0 |
| STOP | 3 | 3 |

### Transition

令动作前游标为 `idx`：

| 动作 | 候选位置 | 有效条件 | 有效转移 |
|---|---|---|---|
| READ | `t=idx+1` | `t≤L-1` | 在 `t` 取 read evidence，更新 `b_t`，游标置 `t` |
| SKIP | `j=idx+1, t=idx+2` | `t≤L-1` | `j` 取弱 preview evidence，`t` 取 read evidence；按 `j→t` 更新 LRU，游标置 `t` |
| REGRESS | `t=idx-1` | `t≥0` | 在 `t` 取 read evidence并更新，游标置 `t` |
| STOP | 无空间目标 | `stopping_allowed=True` | 进入 terminated；不要求读完整句子 |

边界后果如下：

- 句首前 `idx=-1` 时 REGRESS 无效；`idx=0` 时 REGRESS 也无效。
- READ 在 `idx=L-1` 时无效。
- SKIP 必须还有实际落点，所以 `idx≥L-2` 时无效；不能只 preview 最后一个词
  而落到句外。
- STOP 在不允许停止的任务中无效；当前 ordinary 与 time-pressure 均允许。
- `auto_return_after_regression=False` 是三份当前配置的共同值，因此回视后不
  自动跳回。开关只保留对照接口。

“无效动作 = 付成本、不改状态、但仍执行 decay”的精确契约是：无效动作不移动
游标、不取 evidence、不做动作引起的 belief update，也不访问 LRU；但
`invalid_action_count`、`steps`、`time_spent` 会增加，动作的时间/努力成本照付，
而且动作无关的记忆 decay 仍执行一次。因此 belief 可能因 decay 下降；这里的
“不改状态”只指没有该动作专属的空间移动、evidence 更新或 WM 访问。

### Perception and observation kernel

默认模型是 `additive_clipped`。READ/REGRESS/SKIP 落点的 truth 为
`q_i`，SKIP 跨过词与观测维 4 的 truth 为 `p_i`：

```text
READ:    e_i = clip(q_i + ε_i, 0, 1),  ε_i ~ Normal(0, σ²)
PREVIEW: e_i = clip(p_i + ε_i, 0, 1),  ε_i ~ Normal(0, (σ·m)²)
```

其中 `σ=perception_noise_sigma`，`m=skip_noise_multiplier`。当
`has_preview=False` 时 `p_i=0` 且有效 `σ=0`，不会把结构性缺失的零值加噪。
当任一有效 sigma 为 0 时，`sample_evidence()` 不调用 RNG，并逐值返回 truth。

可选对照模型 `logit_gaussian` 为：

```text
q̃ = clip(q, ε, 1-ε),  ε = 10⁻⁶
e = sigmoid(logit(q̃) + η),  η ~ Normal(0, σ_logit²)
```

该模型没有硬 clip 的边界原子；但 sigmoid 非线性意味着它并非对所有 `q` 都
严格保持算术期望。`σ_logit` 与 additive sigma 尺度不同，不能直接沿用 0.1。
当前正式配置仍是 `additive_clipped, σ=0.1`；logit 对照的尺度标定和结果位于
`artifacts/mechanism_sensitivity/perception_noise_sigma_logit/`。

### Belief update

每个 evidence event 依次执行：

```text
b_i ← clip(b_i + g·(1-b_i)·e_i, 0, 1)
```

- READ、REGRESS 和 SKIP 落点用 `g=read_gain`。
- SKIP 跨过的词用 `g=skip_gain`。
- 新模式不会把回视词或相邻词直接赋为 1。

这是一个有界增量累积规则；“belief”是模型内部理解强度，不等同于由生成模型
推导出的规范 Bayesian belief update。

### Working memory and decay

Working memory 是最近取得 evidence 的至多 `memory_capacity_k` 个词下标的
LRU。READ/REGRESS 访问一个词；SKIP 先访问跨过词 `j`，再访问落点 `t`。
每个 step 末尾恰好调用一次：

```text
for every i != protected_index:
    b_i ← b_i · λ                         if i is in current WM
    b_i ← b_i · λ^α                       otherwise
```

其中 `λ=memory_retention_lambda`，`α=out_of_memory_decay_exponent`。
`protected_index` 的语义是“本步有效移动后的游标 `idx`”。READ、SKIP、REGRESS
保护新落点；STOP 和无效动作没有新 fixation，传 `None`，因此不保护任何词。

性质及限定：

- `λ=1` 时 decay 是严格 no-op。
- 在固定 evidence 和固定动作/访问序列下，增大 `memory_capacity_k` 使 WM
  集合形成包含关系，终局 belief 逐元素单调不降，但不保证严格增加。
- 如果 policy 因观测改变而选择了不同动作，上述单调性不再保证。

### Reward

对动作 `a`，设配置给出的持续时间为 `d(a)`、努力成本为 `c_e(a)`：

```text
r_step(a) = -[time_cost_per_ms · d(a) + c_e(a)]
```

所有持续时间和 effort 都只从 `ValuationConfig` 读取。若该步终止或截断，再
计算：

```text
C = (1/L) Σ_i b_i
U = (1/L) Σ_i 1[b_i < understood_threshold]
O = max(0, time_spent - time_budget) / time_budget

g(C) = C                                                    if shape = linear
g(C) = 1 / {1 + exp[-scale·(C-shift)]}                     if shape = saturating

r_terminal =
    comprehension_utility_weight · g(C)
    - missed_information_cost · U
    - overtime_cost · O
    - deadline_miss_cost · 1[truncated_by_time]
```

终止步返回 `r_step+r_terminal`。`deadline_miss_cost` 只在
`truncated_by_time=True` 时生效：纯 step-limit 截断不收；同时命中 time 与
steps 时仍收，因为真实 deadline 已错过。STOP 自愿终止不收该项。实现没有
“未读完全部词固定 -100”规则。

当前 saturating 分支的 `scale=20`、`shift=0.30`。结构原型来自 legacy
`RewardFunction.py` 的 `_sigmoid_scale=10`、`_sigmoid_shift=0.5`，但 legacy
标量是 raw ranked probability 的几何均值，新模型 `C` 是含未读零值、增量更新
且会衰减的 belief 算术均值；两种标度不可直接搬用。v3 标定因此把 shift 改为
0.30，并选择 scale 20。证据是
`artifacts/valuation_calibration/calibration_summary_v3.json`，不是人类参数拟合。

### Terminated and truncated

三类 episode 结束均结算 terminal reward：

| 条件 | `terminated` | `truncated` | deadline cost |
|---|---:|---:|---:|
| 有效 STOP | true | false | 否 |
| `steps >= max_steps` | false | true | 仅当同一步也超时 |
| `overtime_is_truncation=True` 且 `time_spent > time_budget` | false | true | 是 |

STOP 优先，因此 terminated 与 truncated 在当前实现中互斥。ordinary 的
`overtime_is_truncation=False`；time-pressure 为 true。比较符号是严格
`time_spent > time_budget`，不是 `>=`。

## `step()` 的九步固定顺序

顺序是模型契约的一部分，不能把 decay 或 terminal settlement 任意前移：

1. 解析动作并判断边界/任务前置条件；无效时增加计数。
2. 对有效空间动作移动游标；无效动作不移动。
3. 用 `self.np_random` 采样 read/preview evidence。
4. 按有界增量公式更新 belief；兼容开关若启用，会在此处理 regression
   auto-return（当前均关闭）。
5. 按 evidence 访问顺序更新 visited set 与 LRU。
6. 无条件执行恰好一次 memory decay；有效移动才保护新游标。
7. 收取配置化 duration/effort，增加 step/time 和有效动作计数，形成 step reward。
8. 判定 mutually exclusive 的 terminated/truncated；若 episode 结束，结算
   terminal reward，并构造日志与 info。
9. 生成、clip 并显式 cast 九维 `float32` observation，返回 Gymnasium
   five-tuple。

## 参数四分类总览

以下是本轮正式配置的当前值。除明确给出仓库出处的项目外，数值均是 provisional
或本轮 smoke 标定值，不是已拟合的人类参数。

### 认知参数 — `CognitiveBoundsConfig`

| 字段 | 当前值 |
|---|---:|
| `perception_noise_sigma` | 0.1 |
| `perception_noise_model` | `additive_clipped` |
| `skip_noise_multiplier` | 2.0 |
| `memory_capacity_k` | 4 |
| `memory_retention_lambda` | 0.98 |
| `out_of_memory_decay_exponent` | 3.0 |
| `perceptual_span_words` | 1（v1 固定且尚不产生跨度效应） |
| `read_gain` | 0.8 |
| `skip_gain` | 0.35 |

### 任务条件 — `TaskConfig`

| 字段 | ordinary | time-pressure |
|---|---:|---:|
| `task_name` | `ordinary_comprehension` | `time_pressure` |
| `time_budget_ms_per_word` | 600 | 150 |
| `remaining_time_observable` | false | true |
| `stopping_allowed` | true | true |
| `target_coverage` | null | null |
| `overtime_is_truncation` | false | true |
| `max_steps_per_word` | 3.0 | 3.0 |

### 主观估值/代价 — `ValuationConfig`

这些是 reward 的价值尺度，**不是认知容量、感知或遗忘机制**。

| 字段 | ordinary | time-pressure |
|---|---:|---:|
| `time_cost_per_ms` | 0.008 | 0.008 |
| `read_effort_cost` | 0.15 | 0.15 |
| `skip_effort_cost` | 0.10 | 0.10 |
| `regression_effort_cost` | 0.30 | 0.30 |
| `stop_effort_cost` | 0.0 | 0.0 |
| `missed_information_cost` | 15.0 | 15.0 |
| `comprehension_utility_weight` | 100.0 | 100.0 |
| `comprehension_utility_shape` | `saturating` | `saturating` |
| `comprehension_sigmoid_scale` | 20.0 | 20.0 |
| `comprehension_sigmoid_shift` | 0.30 | 0.30 |
| `understood_threshold` | 0.3 | 0.3 |
| `overtime_cost` | 0.5 | 3.0 |
| `deadline_miss_cost` | 5.0 | 5.0 |
| `read_duration_ms` | 225 | 225 |
| `skip_duration_ms` | 235 | 235 |
| `regress_duration_ms` | 275 | 275 |
| `stop_duration_ms` | 0 | 0 |

### RL 训练超参 — `TrainingConfig`

这些只规定人工 PPO 优化器和网络，**不得解释为人的认知机制**。

| 字段 | 当前值 |
|---|---:|
| `algorithm` | `PPO` |
| `policy` | `MlpPolicy` |
| `net_arch` | `[64, 64]` |
| `learning_rate` | `3.0e-4` |
| `gamma` | 0.99 |
| `n_steps` | 512 |
| `batch_size` | 256 |
| `total_timesteps` | 60000 |
| `seed` | 42 |
| `device` | `auto` |
| `num_envs` | 8 |
| `n_epochs` | 5 |
| `ent_coef` | 0.01 |

## 已知限制

1. 当前 evidence 来源是
   `evidence_source="bidirectional_bert_ranked_integration"`。READ truth
   `ranked_word_integration_probability` 由双向 BERT MLM 在目标词被 mask、但
   右侧未来词仍存在时生成；preview candidate 的 ranked integration 值也再次
   使用完整右侧上下文。因此本模型不能被称为完全认知合理的在线语言理解模型。
2. `evidence_source="causal_left_context"` 在 schema 中预留，但环境会明确抛出
   `NotImplementedError`。需要先以 causal LM 重跑预处理并版本化数据字段。
3. `legacy_feature_mode=False` 只记录 observation-composition 兼容开关；当前
   正式配置仍显式选择双向 evidence，不能把该布尔值解释成“已消除未来信息”。
4. `perceptual_span_words` 当前只能为 1，motor/action noise 没有实现；
   information seeking 也因缺少逐词问题相关性标签而没有实现。
5. 当前 PPO 结果只有 60000-step smoke 级验证。它证明管线、checkpoint 与指标
   可运行，不构成最终科学结论或人类行为拟合。
