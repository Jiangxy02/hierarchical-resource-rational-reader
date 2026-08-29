# 机制与参数语义

本页的目的不是罗列 YAML，而是防止参数跨类别解释。四类参数的边界如下：

- **认知参数**：进入 evidence、belief accumulation 或 working-memory decay 的
  机制参数。
- **主观价值/代价参数**：进入 reward，描述时间、努力、遗漏、理解或 deadline
  的主观估值；**不是认知机制参数**。
- **任务条件**：由实验任务施加的预算、可观测性和终止约束。
- **RL 训练超参**：只控制人工 PPO 优化器和 policy network；**绝对不得作为人的
  认知机制解释或推断**。

当前值来自
`sentence_rr/configs/mechanism_v1_{ordinary,time_pressure,smoke}.yaml`。除下文
明确标“仓库继承”的两项外，认知与估值数值都应视为 provisional 或本轮
smoke 标定值，而不是已由人类数据识别出的参数。

## 认知参数

### `CognitiveBoundsConfig`

| 参数 | 定义与公式中的位置 | 当前值 | 来源 | 它不是什么 |
|---|---|---:|---|---|
| `perception_noise_sigma` | READ/REGRESS/SKIP 落点的 additive evidence 用 `e=clip(q+N(0,σ²),0,1)`；preview 用 `σ·skip_noise_multiplier` | 0.1 | **仓库继承**：`step5/modules/rl_envs/sentence_read_v0319/Constants.py:14` 的 `Constants.NOISY_OBS_SIGMA` | 不是动作执行误差、时间成本或记忆容量 |
| `skip_noise_multiplier` | 把 preview 与观测维 4 的 sigma 放大为 `σ_preview=σ·m` | 2.0 | provisional | 不是“跳过概率”，也不是 SKIP reward |
| `memory_capacity_k` | LRU working memory 最多保留最近 `k` 个取得 evidence 的词下标 | 4 | **仓库继承**：`step5/config.yaml:70-71` 的 `short_term_memory.capacity` | 不是 policy 网络宽度、句长或时间预算 |
| `memory_retention_lambda` | 每步对 WM 内且未保护的词乘 `λ` | 0.98 | provisional | 不是 reward discount `gamma`，也不是学习率 |
| `out_of_memory_decay_exponent` | WM 外且未保护的词每步乘 `λ^α` | 3.0 | provisional | 不是“遗忘步数”或 PPO epoch 数 |
| `read_gain` | READ、REGRESS 与 SKIP 落点的 `b←b+g(1-b)e` 中 `g` | 0.8 | provisional | 不是 READ utility 或正确率 |
| `skip_gain` | SKIP 跨过词的同一 belief 更新中 `g` | 0.35 | provisional；v3 网格固定并保留该值 | 不是 SKIP action probability 或时间节省比例 |
| `perceptual_span_words` | 预留可在一次 fixation 中覆盖的词数 | 1 | provisional；schema 在 v1 强制等于 1 | 当前不是可拟合跨度效应；值大于 1 尚未实现 |

附加模式字段 `perception_noise_model` 当前为 `additive_clipped`。它选择
`clip(q+Normal)` 或 logit-Gaussian 采样族；它是认知 observation model 的结构
选择，不是一个数值大小。`logit_gaussian` 的 sigma 在 logit 尺度上，必须另行
标定，不能把 additive 的 0.1 原样复制过去。

### 感知公式和结构零

```text
read:             e = clip(q + Normal(0, σ²), 0, 1)
available preview:e = clip(p + Normal(0, (σm)²), 0, 1)
missing preview:  e = 0, effective σ = 0

logit comparison:
e = sigmoid(logit(clip(q, 10⁻⁶, 1-10⁻⁶)) + Normal(0, σ_logit²))
```

`has_preview=False` 表示没有 candidate，而不是“测得 evidence 恰为零”。当前实现
不会向该零值加噪。`sigma=0` 时也不会调用 RNG。

### 记忆公式和 `protected_index`

```text
for i != protected_index:
    b_i *= λ       if i in WM
    b_i *= λ^α     otherwise
```

`protected_index` 是本步有效空间移动后的游标。READ、SKIP、REGRESS 保护新落点；
STOP 和无效动作传 `None`。LRU 访问与 decay 是认知机制；下面的时间/努力 penalty
不是。

## 主观价值与代价：不是认知机制参数

以下字段都属于 `ValuationConfig`。step reward 为

```text
r_step(a) = -[time_cost_per_ms · duration(a) + effort_cost(a)]
```

terminal reward 为

```text
C = mean(b)
U = mean(1[b < understood_threshold])
O = max(0, time_spent-time_budget)/time_budget
r_T = utility_weight·shape(C)
      - missed_information_cost·U
      - overtime_cost·O
      - deadline_miss_cost·1[truncated_by_time]
```

| 参数 | 定义与公式中的位置 | 当前值（ordinary / time-pressure） | 来源 | 它不是什么 |
|---|---|---:|---|---|
| `time_cost_per_ms` | 把动作持续时间换算为每步主观 penalty | 0.008 / 0.008 | provisional；v3 row 94 保留 | **不是记忆限制**，不控制 WM 或 belief decay |
| `read_effort_cost` | READ 的固定 effort 项 | 0.15 / 0.15 | provisional | 不是感知 gain、噪声或 fixation duration |
| `skip_effort_cost` | SKIP 的固定 effort 项 | 0.10 / 0.10 | provisional | 不是 skip gain 或 skip rate |
| `regression_effort_cost` | REGRESS 的固定 effort 项 | 0.30 / 0.30 | provisional | **不是遗忘**，不改变 `λ`、`α` 或 belief |
| `stop_effort_cost` | STOP 的固定 effort 项 | 0.0 / 0.0 | provisional | 不是 stopping threshold |
| `missed_information_cost` | 乘未达 `understood_threshold` 的词比例 `U` | 15.0 / 15.0 | provisional；v3 row 94 保留 | 不是 memory capacity，也不是对“未读完”固定罚分 |
| `comprehension_utility_weight` | 乘 shaped comprehension `shape(C)` | 100.0 / 100.0 | provisional；v3 row 94 | 不是语言理解能力 |
| `overtime_cost` | 乘相对超时 `O` | 0.5 / 3.0 | provisional；任务相关估值 | 不是 time budget，也不是 processing speed |
| `deadline_miss_cost` | 仅 `truncated_by_time=True` 时一次性扣除 | 5.0 / 5.0 | provisional；T4b2/v3 row 94 | 不是感知、记忆、遗忘或纯 step-limit penalty |
| `understood_threshold` | 定义 `U=mean(1[b_i<threshold])` | 0.3 / 0.3 | provisional | 不是 STOP policy 的 satisficing threshold 0.40 |
| `read_duration_ms` | READ 的 `duration(a)` | 225 / 225 | provisional | 不是实测个人 fixation duration |
| `skip_duration_ms` | 一次 SKIP fixation 跨过词并落到下一词的总动作时间 | 235 / 235 | provisional | 不是每个被跨词 235 ms；也不是 motor noise |
| `regress_duration_ms` | REGRESS 的 `duration(a)` | 275 / 275 | provisional | 不是遗忘强度 |
| `stop_duration_ms` | STOP 的 `duration(a)` | 0 / 0 | provisional | 不是 episode step 数 |

`deadline_miss_cost` 的触发条件必须严格区分：

- 有效 STOP：不触发。
- 只因 `steps>=max_steps` 截断：不触发。
- 因 `time_spent>time_budget` 截断：触发。
- 同一步既超时又达到 step cap：触发，因为真实 deadline 确实错过。

### 理解效用形状与 legacy sigmoid 来源

同属 `ValuationConfig`、但不是用户要求的人类认知边界的字段还有：

| 参数 | 当前值 | 位置与来源 | 它不是什么 |
|---|---:|---|---|
| `comprehension_utility_shape` | `saturating` | `shape(C)`；结构原型见 `step5/.../RewardFunction.py:68-73` | 不是 memory/perception mechanism |
| `comprehension_sigmoid_scale` | 20.0 | sigmoid `1/(1+exp[-scale(C-shift)])`；provisional v3 row 94 | 不是 policy net scale |
| `comprehension_sigmoid_shift` | 0.30 | 同上；provisional v3 row 94 | 不是 `understood_threshold` 或 STOP threshold |

legacy `RewardFunction.py:14-15` 明确保存
`_sigmoid_scale=10.0`、`_sigmoid_shift=0.5`；`:68-73` 是 saturating utility
原型，不过该 legacy 文件当前实际执行的是 `:75-76` 的 linear branch。新模型
重新显式支持 linear/saturating 两支，但**没有直接照搬 shift 0.5**：

- legacy comprehension 是 raw
  `ranked_word_integration_probability` 的几何均值；新旧标量的定义不同。
- 新模型 `C` 是所有词 bounded belief 的算术均值，包含未读 0，并经过增量更新与
  decay。v3 的 train-60 终局 all-read 中位数为 ordinary 0.435804、
  time-pressure 0.374041。
- 因而 0.5 位于不同标度上，不能迁移为相同心理阈值。v3 预注册分数网格在
  240 个组合中选中 row 94 的 shift 0.30、scale 20；证据为
  `artifacts/valuation_calibration/calibration_summary_v3.json`。这是 smoke
  标定，不是人类参数拟合。

## 任务条件

以下属于 `TaskConfig`，描述外部任务，不是被试内部机制：

| 参数 | 定义与公式中的位置 | 当前值（ordinary / time-pressure） | 来源 | 它不是什么 |
|---|---|---:|---|---|
| `time_budget_ms_per_word` | `time_budget=L·budget_per_word` | 600 / 150 | 锁定任务设计 | 不是 processing speed 或记忆参数 |
| `remaining_time_observable` | 决定 observation 维 7 是剩余时间还是常量 1 | false / true | 锁定任务设计 | 不是注意力容量 |
| `stopping_allowed` | STOP 是否有效 | true / true | 锁定任务设计 | 不是 policy 实际停止倾向 |
| `max_steps_per_word` | `max_steps=max(10,round(value·L))` | 3.0 / 3.0 | 实现安全护栏 | 不是人类阅读步数上限 |

完整 `TaskConfig` 还含：

| 参数 | 当前值（ordinary / time-pressure） | 语义 |
|---|---:|---|
| `task_name` | `ordinary_comprehension` / `time_pressure` | 注册任务名称，不是机制 |
| `target_coverage` | null / null | v1 未施加外部 coverage target |
| `overtime_is_truncation` | false / true | 外部 deadline 是否截断 episode |

## RL 训练超参：绝对不得作认知解释

以下字段属于 `TrainingConfig`，只控制 SB3 PPO。它们不进入 evidence、belief、
working memory 或 reward 机制。

| 参数 | 定义/训练位置 | 当前值 | 来源 | 它不是什么 |
|---|---|---:|---|---|
| `learning_rate` | PPO optimizer step size | `3.0e-4` | 当前 smoke 实验设计 | 不是人的学习速度 |
| `gamma` | PPO 对环境 reward 的折扣因子 | 0.99 | 当前 smoke 实验设计 | 不是 `memory_retention_lambda` |
| `n_steps` | 每个并行 env 的 rollout 长度 | 512 | 当前 smoke 实验设计 | 不是阅读 episode 的 cognitive horizon |
| `batch_size` | PPO minibatch 大小 | 256 | 当前 smoke 实验设计 | 不是 WM 容量 |
| `total_timesteps` | 本轮训练交互总量 | 60000 | smoke 上限内的实验预算 | 不是一个人的阅读经验量估计 |
| `num_envs` | 并行环境数 | 8 | 计算配置 | 不是参与者数 |
| `ent_coef` | policy entropy regularization 系数 | 0.01 | 当前 smoke 实验设计 | 不是人的动作/运动噪声 |
| `net_arch` | policy MLP hidden widths | `[64,64]` | 当前配置显式化的 SB3 网络超参 | **绝不是人的认知容量或机制** |
| `policy` | SB3 policy class | `MlpPolicy` | 当前训练实现 | **绝不是人的阅读策略类别** |

其余 `TrainingConfig` 字段同样不是认知参数：

| 参数 | 当前值 | 语义 |
|---|---:|---|
| `algorithm` | `PPO` | 人工优化算法 |
| `seed` | 42 | 计算复现 seed |
| `device` | `auto` | 计算设备选择 |
| `n_epochs` | 5 | 每个 rollout 的 PPO 优化 epoch 数 |

60000 timesteps、8 envs、`[64,64]` 网络和 PPO 只证明 smoke 管线可运行。任何
human parameter inference 都必须排除这些字段。

## 三条禁止混淆

1. **`time_cost` 不是记忆限制。** 它只是在 reward 中把耗时换成主观 penalty；
   记忆限制由 `memory_capacity_k`、`memory_retention_lambda` 和
   `out_of_memory_decay_exponent` 定义。
2. **`regression_effort_cost` 不是遗忘。** 它只改变 REGRESS 的即时 reward；
   遗忘由每步 `decay_step()` 独立执行。
3. **随机 action flip 不是运动噪声。** 把 READ 随机翻成 SKIP 或 REGRESS 只会
   产生离散 action-selection noise，不能表示扫视落点误差。

## Motor/action noise

**motor/action noise = NOT IMPLEMENTED。**

`sentence_rr/mechanisms/motor_noise.py` 只保留接口并抛出
`NotImplementedError("oculomotor landing noise requires a spatial landing representation")`。
原因是当前动作空间只表示 READ/SKIP/REGRESS/STOP 四类决策，没有目标眼跳幅度、
字符坐标或连续/离散空间落点。没有落点表示，就无法定义真实 oculomotor landing
distribution、undershoot/overshoot 或 refixation error。实现也没有添加随机
action flip；在扩展空间表示前，禁止用它冒充运动噪声。
