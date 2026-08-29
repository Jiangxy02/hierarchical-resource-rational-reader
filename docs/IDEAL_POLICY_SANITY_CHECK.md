# T7a S4d：全 READ 塌缩的定向诊断

最终结论：**可观测性 PASS，选择性 PASS，三 seed 一致率稳健性 NOT READY**。
技术领导提出的首要怀疑被推翻：现有 `srr-obs-v2` 已在动作前提供下一词的 causal
preview quality，经同一感知噪声通道形成 observation index 5；它不是 legacy 双向 q。
最终三 seed 都不再是全 READ，且无 preview 词均 READ 144/144，但 seed 42/44 的
micro exact 一致率分别只有 80%/85%，仍低于 90% 门槛。因此不能进入后续认知边界
或人类拟合阶段。

## S4d 步骤 1：可观测性判定

在 `ideal_rational_reader.yaml` 的 300 个真实 processed-data 句子上，逐句 reset，
在每个下一词决策前记录真实 observation，再用 READ 前进以枚举每个词一次。共采集
6589 个状态（train 3896、validation 1361、test 1332），超过 2000 状态要求。

v2 十维观测的实际语义如下；v1 的 `(9,)` 定义和实现均未修改。

| index | v2 语义 | 取值来源 |
|---:|---|---|
| 0 | cursor position | `clip((idx+1)/sentence_len)` |
| 1 | frontier coverage | `count(ever_reached)/sentence_len` |
| 2 | information coverage | task-weighted acquired information |
| 3 | current belief | cursor 处 posterior；句首前为 0 |
| 4 | previous belief | `previous_cursor_idx` 处 posterior；无则 0 |
| **5** | **next preview signal** | `preview_strength × sample_evidence(q, sigma)`；q 来自 `preview_quality_source`；无 preview 或越界严格为 0 |
| 6 | posterior mean | task-weighted posterior mean |
| 7 | minimum reached information | reached 词的最小 acquired information；空集为 1 |
| 8 | remaining time | 本配置不可观测，固定为 1 |
| 9 | step fraction | `steps/max_steps` |

当前 `preview_quality_source=length_frequency_causal_placeholder`、
`preview_strength=0.75`、`sigma=0`，所以有 preview 时 `obs[5]=0.75q`；无 preview
时 usable q 为 0，且 RNG 不被调用。浮点观测强制转换后的最大恒等误差仅
`2.98e-08`。

| 统计量 | 数值 |
|---|---:|
| `obs[5]` min / median / mean / max | 0 / 0.266778 / 0.334822 / 0.680896 |
| 唯一值数 | 1452 |
| 众数 | 0（784/6589=11.90%，全部是无 preview） |
| 挤在 1.0 的比例 | 0 |
| `obs[5]` 与 raw source q 相关 | 0.951419 |
| 仅有 preview 状态与 raw q 相关 | ≈1.0 |
| 与 effective q（无 preview 记 0）相关 | ≈1.0 |
| 对 exact-optimal SKIP 的 ROC AUC | **1.0** |

理论阈值为 `q*=0.5997666667`，等价 observation 阈值为 `0.75q*=0.449825`。
因此该观测完美排序 exact READ/SKIP 标签，信息充分；未升级到 v3，也未改变 v1。
完整证据见 `artifacts/ideal_reference/ideal_rational/observability_diagnosis.json`。

## S4d 步骤 2--4：训练排查与最终三 seed

原 S4c 配置的策略概率已经随 q 正向变化，但没有跨过 READ/SKIP argmax。S4d 在
`≤300000` 和 `[64,64]` 约束内扫描 `learning_rate`、`n_steps`、`n_epochs`、
`ent_coef`，还检查了固定高率、线性冷却和短高率后低率精修。关键事实是：更长训练
不单调改善，且不同 seed 的有效 checkpoint 窗口不重合。按 exact micro 逐 seed
挑 checkpoint 会污染验收，因此没有这样做。

最终采用唯一能让三个 seed 在同一配置下都保持非退化选择性的公共设置：

```yaml
learning_rate: 5.0e-3
n_steps: 256
n_epochs: 10
ent_coef: 0.01
total_timesteps: 20480
device: cpu
net_arch: [64, 64]
```

全 60 个 test 句、每句恰一次的确定性 masked rollout：

| seed | READ / SKIP / REGRESS | read rate | skip rate | q mean：READ / SKIP | Δmean | Cohen's d | 无 preview READ | 经验 q 阈值（Δ理论） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 698 / 644 / 10 | 52.01% | 47.99% | 0.2152 / 0.7741 | 0.5588 | 3.989 | 144/144 | 0.40595（-0.19382） |
| 43 | 740 / 592 / 0 | 55.56% | 44.44% | 0.2306 / 0.8020 | 0.5715 | 4.369 | 144/144 | 0.47263（-0.12714） |
| 44 | 849 / 483 / 0 | 63.74% | 36.26% | 0.2759 / 0.8514 | 0.5755 | 3.951 | 144/144 | 0.69158（+0.09181） |

read/skip rate 的分母是 forward READ+SKIP；seed 42 的 10 次 REGRESS 另列，不偷换
分母。三 seed 的经验一维阈值拟合准确率分别为 98.08%、97.90%、98.48%，说明它们
确实按 q 选择，但切分点跨 seed 漂移明显。分布图在
`artifacts/ideal_reference/ideal_rational/decision_thresholds.png`，逐 bin 计数、
四分位数与 pooled 结果在 `selectivity_analysis.json`。

状态级 exact 一致率：

| scope | seed 42 | seed 43 | seed 44 | 阈值 |
|---|---:|---:|---:|---:|
| 六个原 micro task | 16/20 = **80%** | 19/20 = **95%** | 17/20 = **85%** | 90% |
| 真实 L=2..8 fixture | 39/42 = **92.86%** | 42/42 = **100%** | 38/42 = **90.48%** | 90% |

所有训练和全 test rollout 的 `invalid_action_rate=0`，三份 checkpoint 均成功重载，
frontier coverage 均为 100%。exact gate 按最终 YAML 哈希重跑，仍是 14/14 PASS；
80 条 solver/environment 对齐的最大逐步和总误差均为
`1.7763568394002505e-15`。三份 run manifest 均记录同一个新 gate SHA。

最终判断为 **NOT_READY**：可观测性和选择性已经解决，但只有 seed 43 同时通过
micro 与长句两个 90% 门槛。最可能的剩余问题是 PPO advantage/value 学习对 seed
与句长分布敏感，导致经验阈值从 0.406 漂到 0.692；增加步数还会回到全 READ 或
反向阈值。下一步应先按 q 和句长审计 advantage，使用不含六个 gate fixture 的
length-stratified validation，再研究 `target_kl/clip_range`、`gae_lambda` 和 value
loss balance；禁止按 seed 使用 exact gate 标签挑 checkpoint。

## S4d 完整回归

命令：

```text
/home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/.conda-envs/nhb_reader/bin/python -m pytest sentence_rr/tests -v
```

结果：`163 passed in 27.52s`。既有 160 项全部继续通过，新增 3 项只验证评估器的
经验阈值、空组语义和 Cohen's d 方向；本轮没有改变 observation schema 断言。
完整原文在 `artifacts/ideal_reference/ideal_rational/pytest_full.txt`。

## S4d 问题与错误原文

- 首次误把用户给出的 `$PY` 当作已导出的 shell 变量：
  `/bin/bash: line 1: -: command not found`；改用解释器绝对路径后恢复。
- 环境没有 jq：`/bin/bash: line 42: jq: command not found`；改用 Python 读取 JSON。
- 训练时反复出现 Gymnasium 弃用警告：
  `WARN: env.action_masks to get variables from other wrappers is deprecated and will be removed in v1.0`；
  这是 wrapper API 警告，mask 仍生效，所有 invalid-action 统计为 0。
- 一次中间统计把 REGRESS 后重复访问按动作次数计入，出现逻辑上错误的 145/144；
  最终实现改为 `(seed, sentence_id, word_index)` 唯一词计数，并由测试与最终 JSON
  确认三 seed 均为 144/144。

以下 S4c 内容作为历史基线保留。

# T7a S4c：句长标度诊断、per-word 修复与训练复核（历史）

最终结论：**精确环境 PASS，学习策略 NOT READY**。S4b 将 rational 三 seed 的
全 SKIP + 过早 STOP 归为训练失败，这个归因被长句精确诊断推翻：在旧的均值效用
下，从 L=6 起代表性真实 fixture 的最优序列已经不含 READ；L≈22 时 READ 被严格
支配，真实最优是 0--2 次 SKIP 后 STOP。修成 `per_word` 后，A1--A4、B1--B10
十四项全部通过，L=6/7/8 的 exact 策略均混合 READ 与 SKIP，L=2..8 的最优 skip
比例宽度为 `1/6`。但是重训的 42/43/44 三个 300000-step checkpoint 又一致收敛
为全 READ，micro exact 一致率只有 75%，长句一致率只有 61.9%，所以不能进入认知
边界或人类拟合阶段。

## S4c 步骤 1：均值效用的句长塌缩

诊断使用七个独立的真实连续词窗，长度分别为 2--8。每个词窗保留源数据的
`words`、`length`、`log_frequency`、`has_preview`，并用 rational 配置实际使用的
`length_frequency_causal_placeholder` 计算 preview quality。七个词窗来自七个不同
句子；完整来源、offset、数据 SHA-256 与精确分数在
`artifacts/ideal_reference/exact_solver/length_scaling_diagnosis.json`。

旧 S4b 参数下，`V* - V(policy)` 的长度曲线如下：

| L | 精确最优动作序列 | all-SKIP gap | all-READ gap |
|---:|---|---:|---:|
| 2 | READ, SKIP, STOP | 35.624935 | 4.426046 |
| 3 | SKIP, READ, READ, STOP | 21.096369 | 9.206880 |
| 4 | READ, SKIP, READ, SKIP, STOP | 12.652546 | 24.748347 |
| 5 | SKIP, SKIP, READ, SKIP, SKIP, STOP | 1.124935 | 35.943989 |
| 6 | SKIP × 6, STOP | **0** | 58.145704 |
| 7 | SKIP × 7, STOP | **0** | 79.423068 |
| 8 | SKIP × 7, STOP | 3.400010 | 105.625534 |

L=8 的 literal all-SKIP gap 不为零，是因为最后一个无 preview 词连 SKIP 都不值，
所以最优策略提前一词 STOP；这不是 READ 恢复。这里“全 SKIP”应准确理解为 S4b
观察到的退化类：只要移动就选 SKIP，并且过早 STOP，而不是保证扫完整句。

旧参数的资源成本为：

```text
READ = 225 × 0.111667 + 0.15 = 25.275075
SKIP =  30 × 0.111667 + 0.05 =  3.400010
READ 相对 SKIP 多花              = 21.875065
```

等权 L=22 句子中，一个词无论从零还是 preview 升到 full，理解效用加 missed-cost
的最大改善都不超过 `(100+15)/22 = 115/22 = 5.227273`，严格小于 21.875065；
REGRESS 成本 28.21675 也严格大于这个上界。READ 与 SKIP 到达同一前向 cursor，
REGRESS 也不解锁任何不可直接到达的前向状态，故可精确删去 READ/REGRESS，再枚举
23 个 SKIP-prefix + STOP 序列。train split 中 7 个恰为 L=22 的真实句，最优 prefix
长度分别为 `0,1,0,0,2,0,0`，全部无 READ；完整 all-SKIP 反而落后 25.14--51.25。

因此技术领导的反假设为 **SUPPORTED_WITH_NUANCE**：S4b 的训练失败归因被推翻，
根因是均值理解效用让单词价值按 1/L 衰减、动作成本却固定的环境标度缺陷。

## S4c 步骤 2：per-word 修复与 14 项 gate

`ValuationConfig.comprehension_utility_mode` 新增两种严格模式：

- `mean`：旧语义，仍是默认值；既有 v1 和 `ideal_accuracy_sanity` 不变。
- `per_word`：线性效用为
  `comprehension_utility_weight_per_word × Σ(w_i·a_i)`，不除以句长。

`per_word` 与 saturating 组合因语义未定义而被 schema 拒绝。rational 最终参数是：

| 参数 | S4b mean | S4c per_word |
|---|---:|---:|
| `comprehension_utility_mode` | mean | per_word |
| `comprehension_utility_weight` | 100 | 保留但不激活 |
| `comprehension_utility_weight_per_word` | 不适用 | 2.0 |
| `time_cost_per_ms` | 0.111667 | 0.00513 |
| `understood_threshold` | 0.45 | **0.45（未降低）** |

新标定下 READ 相对 SKIP 的资源差是
`195×0.00513 + 0.10 = 1.10035`。配合每词效用 2，preview quality 决策临界点约
0.59977，紧邻但略低于原先的 q=0.60 理解阈值；没有 READ bonus、SKIP penalty、
逐词或逐句长 if-else。

最终 `gate.json` 为 14/14 PASS，80 条 solver/environment 对齐轨迹的最大逐步误差
和最大总误差均为 `1.7763568394002505e-15`。新增两项：

- **B9 PASS**：L=6/7/8 的 all-SKIP 与 all-READ gap 都严格大于零，所有精确最优
  序列都同时含 READ 和 SKIP。
- **B10 PASS**：L=2..8 skip 比例为
  `1/2, 1/3, 1/2, 2/5, 1/2, 3/7, 1/2`；区间 `[1/3,1/2]`，宽度
  `1/6≈0.1667 ≤ 0.25`。

`ideal_accuracy_sanity.yaml` 未修改，SHA-256 仍为
`aee9fb4e8330564ba33d6085c33b6b008f78997a0d8d46c94051bc012d651707`。

## S4c 步骤 3：三 seed 重训与失败排查

三次正式训练均为 MaskablePPO、`net_arch=[64,64]`、300000 steps；训练和 checkpoint
重载评估 invalid action 均为 0，曲线无 NaN/Inf。训练 CLI 的 5 个 train 句评估为：

| seed | skip rate | regression rate | comprehension | mean return | 首/末训练回报 |
|---:|---:|---:|---:|---:|---:|
| 42 | 0 | 0 | 1.0 | 11.9669 | -13.4876 / 14.6452 |
| 43 | 0 | 0 | 1.0 | 13.77585 | -13.4372 / 13.7807 |
| 44 | 0 | 0 | 1.0 | 14.1933 | -13.0194 / 14.4938 |

完整 60 个 test 句、每句恰一次的确定性评估中，每个 seed 都是 READ 1332、SKIP 0、
REGRESS 0、STOP 60、invalid 0。无 preview 词 READ 为 144/144=100%。由于 SKIP
组 n=0，preview quality 对比只能如实报告：READ 组 n=1332、mean=0.484563、
median=0.408770；SKIP 组 mean/median 均未定义，均值差与 Cohen's d 也未定义，
不能写成“差异不显著”。

状态级 exact 一致率：

| scope | seed 42 | seed 43 | seed 44 | 阈值 |
|---|---:|---:|---:|---:|
| 六个原 micro task | 15/20 = 75% | 15/20 = 75% | 15/20 = 75% | 90% |
| 真实 L=2..8 fixture | 26/42 = 61.9% | 26/42 = 61.9% | 26/42 = 61.9% | 90% |

观测充分性审计确认 v2 observation index 5 在动作前给出下一词 preview signal；seed 42
的 `P(SKIP)` 随 signal 增加而从约 0.099 升至 0.169，但始终未超过 `P(READ)`。
两次不写正式 checkpoint 的 seed-42 探针也未修复：

- `n_steps=256, n_epochs=10, ent_coef=0.05, 150k`：micro 70%，长句 59.5%。
- `n_steps=512, n_epochs=10, ent_coef=0, 150k`：micro 75%，长句 61.9%。

正式训练已经用满 300000-step 上限，故不再加步数。最佳判断是：环境 exact 真值已
修好，但小型 MaskablePPO 没学到幅度较小的 preview-conditioned SKIP 优势，收敛到
安全的全 READ；简单 entropy、rollout 和 epoch 调整不足以修复。最终状态为
**NOT_READY**，不能把 exact gate PASS 包装成 learned policy PASS，更不能声称等同
于人类策略。

## 历史 S3b 记录（已由 S4c 的 per-word 结论取代）

以下内容保留 S3b 的 mean-utility 临界点审计，便于复现为何旧 gate 会在短任务上
通过。这里的“最终标定”只指当时的 S3b 历史状态，不再是当前 rational 配置。

## 求解和扫描口径

`sentence_rr/evaluation/exact_solver.py` 的状态仍为
`(cursor, information_levels, ever_reached_bitmap, steps, time_ticks)`；信息格严格为
`{0,1,2}`，时间为 5 ms tick。所有配置量、step cost、终端效用、Bellman 值、
动作 gap 和临界点均使用 `fractions.Fraction`。浮点只用于真实环境对齐和 JSON 的
辅助十进制字段。

S3b 新增的扫描不是从浮点网格“猜”阈值：

- `time_cost_per_ms` 先用精确 Fraction 点夹住 READ/SKIP 翻转，再由同一 Bellman
  仿射段的两个精确 gap 求交点，并在交点及其两侧 `1/1000000` 重新完整求解。
- `preview_strength` 的合法域是 `[0,1)`。合法域没有翻转；为说明距离，还在不写入
  config、不进入环境的纯 ExactProblem 上外推。扫描先以 0.001 Fraction 网格找到
  同一后续策略内的局部区间，再求精确交点并复算 tie。
- `understood_threshold` 在 `[0,1]` 上逐段扫描，明确检查 preview 信息值 `9/16`
  两侧的不连续性。

完整逐点 Q 值、最优序列、终局信息格和其余五任务策略在
`artifacts/ideal_reference/exact_solver/critical_point_scan.json`。

## 三个旋钮的临界点

`one_valid_preview` 的目标词 `seen` 位于 index 0：preview quality 为 `3/4`，
`preview_strength=3/4`，所以 SKIP 获得 `9/16` 信息；两个词权重均为 1。把该词
留在 preview 而不是读满的线性理解损失为

```text
100 × (1 - (3/4 × 3/4)) / 2 = 175/8 = 21.875
```

这验证了技术领导的结构判断；其约 17.08 的示例对应 3 词、q=0.65，而这个实际
fixture 是 2 词、q=0.75，所以任务特定的精确损失是 21.875。

| 单旋钮 | S3 审核态（READ effort 1.10） | effort 回退态（READ effort 0.15） | 合法域内能否翻转 |
|---|---:|---:|---|
| `time_cost_per_ms` | `833/7800` = 0.1067948718 | `67/600` = 0.1116666667 | 能；低于阈值 READ，阈值 tie，高于阈值 SKIP |
| `preview_strength` | 外推 `4739/3750` = 1.2637333333 | 外推 `2417/1875` = 1.2890666667 | 不能；两者都超过严格上界 1 |
| `understood_threshold` | 无交点；preview hinge 为 `9/16` | 同左 | 不能 |

时间阈值的直接推导也与完整 DP 一致。S3 审核态 READ 相对 SKIP 多花 effort
`1.10-0.05=1.05`，故

```text
t* = (175/8 - 21/20) / (225 - 30) = 833/7800
```

回退 effort 后差为 `0.15-0.05=0.10`，故

```text
t* = (175/8 - 1/10) / 195 = 67/600
```

`preview_strength` 在合法极限 1 仍不足以补偿理解损失；表中大于 1 的值只是明确
标为 infeasible 的数学外推，不曾写入配置。`understood_threshold` 降到 `9/16`
及以下不会改变 payoff，因为 `9/16` 本来就高于最终阈值 `9/20`；升到 `9/16`
以上只会引入 missed-information penalty。完整 Q 求解会让 SKIP 后追加 REGRESS 来
避开该 penalty，因此最佳初始 SKIP 相对 READ 始终仍低 `21/25`，没有翻转。

灵敏度结论：三个单旋钮中只有时间成本在合法域内可达，但它不是小扰动。审核态
阈值是原 0.008 的约 13.35 倍，effort 回退态阈值是约 13.96 倍。

## 临界点处其余任务与 sanity 对照

在审核态精确时间阈值 `833/7800`、保留 275 ms REGRESS 时，六任务为：

| micro task | 精确阈值处全部最优序列 |
|---|---|
| `single_word_no_preview` | READ, STOP |
| `three_all_relevant` | SKIP, READ, READ, STOP |
| `one_valid_preview` | READ, READ, STOP；SKIP, READ, STOP（精确 tie） |
| `one_missing_preview` | READ, READ, STOP；READ, SKIP, STOP（首个无 preview 词始终 READ） |
| `one_low_relevance` | READ, SKIP, READ, STOP |
| `skip_then_regress` | READ, SKIP, READ, STOP |

没有任务退化为 immediate STOP 或 all-skip，B2/B8 的无 preview 词仍然 READ。
但 275 ms REGRESS 在该时间价格下已无任何严格 B3 witness；这不是被隐藏的细节，
而是最终标定必须另处理的约束。

`ideal_accuracy_sanity.yaml` 未修改，SHA-256 仍为
`aee9fb4e8330564ba33d6085c33b6b008f78997a0d8d46c94051bc012d651707`，其
`time_cost_per_ms=0`。扫描实测六个 sanity fixture 的最优值仍全部为 100，A1--A4
全部为 true。因此 rational 时间扫描对 sanity 完全无影响。

## 最终标定

| 参数 | S3 审核态 | S3b 最终 | 说明 |
|---|---:|---:|---|
| `time_cost_per_ms` | 0.008 | 0.111667 | 比回退态精确 tie `67/600` 高 `1/3000000`，使 B7 严格而非并列 |
| `read_effort_cost` | 1.10 | **0.15** | 完整回退到原值 |
| `regression_effort_cost` | 1.25 | **0.30** | 完整回退到原值 |
| `skip_effort_cost` | 0.05 | 0.05 | 不变 |
| `preview_strength` | 0.75 | 0.75 | 不变；保持 S2 锁定回归 |
| `understood_threshold` | 0.45 | 0.45 | 不降低理解要求 |
| `regress_duration_ms` | 275 | 250 | 5 ms 格上恢复 B3 的最小改动；255 ms 仍无 witness |

正式尝试按追加顺序保存在 `tuning_log.jsonl`：先只回退 effort（B1/B6/B7 失败），
再提高 time cost 且保留 275 ms REGRESS（B3 失败），最后把 REGRESS 降至 250 ms。
最终 B3 witness 的严格优势为 `1399/12000 ≈ 0.1165833`；这是距离 255 ms 失败点
最近的 5 ms 格解。

## 最终六个 rational micro task

所有任务的最优序列均唯一。gap 定义为 `V* - V(policy)`。

| micro task | 精确最优值 | 唯一最优序列 | all-read gap | all-skip gap |
|---|---:|---|---:|---:|
| `single_word_no_preview` | `2988997/40000` | READ, STOP | `0` | `18624987/200000` |
| `three_all_relevant` | `1226869/37500` | SKIP, READ, READ, STOP | `5125039/600000` | `3874961/300000` |
| `one_valid_preview` | `9889983/200000` | **SKIP**, READ, STOP | `13/200000` | `7124987/200000` |
| `one_missing_preview` | `9889983/200000` | **READ**, SKIP, STOP | `13/200000` | `7124987/200000` |
| `one_low_relevance` | `5723729/131250` | READ, SKIP, READ, STOP | `81625273/4200000` | `10624961/300000` |
| `skip_then_regress` | `1133119/37500` | READ, SKIP, READ, STOP | `3625039/600000` | `3124961/300000` |

## 十二项命题

- **A1 PASS**：sanity `single_word_no_preview` 初态唯一最优动作 READ。
- **A2 PASS**：sanity `three_all_relevant` 的所有最优终局信息格均为 `(2,2,2)`。
- **A3 PASS**：同一 sanity 任务 all-skip 不在最优集合。
- **A4 PASS**：同一 sanity 任务 immediate STOP 不在最优集合。
- **B1 PASS**：最终有五个有效且达到阈值的 preview SKIP witness，包括
  `one_valid_preview.seen`。
- **B2 PASS**：`one_valid_preview.opaque` 无 preview，在唯一最优序列中 READ，所有
  最优终局均为 full。
- **B3 PASS**：`skip_then_regress` 的可达状态
  `cursor=1, info=(1,2,2), steps=4, time=535 ms` 上，
  `Q(REGRESS)=287133/4000`，最佳非 REGRESS 为 `215/3`，严格优势
  `1399/12000`。
- **B4 PASS**：`three_all_relevant` 在最优前缀 `SKIP, READ, READ` 后所有词均达到
  threshold；`Q(STOP)=260/3`，严格高于 `Q(REGRESS)=701399/12000`。
- **B5 PASS**：六个 rational task 的 all-skip 全部严格次优。
- **B6 PASS**：存在最优 SKIP，且五个任务的 all-read gap 为正；不是动作偏置导致
  的全读或全跳退化。
- **B7 PASS**：`one_valid_preview.seen` 两词权重同为 1，唯一初始最优动作 SKIP，
  终局仍保持 preview level 1；相对 READ 严格优势 `13/200000`。只移除该词 preview
  后唯一初始最优动作变 READ，READ 优势 `1268337/200000`。
- **B8 PASS**：`one_missing_preview.opaque` 无 preview，唯一初始最优动作 READ，
  相对 SKIP 严格优势 `1268337/200000`，终局 level 2。

机器可读证据见 `checks_evidence.json`。

## 对齐、门禁与哈希

求解器与真实环境仍对齐 38 条轨迹、104 个逐步 reward：

- 最大逐步绝对误差：`7.105427357601002e-15`
- 最大总 return 绝对误差：`1.0658141036401503e-14`
- 容差：`1e-12`
- 结果：38/38 轨迹通过，104/104 逐步 reward 通过

`gate.json`：

- `pass=true`
- `b7_satisfied=true`
- `reason="All twelve exact-policy propositions, including preview-driven B7 and no-preview B8, and all solver/environment per-step alignment checks passed."`
- solver `t7a-exact-fraction-dp-v2`
- `ideal_accuracy_sanity.yaml` SHA-256：
  `aee9fb4e8330564ba33d6085c33b6b008f78997a0d8d46c94051bc012d651707`
- `ideal_rational_reader.yaml` SHA-256：
  `e9b463d839be77a9b3c23c6acc5b1a859db43df766b7a8bb811ee5eba40fda38`

## 科学解释与边界

扫描不支持“只要 preview 有效，低时间成本的无约束理想读者就应跳读”这一说法。
在原 `time_cost_per_ms=0.008` 下，读满带来的线性理解收益远大于 195 ms 的节省，
所以全读关键词是该效用函数下的理性结果。这是模型给定效用标度后的**条件性科学
结论**，不是对人类阅读的无条件事实。

同时，时间效用换算、线性 coverage 和 0.111667 的“合理性”都没有行为数据标定，
所以 13.96 倍调整也暴露了**建模限制**：模型能证明哪个动作优化其定义的目标，却
不能仅凭内部门禁证明该目标的量纲对应真实普通阅读。若 §六 B 指普通、低时间压力
阅读，则需要加入有根据的认知限制、饱和效用或机会成本；若允许明确的强时间压力，
当前无认知限制模型已经可以满足 B7。这里选择后者通过门禁，并在所有产物中保留该
限定，不把它伪称为小参数修正。

没有修改 `ideal_accuracy_sanity.yaml`，没有降低 `understood_threshold`，没有调整
micro task 权重，也没有加入 READ bonus、SKIP penalty 或按词 if-else。
