# T7a S1：all-SKIP 根因定量审计

## 结论

冻结 v1 上，`all_skip` 的平均未折扣 return 为 **36.563505**，`all_read` 为
**35.136018**，净优势 **+1.427487/episode**。主因不是 SKIP 单次更快或更便宜：
SKIP 实为 235 ms、成本 1.98，READ 为 225 ms、成本 1.95。主因是一次合法
SKIP 同时推进两个词位、给跨过词 preview 证据、再给落点词完整 READ 级证据，
从而用近似一次动作成本获得两次 belief acquisition。

本审计严格针对冻结 commit
`30970901429dbded6d8f42c05ec38e24c02b5f96`。源码行号均指向该 commit，
不指向 S2 正在并行改写的工作树版本。

## 口径与配对

- 配置：冻结树的 `sentence_rr/configs/mechanism_v1_smoke.yaml`。
- 样本：locked train split 前 100 个稳定 sentence ID；四策略使用完全相同的
  `(sentence_id, episode_seed)`，episode seeds 为 42–141。
- 策略：`immediate_stop`、`all_read`、`all_skip`、`current_PPO`；PPO checkpoint
  SHA-256 为 `3fe487c19d9a9cec509123bd37b6709cd5e62829443ab83ce0a15482fb2406b8`。
- v1 的 `coverage` 是 `belief > 0` 的词位比例。它不是游标进度，也不是严格的
  信息覆盖量。
- ledger 的 `progress_coverage=(cursor+1)/L`；审计口径的
  `information_coverage=曾经收到 level == "read" 证据的唯一词位数/L`。
  preview 即使更新 v1 belief 也不计入该审计量。该定义见
  `sentence_rr/evaluation/reward_ledger.py:1-13,290-319`，不是 v1 环境内建量。
- `total_return` 是环境的未折扣 return；`gamma=0.99` 的列是额外计算的 PPO
  首步视角折扣估算，不混入 reward 分量账本。

数值总入口是
`artifacts/ideal_reference/all_skip_reward_ledger/summary.json`；逐步实例可在四个
`ledger_<policy>.jsonl` 中按 `episode_index`/`step` 定位。

## 14 问逐项结论

| 问号 | 结论 | 冻结源码位置与原文代码片段 | Ledger 位置与关键数字 |
|---:|---|---|---|
| 1 | **是。** 合法 SKIP 会更新跨过词的 belief；无 preview 或噪声 clip 到 0 时数值可不增加。 | `3097090:sentence_rr/envs/sentence_rr_env.py:253-258,266-272`：`self._sample_event(skipped, level="preview", gain_name="skip_gain")`；`self.beliefs[word_index] = update_belief(...)`。 | `summary.json#/audit_findings/skip_updates_skipped_word`：1,078 个跨词 preview 事件，935 个正更新（86.7347%），mean acquisition `0.240449`、同 step 衰减后 mean net `0.235640`；143 个 evidence=0。实例：`ledger_all_skip.jsonl:1`，词 0 belief `0→0.277201→0.271657`。 |
| 2 | **是，而且是 READ 级更新。** SKIP 落点用 `level="read"` 与 `read_gain`。 | `3097090:sentence_rr/envs/sentence_rr_env.py:259-261`：`self._sample_event(target, level="read", gain_name="read_gain")`。 | `summary.json#/audit_findings/skip_updates_landing_word`：1,078/1,078 落点事件均正更新；mean evidence `0.861651`，mean acquisition `0.689321`。`ledger_all_skip.jsonl:1` 的落点词 1 为 `0→0.8`。 |
| 3 | **落点与普通 READ 同机制且实测几乎相同；跨词 preview 较弱，不相同。** | `3097090:sentence_rr/envs/sentence_rr_env.py:397-421`：READ 取 `ranked_word_integration_probability`、`sigma=perception_noise_sigma`；preview 取 `preview_integration_probability`、`sigma*=skip_noise_multiplier`；二者最终均 `sample_evidence(true_value, sigma, self.np_random)`。 | `summary.json#/audit_findings/evidence_distribution_comparison`。普通 READ vs SKIP 落点 evidence mean 为 `0.861178 vs 0.861651`（差 `+0.000473`）；median `0.974599 vs 0.965430`；p05 `0.194334 vs 0.203530`；p95 均 `1.0`。全部跨词 preview mean `0.686997`；仅有 preview 时 mean `0.783685`，仍低于 READ。 |
| 4 | **对跨过词：否；对整个 SKIP 动作：是。** `has_preview=False` 令跨词 evidence 严格为 0，但同一步仍给落点 READ 证据。 | `3097090:sentence_rr/envs/sentence_rr_env.py:403-413`：`sigma = ... if bool(...["has_preview"][word_index]) else 0.0`；与 `:259-261` 的落点 READ 事件联读。 | `summary.json#/audit_findings/skip_without_preview`：1,078 次合法 SKIP 中 133 次跨过无 preview 词（12.3377%）；133/133 跨词 evidence=0，但 133/133 均有正 landing acquisition，且审计 information coverage 均增加。实例：`ledger_all_skip.jsonl:2`。 |
| 5 | **否，不是直接增加。** 向前移动只改 cursor；v1 coverage/理解由 belief 决定。动作通常通过伴随 evidence 间接增加二者，但并非机械等价。 | `3097090:sentence_rr/envs/sentence_rr_env.py:376-382`：`READ target = self.idx + 1`、`SKIP ... target = self.idx + 2`；`:425-429`：`np.count_nonzero(self.beliefs > 0.0)`、`np.mean(self.beliefs)`。 | `summary.json#/audit_findings/forward_progress_empirical`：4,386 个合法前移动作中有 5 个 v1 coverage 未增、277 个当前 comprehension 未增。`ledger_all_read.jsonl:151` 是明确反例：READ 前进 1，但 evidence=0、coverage 不变。 |
| 6 | **否。** progress 与 v1 `coverage` 是观测中的两个独立量；v1 也没有本审计定义的 `information_coverage`。不过 v1 `coverage` 把任何非零 preview belief 当作 covered，因而会高估严格信息覆盖。 | `3097090:sentence_rr/envs/sentence_rr_env.py:470-480`：观测依次放入 `(self.idx + 1) / self.sentence_len` 与 `self._coverage()`；`:425-426` 定义后者为非零 belief 比例。 | `summary.json#/audit_findings/progress_information_separation/all_skip`：终局 progress `1.000000`、审计 information `0.515071`、v1 非零-belief coverage `0.932467`，三者明确分离。 |
| 7 | **否，不直接使用未观察 q。** terminal comprehension 只取全词 belief 均值，未获得 evidence 的 belief 保持 0；但已获得的 evidence 本身由有右侧上下文泄漏的 q 采样，这是另一层 provenance 问题。 | `3097090:sentence_rr/envs/sentence_rr_env.py:428-429`：`return float(np.mean(self.beliefs))`；`3097090:sentence_rr/envs/reward.py:116-117`：`comprehension = float(np.mean(values))`。 | `summary.json#/audit_findings/immediate_stop`：所选词 raw q mean `0.892043`，但 immediate STOP 的 information coverage 与 terminal C 都是 `0.0`。`ledger_immediate_stop.jsonl:1` 可逐步核对。 |
| 8 | **q 是 evidence sampler 的环境 truth/中心参数，不是 prior、sampled evidence 或 belief。** 代码中三者分开：`true_value(q) → evidence(e) → belief(b)`；数据字段名称容易造成混合语义误读。 | `3097090:sentence_rr/envs/sentence_rr_env.py:397-421`：`true_value = ...ranked_word_integration_probability...` 后 `evidence = sample_evidence(true_value, sigma, ...)`；`3097090:sentence_rr/mechanisms/belief_update.py:13-18`：`b_new = ... evidence`。 | `summary.json#/audit_findings/selected_data` 与 evidence comparison：q mean `0.892043`，实际 READ evidence mean `0.861178`，all-READ terminal belief mean仅 `0.428046`，三者数值不等。 |
| 9 | **否。** q=1 只表示 evidence 中心达到上界；噪声与 gain<1 阻止首次更新成为“完全理解”。 | `3097090:sentence_rr/mechanisms/belief_update.py:8-18`：`b_new = clip(b + gain * (1 - b) * evidence, 0, 1)`；smoke config `:12-13` 给出 `read_gain: 0.8`、`skip_gain: 0.35`。 | `summary.json#/audit_findings/q_equal_1_counterfactual_first_update`：q=1 占 1,832/2,212（82.8210%）；其 READ 首次 acquisition belief mean `0.768489`、max `0.8`。即使 e=1，READ 也仅 `0.8`；preview 为 `0.35`，同 step 衰减后 `0.343`。实例：`ledger_all_read.jsonl:1`。 |
| 10 | READ 每步 **−1.95**；SKIP 每步 **−1.98**，所以 SKIP 单次反而贵 `0.03`（+1.538%）。 | `3097090:sentence_rr/envs/reward.py:40-65`：`reward = -(time_cost + effort)`；smoke config `:27-30,46-47`。 | `summary.json#/audit_findings/action_costs`：READ time `1.8` + effort `0.15`；SKIP time `1.88` + effort `0.10`。 |
| 11 | READ **225 ms**；SKIP **235 ms**。SKIP 多 10 ms（+4.444%），并不更快。 | `3097090:sentence_rr/configs/mechanism_v1_smoke.yaml:46-49`：`read_duration_ms: 225`、`skip_duration_ms: 235`。 | `summary.json#/audit_findings/action_costs` 与每条 ledger 的 `action_duration`。领导给出的 225/235 ms **复核正确**。 |
| 12 | **是，对 PPO 学习目标额外偏好短 episode；但不改变环境 ledger 的未折扣 return。** | `3097090:sentence_rr/configs/mechanism_v1_smoke.yaml:51-60`：`gamma: 0.99`；`3097090:sentence_rr/training/train_ppo.py:107-115`：`PPO(... gamma=cfg.training.gamma, ...)`。 | `summary.json#/audit_findings/discount_effect`：mean steps READ/SKIP=`23.12/12.34`；终端值平均折扣因子=`0.805170/0.893577`，SKIP 高 10.9798%。实际 skip-read 优势由未折扣 `+1.427487` 放大为首步折扣估算 `+5.642104`（多 `+4.214617`）。 |
| 13 | **是，显著助推，但“零信息也足够”不成立。** shift/scale 把中等偏低 C 快速映射到高 utility，压缩 READ 与 SKIP 的终端差。 | `3097090:sentence_rr/envs/reward.py:119-130`：`logit = scale * (comprehension - shift)` 后 sigmoid；smoke config `:34-40`：`scale: 20.0`、`shift: 0.30`。 | `summary.json#/audit_findings/satisficing`：10%→90% utility 的 C 区间仅 `[0.190139,0.409861]`；all-SKIP C mean/median=`0.344667/0.340583`，79/100 达 shift，median 对应 69.246% 满额 utility；其平均 terminal utility `66.964695`，保留 all-READ 的 80.7558%。但 immediate STOP 净回报仍 `−14.752738`。 |
| 14 | **优势由 step cost 节省产生，terminal 项总体反对 SKIP。** 时间 `+18.5416` 与 effort `+2.1560` 共给 `+20.6976`；较低 utility 与更多 missed cost 合计 `−19.2701`；净 `+1.427487`。deadline/overtime 均为 0。 | `3097090:sentence_rr/envs/reward.py:56-65,130-152`：`step_reward = -(time+effort)`；`reward = utility - missed_penalty - overtime_penalty - deadline_miss_penalty`。 | `component_decomposition.csv:3-4` 与 `summary.json#/all_skip_minus_all_read`；完整表见下节。严格分量和误差 `1.47e-14`。 |

## Evidence 分布实测

下表均来自同批 100 句。`acquisition` 是 evidence 进入 v1
`update_belief()` 后、该 step memory decay 前的 belief 增量。

| 事件 | n | evidence mean | p05 | median | p95 | acquisition mean |
|---|---:|---:|---:|---:|---:|---:|
| all-READ direct READ | 2,212 | 0.861178 | 0.194334 | 0.974599 | 1.000000 | 0.688942 |
| all-SKIP landing READ | 1,078 | 0.861651 | 0.203530 | 0.965430 | 1.000000 | 0.689321 |
| all-SKIP crossed preview（含缺失） | 1,078 | 0.686997 | 0.000000 | 0.844026 | 1.000000 | 0.240449 |
| all-SKIP crossed preview（仅 `has_preview=True`） | 945 | 0.783685 | 0.201444 | 0.901872 | 1.000000 | 0.274290 |

来源：`summary.json#/audit_findings/evidence_distribution_comparison`。

### 对“约高 35%”粗算的纠正

- 实际 sampled acquisition rate：READ `0.688942/225 = 0.00306197/ms`；
  SKIP `(0.240449+0.689321)/235 = 0.00395647/ms`，高 **29.2133%**。
- 只用 q 均值、计入缺 preview 的结构 0：READ `0.00317171/ms`；SKIP
  `0.00414728/ms`，高 **30.7584%**。
- 若忽略 12.34% 的缺 preview crossing，才得到 `0.00430225/ms`，比 READ
  高 **35.6446%**。

所以领导的 0.00316 vs 0.00426 粗算方向正确；严格纳入缺 preview 与 clipping
后的本批实测应改为 **0.003062 vs 0.003956，+29.21%**。这里的 rate 是解释
v1 reward 的 belief acquisition rate；它不是审计口径的 `information_coverage`。

## all-SKIP vs all-READ reward 分量

单位为每 episode 的 100 句均值；“贡献”是 `all_skip - all_read`，正数有利于
all-SKIP。

| 分量 | all-READ | all-SKIP | 对 all-SKIP 优势的贡献 |
|---|---:|---:|---:|
| time penalty | −39.816000 | −21.274400 | **+18.541600** |
| effort penalty | −3.318000 | −1.162000 | **+2.156000** |
| comprehension utility | +82.922484 | +66.964695 | **−15.957789** |
| missed-information penalty | −4.652466 | −7.964790 | **−3.312324** |
| overtime penalty | 0.000000 | 0.000000 | 0.000000 |
| deadline-miss penalty | 0.000000 | 0.000000 | 0.000000 |
| **step reward 小计** | **−43.134000** | **−22.436400** | **+20.697600** |
| **terminal reward 小计** | **+78.270018** | **+58.999905** | **−19.270113** |
| **total return** | **+35.136018** | **+36.563505** | **+1.427487** |

原始均值与 100-episode totals 在
`artifacts/ideal_reference/all_skip_reward_ledger/component_decomposition.csv:3-4`。

## 根因排序

1. **主因：SKIP 的双证据 + 两词位转移。** 一次 SKIP 用一份动作成本同时更新
   crossed preview 与 landing READ belief，且 cursor `+2`。这令每个 movement
   action 的 mean acquisition 从 READ 的 `0.688942` 升到 `0.929770`；平均总步数
   从 `23.12` 降到 `12.34`（−46.6263%），最终产生 `+20.6976` 的 step-cost
   优势。源码证据在冻结 env `:253-261,376-382`；逐步证据见
   `ledger_all_skip.jsonl:1`。
2. **次因：satisficing sigmoid 压缩理解差。** all-SKIP 的 C 比 all-READ 低
   `0.083379`，但 shift `0.30` / scale `20` 仍让它保留 80.7558% 的平均
   terminal utility。否则 terminal 损失会更强地抵消省下的动作成本。
3. **次因：q/preview 分布高度顶格。** 100 句中 READ q 有 82.8210% 恰为 1；
   可用 preview q 有 70.7605% 恰为 1，只有 12.0253% 词没有 preview。高边界
   质量使两份证据通常都很强。注意 additive clipping 会把顶格 q 的均值向下拉，
   所以这是助推项，不应表述为额外“证据奖金”。
4. **次因：`gamma=0.99` 给训练目标额外短程偏好。** 它把实测 skip-read 差从
   未折扣 `+1.4275` 放大到首步折扣估算 `+5.6421`。它解释 PPO 为什么更容易
   学到退化 SKIP，但不是环境未折扣 return 的组成分量。

明确排除的假说：SKIP 并不更快或单次更便宜；progress 不直接进入 terminal
comprehension；raw q 不直接进入 terminal reward；q=1 不会直接把 belief 设为 1；
本 ordinary smoke 配置的 overtime/deadline 分量对 all-SKIP 优势均为 0。

## 当前 PPO 的退化形态

`current_PPO` 在 100 句中给出 1,391 次 SKIP 与 100 次 STOP，没有 READ 或
REGRESS；其中 1,040 次 SKIP 合法、351 次非法，invalid action rate 为
23.5412%。其平均 return 仅 **14.334648**，远低于无非法动作的固定 all-SKIP
**36.563505**。因此“移动动作全为 SKIP”与“当前 checkpoint 达到固定 all-SKIP
回报”不是同一件事。来源：`summary.json#/policies/current_PPO`；非法动作实例见
`ledger_current_PPO.jsonl:17`。

## 严格求和与产物

逐 episode 自检公式：

```text
fsum(all step_reward) + fsum(all terminal_reward) == final total_return
```

- 400/400 episodes 通过，容差 `1e-9`。
- 最大 `|step + terminal - total| = 9.947598300641403e-14`。
- 最大 signed-component 求和误差同为 `9.947598300641403e-14`。
- all-SKIP 优势分量和误差为 `1.4654943925052066e-14`。
- 四策略 sentence/seed 配对检查通过。

机器结果见 `summary.json#/strict_sum_check` 与
`summary.json#/paired_batch_check`。产物完整清单：

- `ledger_immediate_stop.jsonl`：100 行；
- `ledger_all_read.jsonl`：2,312 行；
- `ledger_all_skip.jsonl`：1,234 行；
- `ledger_current_PPO.jsonl`：1,491 行；
- `component_decomposition.csv`：四策略的各分量均值与总和；
- `summary.json`：配对元数据、分布、14 问定量入口、SHA-256 与严格求和结果。
