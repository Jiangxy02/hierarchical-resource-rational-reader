# 开放问题与收尾状态

分类含义：

- `FIXED_THIS_ROUND`：本轮已修复，但仍给出防回归动作。
- `BLOCKING_FULL_TRAINING`：进入更长训练前必须处理或形成明确诊断。
- `BEFORE_HUMAN_PARAMETER_FITTING`：在解释或拟合人类参数前必须解决。
- `FUTURE_EXTENSION`：当前 v1 明确未实现的能力。

每条均区分“现状”“证据”“下一步”；未解决项不会写成“不需要处理”。

## FIXED_THIS_ROUND

### 1. Legacy `PPO.load` 曾重置 RNG，使 `--seed` 失效

- **现状**：已修复。runner 先加载 checkpoint，再调用
  `model.set_random_seed(cli_seed)`，最后重设 Python/NumPy/Torch/CUDA RNG 并
  同步 `model.seed`。seed 42–46 的输出不再逐字节相同，同一 seed 可重复。
- **证据**：
  `sentence_rr/legacy/run_legacy.py`、
  `sentence_rr/tests/test_legacy_checkpoint.py`；
  `artifacts/legacy_reproduction_seedsweep/seed{42..46}/run_manifest.json` 的
  `seed_applied_after_checkpoint_load=true`；
  `artifacts/legacy_reproduction_seedsweep/summary.tsv`。
- **下一步**：保留“加载后 seed”回归测试；若研究 episode 数收敛，用修复后的
  runner 对相同 seed 做配对 100/1000-episode 扫描，不复用修复前 1000ep 轨迹
  作为配对数据。

### 2. `has_preview=False` 的结构零曾仍被加噪

- **现状**：已修复。无 candidate 的 preview truth 为 0，有效 sigma 也为 0；
  observation 维 4 同样直接返回 0，既不制造正 evidence，也不消耗 RNG。
- **证据**：
  `sentence_rr/data/sentences.py:84-97`、
  `sentence_rr/envs/sentence_rr_env.py:402-416,440-458`、
  `sentence_rr/tests/test_env_transitions.py` 与
  `sentence_rr/tests/test_perception_bias.py`；
  `artifacts/perception_bias/bias_report.json` 记录 784 个缺失 preview。
- **下一步**：任何 future data adapter 都必须保留显式 `has_preview` mask，并在
  schema/单测中继续区分“缺失 evidence”与“值为 0 的随机观测”。

### 3. PPO `net_arch` 曾依赖隐式默认

- **现状**：已修复。`TrainingConfig.policy="MlpPolicy"` 和
  `net_arch=[64,64]` 已写入 schema、三份 YAML、resolved config 和 PPO
  constructor。
- **证据**：
  `sentence_rr/configs/schema.py:281-344`、
  `sentence_rr/configs/mechanism_v1_*.yaml:51-64`、
  `sentence_rr/training/train_ppo.py:90-122`，
  以及 `artifacts/smoke_training/*/resolved_config.yaml`。
- **下一步**：继续要求所有正式 run manifest 关联 resolved config；网络结构变更
  必须作为 RL 实验因子另立运行，禁止混入认知参数拟合。

### 4. Saturating shift 标度错配，time truncation 几乎免费

- **现状**：已修复本轮配置。新 belief 标度没有沿用 legacy shift 0.5；v3
  选择 shift 0.30、scale 20，并新增 `deadline_miss_cost=5`，只在
  `truncated_by_time` 时收取。两任务的预注册 C1–C4 都通过。
- **证据**：
  `step5/modules/rl_envs/sentence_read_v0319/RewardFunction.py:14-15,68-76`；
  `artifacts/valuation_calibration/calibration_summary_v3.json`
  （`selected_combination_id=94`、`eligible_count=18`）；
  `sentence_rr/envs/reward.py:116-153`。
- **下一步**：保留 deadline/step-limit 分离测试；在任何人类拟合前重新确定
  utility 标度与 deadline valuation，不能把 row 94 当成人类心理参数。

## BLOCKING_FULL_TRAINING

### 1. PPO smoke 策略退化为全 SKIP，且没有超过固定策略

- **现状**：两个确定性 PPO 都有 `skip_rate=1.0`、
  `regression_rate=0.0`。完整 test split 的 mean return：
  ordinary PPO `15.539883` 对 selective-skip `37.641888`；
  time-pressure PPO `5.735217` 对 selective-skip `37.577295`。因此 reward
  数值没有爆炸不等于策略已经学好；当前结果是行为退化。
- **证据**：
  `artifacts/evaluation/ordinary_test/fixed_policy_comparison.json` 和
  `artifacts/evaluation/time_pressure_test/fixed_policy_comparison.json`，
  其中所有策略使用相同 60 个唯一 test sentence id 和 seeds。
- **下一步**：先在 validation split 诊断 action logits、状态覆盖、边界错误与
  entropy 轨迹；至少比较多 seed、随机初始化和固定 `selective_skip`，只有在
  PPO 稳定超过固定策略后才启动正式训练或行为解释。

### 2. 无效动作比例过高，策略没有学会边界条件

- **现状**：标准 evaluate 的 `invalid_action_rate` 为 ordinary
  `0.211098`、time-pressure `0.268029`，即约 0.21–0.27。完整唯一句对照中的
  对应值为 `0.207944` 与 `0.262202`。主要症状与句尾持续选 SKIP 的退化一致。
- **证据**：
  `artifacts/evaluation/ordinary_test/metrics.json`、
  `artifacts/evaluation/time_pressure_test/metrics.json`；
  两份 `fixed_policy_comparison.json` 的
  `ppo_smoke_metrics.invalid_action_rate`。
- **下一步**：逐位置画 action logits/validity confusion matrix，区分句首
  REGRESS、句尾 READ/SKIP 与不允许 STOP 三类；随后预注册比较 action masking、
  invalid-action observation 或 reward-neutral boundary handling，不能为降低
  数字而静默改契约。

### 3. 60000 timesteps 远不足，正式训练步数未知

- **现状**：每个 smoke 只完成 60000 actual timesteps 和 14 个完整 4096-step
  rollout。曲线有限且总体上升，但最终全 SKIP；目前没有证据能给出“需要多少
  steps”的可靠数字。
- **证据**：
  `artifacts/smoke_training/{ordinary,time_pressure}/run_manifest.json` 的
  `actual_total_timesteps=60000`；
  对应 `metrics.json.training_curve` 有 14 个点；
  `sentence_rr/training/train_ppo.py:19,125-136` 当前阶段硬上限为 200000。
- **下一步**：先在当前 200k 上限内做至少三 seed 的 learning-curve/validation
  pilot；根据样本效率、invalid-action rate 和对 fixed baseline 的差距预注册下一
  阶段梯度（并单独授权提高上限）。未获得曲线前不得猜测最终 step 数。

## BEFORE_HUMAN_PARAMETER_FITTING

### 1. 硬截断噪声令 `perception_noise_sigma` 的 return 敏感性符号异常

- **现状**：冻结同一 checkpoint、使用相同 60 个配对句子/seeds 后，additive
  clipped 的标准化 return response 为 `+1.228638`，双侧
  `p=0.028733`；RMS 对齐的 logit-Gaussian 为 `-0.175798`，
  `p=0.355206`。符号翻转支持“硬 clip 造成异常正响应”的操作性判据，但
  logit-Gaussian 也不保证严格算术均值无偏。
- **证据**：
  `artifacts/mechanism_sensitivity/perception_noise_sigma_logit/sign_comparison.json`；
  additive 的 95% CI `[0.773285,13.612525]`，logit 的 CI
  `[-1.886125,0.687561]`。
- **下一步**：比较 mean-corrected logistic-normal、beta 或其他真正按条件均值
  标定的 bounded noise；若更换默认 noise model，必须从估值网格开始重新标定、
  重训并重跑 sensitivity，不能沿用 additive checkpoint 作最终结论。

### 2. Evidence 含 BERT 右侧未来上下文

- **现状**：READ 的 `ranked_word_integration_probability` 来自完整句子双向
  BERT MLM；preview candidate 的 ranked integration 子字段也用完整句子。
  `evidence_source="causal_left_context"` 只有 schema 名称，环境会抛
  `NotImplementedError`。
- **证据**：
  `docs/DATA_FIELD_PROVENANCE.md:61-158,211-227`；
  `sentence_rr/envs/sentence_rr_env.py:49-73`；
  当前 YAML 的 `evidence_source: bidirectional_bert_ranked_integration`。
- **下一步**：用 causal LM/left-only pipeline 重建 read 与 preview evidence，
  保存模型/tokenizer revision、seed 和数据 hash；为 causal 字段建立新 manifest
  后重跑 split 校验、标定、训练和所有评价。

### 3. Evidence signal 严重饱和且 preview 缺失

- **现状**：实际数据 6589 词中，`5429/6589=82.394901%` 的 read `q` 恰为
  1.0；`784/6589=11.898619%` 没有 preview candidate。可用 preview 的中位数
  也为 1.0。机制区分度低，且 additive clip 在高边界主要造成向下偏差。
- **证据**：
  `step5/modules/rl_envs/sentence_read_v0319/assets/sentences_dataset_processed.json`
  的全量读取；`artifacts/perception_bias/bias_report.json` 的
  `read_q`、`preview_availability` 与
  `additive_clipped_impact`。默认 sigma 下 read mean bias 为
  `-0.032808`，可用 preview 为 `-0.056829`。
- **下一步**：重建连续、未过早 rank-binning 的 causal evidence；预注册缺失
  preview 的处理方式，并在拟合前检查直方图、边界质量与可识别性。

### 4. 数据缺少 participant 和原始语料 provenance

- **现状**：数据没有 `participant_id`、原始语料 id、`source_id` 或
  `corpus_id`。当前只能做 sentence-level 180/60/60 split，无法做参与者级泛化
  评估，也无法按语料来源防泄漏。
- **证据**：
  `docs/DATA_FIELD_PROVENANCE.md:21-28,273-284`；
  `sentence_rr/data/splits/split_manifest_seed20260828.json`。
- **下一步**：取得可回链的 participant/stimulus/corpus mapping，建立
  participant-disjoint 与 source-aware split；否则 human fitting 只能明确标为
  stimulus-level。

### 5. 新模型与 legacy 的 skip rate 差距大且口径不同

- **现状**：v3 train-60 selective-skip 为 `0.724150`，PPO test 为
  `1.000000`；legacy 1000ep 为 `0.431705`，原始 100ep 为 `0.428097`。
  新指标以有效移动动作作分母，legacy 以 episode-word 的 first-pass skip 作分母，
  **不可直接相减**，但量级差距仍需解释。
- **证据**：
  `artifacts/valuation_calibration/calibration_summary_v3.json`；
  `artifacts/evaluation/*/fixed_policy_comparison.json`；
  `artifacts/legacy_reproduction_1000ep/metrics.json` 与
  `artifacts/legacy_reproduction/metrics.json`。
- **下一步**：在同一 stimulus 集上从 transition logs 重建共同的逐词 first-pass
  skip 指标，并单独报告无 preview、句尾无效 SKIP 和动作分母差异；统一口径后
  才比较模型。

### 6. Legacy `regression_vs_difficulty` 斜率偏离仓库参照

- **现状**：保留的 1000ep 斜率为 `+0.382350`，仓库参照为 `+0.285148`，
  差 `+0.097202`；原因未查清。1000ep 还是 seed 时序修复前产物。
- **证据**：
  `artifacts/legacy_reproduction_1000ep/regression_stats.tsv`；
  `docs/LEGACY_REPRODUCTION.md:251-261`。
- **下一步**：用修复后的 runner 对多个 seed 做配对 100/1000ep；固定 bin edges，
  再逐项排查随机轨迹、运行时库版本和分箱范围差异。

### 7. Adapted-policy sensitivity 未执行

- **现状**：
  `artifacts/mechanism_sensitivity/adapted_policy_manifest.json` 已生成，但
  `executed=false`。当前三个机制报告全部是 fixed-policy：冻结 checkpoint 后
  只改环境参数；不能解释为 agent 已对新机制重新适应。
- **证据**：
  `artifacts/mechanism_sensitivity/{perception_noise_sigma,memory_capacity_k,memory_retention_lambda}/sensitivity_report.json`；
  `artifacts/mechanism_sensitivity/adapted_policy_manifest.json`。
- **下一步**：策略退化问题解决后，为每个 `θ-δ,θ,θ+δ` 独立多 seed 重训，并在
  validation 上比较；把 fixed 与 adapted 输出放入不同目录并分别报告。

### 8. 多数机制与估值默认值仍是 provisional

- **现状**：只有 `perception_noise_sigma=0.1` 与
  `memory_capacity_k=4` 有明确仓库出处；其余 cognitive/valuation 数值来自锁定
  设计或 smoke 标定，尚未做人类可识别性分析。
- **证据**：
  `sentence_rr/configs/schema.py:1-10,71-231` 和三份
  `mechanism_v1_*.yaml` 注释；
  `docs/MECHANISM_PARAMETER_SEMANTICS.md`。
- **下一步**：先做 parameter-recovery、相关性与 profile-likelihood/后验诊断，
  再用 validation 选择；test split 只用于一次最终评价。

## FUTURE_EXTENSION

### 1. 运动噪声需要空间落点表示

- **现状**：**motor/action noise = NOT IMPLEMENTED**。四动作空间没有字符坐标、
  眼跳幅度或 landing position；`motor_noise.py` 只抛
  `NotImplementedError`。随机 action flip 不是真正运动噪声。
- **证据**：
  `sentence_rr/mechanisms/motor_noise.py`。
- **下一步**：先扩展 state/action 为目标位置或眼跳幅度，再定义落点分布、
  overshoot/undershoot 与 refixation；同步扩展 observation、transition 和测试。

### 2. Information seeking 需要逐词问题相关性标签

- **现状**：现有数据没有 question-conditioned word relevance，
  `information_seeking.py` 只有 adapter 接口并抛 `NotImplementedError`。
- **证据**：
  `sentence_rr/tasks/information_seeking.py`；
  `docs/DATA_FIELD_PROVENANCE.md`。
- **下一步**：取得问题、答案和逐词 relevance/证据 span；定义不泄漏答案的
  observation 与 reward 后再实现，禁止用随机 relevance 伪装。

### 3. `perceptual_span_words > 1`

- **现状**：schema 强制 `perceptual_span_words==1`，当前一次 fixation 只明确
  处理当前落点与 SKIP 跨过词。
- **证据**：
  `sentence_rr/configs/schema.py:126-131`；
  `sentence_rr/envs/sentence_rr_env.py:245-285`。
- **下一步**：定义多词 span 的偏心距加权 evidence、遮蔽和重叠更新规则，再放宽
  schema 并增加跨度单调性/边界测试。

### 4. `evidence_source="causal_left_context"`

- **现状**：接口名称已预留，数据与 loader 未实现；选择后会立即失败。
- **证据**：
  `sentence_rr/configs/schema.py:30-35`；
  `sentence_rr/envs/sentence_rr_env.py:68-73`。
- **下一步**：完成 causal 预处理、版本化 manifest 和 loader 抽象；随后用相同
  split 从 valuation calibration 开始重跑整个流程。

# T7a：理想参考读者收尾状态

本节只记录 T7a `v2_ideal` 的新增结论。分类名中的 `BLOCKING_NEXT_STAGE` 是进入
认知限制阶梯的硬门槛；精确 gate 通过不等于 learned policy 已经通过。

## T7a / FIXED_THIS_ROUND

### 1. SKIP 同时给 preview、落点 READ 证据并令游标 `+2`

- **现状**：已通过整环境版本边界修复。冻结 v1 保留原语义用于复现；v2_ideal 的
  一次 SKIP 只令游标 `+1`，只给当前跳过词至多 preview evidence，绝不再免费给
  落点词 full evidence。
- **证据**：`docs/ALL_SKIP_ROOT_CAUSE.md`；
  `artifacts/ideal_reference/all_skip_reward_ledger/`；
  `sentence_rr/tests/test_skip_semantics.py`。冻结 v1 的 all-SKIP 相对 all-READ
  mean-return 优势为 `+1.427487/episode`，其 step-cost 优势来自双证据与两词推进。
- **下一步**：保留 v1/v2 兼容矩阵与迁移硬错误；任何新语义必须升级
  `environment_semantics_version`，不能静默改变旧 resolved config。

### 2. Progress、information 与 comprehension 曾混用

- **现状**：已分成 `frontier_coverage`、`cursor_position`、
  `information_coverage` 和 `comprehension_score`。v2 第一版只令
  `comprehension_score=information_coverage`；frontier 不进入 reward。
- **证据**：`docs/INFORMATION_ACCOUNTING.md`；
  `sentence_rr/tests/test_skip_semantics.py` 的 sanity 全 SKIP 轨迹达到
  `frontier_coverage=1`、`information_coverage=0`；
  `sentence_rr/tests/test_acceptance_greps.py` 静态确认 frontier 不进入 reward 路径。
- **下一步**：继续分别报告四个字段；禁止把 `coverage` 兼容 alias 用作新分析的
  无歧义指标。

### 3. Mean comprehension utility 的单词价值按 `1/L` 衰减

- **现状**：新增 `comprehension_utility_mode: mean | per_word`；rational 配置改用
  `per_word`，每词 utility 不再除以句长。旧 mean 模式仍为 v1/sanity 向后兼容。
- **证据**：
  `artifacts/ideal_reference/exact_solver/length_scaling_diagnosis.json`。旧 mean 配置从
  L=6 起代表性 fixture 的精确最优不含 READ；7/7 个真实 L=22 句的精确最优也都
  不含 READ。per-word 修复后 gate 的 B9/B10 PASS，L=2..8 保持混合 READ/SKIP。
- **下一步**：保留 mean 长度回归与 B9/B10；任何新 reward shape 都要先给跨句长
  边际价值证明，不能只在短 micro task 上标定。

### 4. 无效动作污染训练与评价

- **现状**：v2 使用 `MaskablePPO`，环境内提供
  `action_masks() -> np.ndarray(shape=(4,), dtype=bool)`；训练、predict、rollout 与
  evaluation 都显式传 mask。最终三 seed 的训练与全 test
  `invalid_action_rate` 均为 0。
- **证据**：`sentence_rr/tests/test_action_mask.py`、
  `sentence_rr/tests/test_maskable_training.py`；
  `artifacts/ideal_reference/final_metrics.json` 与
  `artifacts/ideal_reference/seed_{42,43,44}/ideal_rational/metrics.json`。
- **下一步**：保留直接非法 `step()` 的显式收费/计数契约和 mask 训练回归；不能用
  重采样、动作映射或静默忽略来制造零无效动作。

### 5. 精确门禁曾只靠人工检查

- **现状**：已机器化。`exact_solver/gate.json` 当前 `pass=true`、
  `b7_satisfied=true`、14/14 checks 为 true；v2 训练启动会读取 gate，若
  `pass=false` 则非零退出且不创建训练输出。
- **证据**：`artifacts/ideal_reference/exact_solver/gate.json`；
  `sentence_rr/tests/test_maskable_training.py::test_training_refuses_when_exact_gate_fails`。
  拒绝测试的错误以 `TRAINING REFUSED: exact-solver gate refused v2_ideal training`
  开头，退出码为 2。
- **下一步**：任何 config/reward/transition 改动都先重跑 exact solver 并绑定新
  config SHA；gate 未过不得启动 adapted-policy 训练。

## T7a / BLOCKING_NEXT_STAGE

### 1. `ideal_rational` 的 PPO 决策边界跨 seed 校准不稳定

- **现状**：三 seed 都学到 q-conditioned READ/SKIP 选择性且 invalid=0，但经验 q
  阈值分别为 `0.405947`、`0.472627`、`0.691581`，理论阈值为
  `0.5997667`。micro exact 一致率为 `80%/95%/85%`，L=2..8 长句口径为
  `92.9%/100%/90.5%`；**只有 seed 43 同时在两种口径达到 90%**。
- **证据**：
  `artifacts/ideal_reference/ideal_rational/selectivity_analysis.json`、
  `agreement_with_exact.json`、`agreement_with_exact_long.json` 和
  `training_diagnosis.json`；`artifacts/ideal_reference/final_metrics.json` 的 §十六
  第 10 项为 false。
- **下一步**：先按 preview q 与句长分层检查 PPO advantage/value bias；然后在
  既有约束内评估 `target_kl`、clip range、GAE lambda 与 value-loss balance，并用
  不含六个 gate fixture 的 length-stratified validation。**不得**改任务真值、gate
  判据、理解阈值或放大 `[64,64]` 网络，也不得按 seed 用 exact fixture 挑 checkpoint。

### 2. 延长训练会重新塌缩或反向偏移

- **现状**：当前三个 seed 共用且都保持选择性的配置只有
  `total_timesteps=20480`，远低于单 run `300000` 上限。诊断中更长训练曾回到全
  READ、产生提前 STOP，或令 q/action 方向反转；不同 seed 的有效 checkpoint 窗口
  不重合，增加 timesteps 不单调改善。
- **证据**：`artifacts/ideal_reference/ideal_rational/training_diagnosis.json` 的 9 个
  `diagnostic_probes`；当前三份 run manifest 的
  `actual_total_timesteps=20480`。S4c 的 300000-step 三 seed 都是全 READ，micro
  一致率均为 75%。
- **下一步**：预注册 seed-independent 的 checkpoint/validation 选择规则，画出按
  q、句长、训练步数分层的 advantage/value/action-boundary 曲线；在三个 seed 同一
  窗口稳定达到双口径 90% 前，不进入 perception/memory bounded stage。

## T7a / BEFORE_HUMAN_PARAMETER_FITTING

### 1. Preview 质量仍是词长/词频占位源

- **现状**：`length_frequency_causal_placeholder` 只用 `word_length` 与 unigram
  `log_frequency`；它不使用右侧上下文，但也不是经验 preview 估计。
- **证据**：`docs/INFORMATION_ACCOUNTING.md`；
  `sentence_rr/mechanisms/information.py`；
  `artifacts/ideal_reference/ideal_rational/observability_diagnosis.json`。
- **下一步**：用版本化 causal LM 预处理生成 preview 质量，记录 model/tokenizer
  revision 与数据 hash；替换后从估值标定、exact gate、训练和评价全部重跑。

### 2. Rational 估值参数只由内部门禁标定

- **现状**：`time_cost_per_ms=0.00513` 与
  `comprehension_utility_weight_per_word=2.0` 用于把理论 READ/SKIP q 阈值放在
  `0.5997667`；它们没有行为数据校准，**不得称为人类阅读的合理参数**。
- **证据**：`sentence_rr/configs/ideal_rational_reader.yaml`；
  `artifacts/ideal_reference/exact_solver/checks_evidence.json`；
  `docs/IDEAL_POLICY_SANITY_CHECK.md` 的 S4c per-word 标定。
- **下一步**：在 causal evidence 就绪后，用独立行为数据做 parameter recovery、
  identifiability 与 held-out calibration；内部 gate 只验证自洽，不提供心理量纲。

### 3. 历史 B7 在旧 mean 标定下贴着临界点

- **现状**：历史 S3b/mean 配置中，preview 驱动 SKIP 的严格优势只有
  `13/200000=0.000065`。移除该词 preview 后动作会翻回 READ，说明对照方向正确；
  但绝对优势非常脆弱，不能当作稳健的人类效应。
- **证据**：`artifacts/ideal_reference/exact_solver/critical_point_scan.json`、
  `checks_evidence.json` 和 `docs/IDEAL_POLICY_SANITY_CHECK.md` 的历史 S3b 记录。
- **下一步**：用 causal preview 与行为标定后的效用重算 B7 margin，并预注册参数
  扰动区间；报告绝对 gap，不只报告 pass/fail。

### 4. Legacy evidence 顶格且 preview 缺失

- **现状**：全量 6,589 词中，READ q 有 `82.394901%` 恰为 1.0，
  `11.898619%` 的词无 preview；legacy evidence 区分度和可识别性仍不足。
- **证据**：`artifacts/perception_bias/bias_report.json`；
  `docs/ALL_SKIP_ROOT_CAUSE.md`；冻结 processed dataset。
- **下一步**：重建未过早 rank-binning 的 causal evidence，并预注册 missing preview
  处理；在拟合前检查分布、边界质量、缺失机制和参数可识别性。

## T7a / FUTURE_EXTENSION

### 1. Motor noise 需要空间落点表示

- **现状**：当前离散四动作没有字符坐标、眼跳幅度或 landing position；运行中的
  ideal `motor_noise=0` 只是“不施加扰动”，不是一个可估计的落点模型。
- **证据**：`sentence_rr/mechanisms/motor_noise.py` 明确抛出
  `NotImplementedError: oculomotor landing noise requires a spatial landing representation`。
- **下一步**：先扩展空间 state/action 与目标落点，再建 overshoot/undershoot、
  refixation 和 landing distribution；不能用离散 action flip 代替。

### 2. Information seeking 需要逐词问题相关性标签

- **现状**：当前数据没有 question-conditioned relevance 或 evidence span。
- **证据**：`sentence_rr/tasks/information_seeking.py`；
  `docs/DATA_FIELD_PROVENANCE.md`。
- **下一步**：取得 question/answer/逐词 relevance 标签，定义不泄漏答案的 observation
  与 reward 后再实现；不得用随机 relevance 伪装。

### 3. `perceptual_span_words > 1`

- **现状**：schema 仍强制 `perceptual_span_words=1`；一次 fixation 没有多词偏心距、
  遮蔽或重叠更新规则。
- **证据**：`sentence_rr/configs/schema.py`、
  `sentence_rr/envs/sentence_rr_env.py`。
- **下一步**：先定义多词 span 的位置权重、遮蔽与重复采样语义，再升级 observation、
  exact state 和测试；不能只放宽 schema 数值范围。
