# 用户任务书 §14：21 项测试映射

状态按 T5 补测后的实际断言记载。参数化用例列出 pytest 实际 node id；同一项列出多个 node id 时，这些断言共同构成覆盖。

| 任务书项号 | 要求原文 | 对应 pytest node id（可多个） | 状态(COVERED/PARTIAL/MISSING) | 一句话说明它到底断言了什么 |
|---:|---|---|---|---|
| 1 | legacy checkpoint 可以加载并运行 | `sentence_rr/tests/test_legacy_checkpoint.py::test_legacy_checkpoint_loads`<br>`sentence_rr/tests/test_legacy_checkpoint.py::test_legacy_env_runs_one_episode` | COVERED | 第一项严格核对真实 checkpoint 的参数、空间、固定输入 logits/value 与 state dict，第二项用加载后的策略驱动 legacy 环境直到 episode 正常 terminated。 |
| 2 | 新环境通过 `stable_baselines3.common.env_checker.check_env` | `sentence_rr/tests/test_env_tasks.py::test_sb3_check_env_accepts_both_configs[ordinary]`<br>`sentence_rr/tests/test_env_tasks.py::test_sb3_check_env_accepts_both_configs[time_pressure]` | COVERED | 两个参数实例分别构造 ordinary/time_pressure 环境并直接调用 SB3 的真实 `check_env(env, warn=True)`，任何 checker 异常都会使测试失败。 |
| 3 | reset 在相同 seed 下可复现 | `sentence_rr/tests/test_env_transitions.py::test_reset_with_same_seed_is_reproducible` | COVERED | 对同一环境连续两次 `reset(seed=20260828)`，逐位比较 observation，并比较 sentence id 与完整 beliefs。 |
| 4 | observation shape、dtype 和范围正确 | `sentence_rr/tests/test_env_transitions.py::test_observation_shape_dtype_and_bounds_on_reset_and_step` | COVERED | 在 reset 和 READ 后均断言 shape `(9,)`、dtype `float32`、每维在 `[0,1]` 且被声明的 observation space 接受。 |
| 5 | READ 转移正确 | `sentence_rr/tests/test_env_transitions.py::test_read_moves_one_word_and_uses_read_evidence` | COVERED | 从句首 READ 后核对落点、按 read evidence/gain 公式更新的 belief、计数、耗时、观测进度以及未结束语义。 |
| 6 | SKIP 转移正确 | `sentence_rr/tests/test_env_transitions.py::test_skip_crosses_one_word_lands_two_ahead_and_updates_both` | COVERED | 核对 SKIP 跨过一词并落到后一词，对 crossed/landing 两处分别使用 skip/read evidence 更新、按序写入 WM，并记一次 skip。 |
| 7 | REGRESS 转移正确 | `sentence_rr/tests/test_env_transitions.py::test_regress_moves_back_one_and_accumulates_read_evidence` | COVERED | 先读两词再回视，核对游标退一词、belief 严格按 `update_belief(before, truth, read_gain)` 增量更新、回视计数与未结束语义。 |
| 8 | STOP 的 terminated/truncated 语义正确 | `sentence_rr/tests/test_env_transitions.py::test_stop_terminates_without_truncating` | COVERED | 句首 STOP 必须返回 `terminated is True`、`truncated is False`，记录 stop step、有限奖励和 terminal reward components。 |
| 9 | `perception_noise_sigma=0` 时不产生感知噪声 | `sentence_rr/tests/test_mechanisms.py::test_sigma_zero_returns_bitwise_identical_truth_without_rng` | COVERED | sigma 为零时使用会在调用即失败的 RNG，且以二进制双精度表示核对返回值与 truth 完全相同。 |
| 10 | `perception_noise_sigma` 增大时，证据分布方差统计上增大 | `sentence_rr/tests/test_mechanisms.py::test_larger_sigma_increases_empirical_evidence_variance` | COVERED | 用两个固定为 seed 20260828 的 RNG 分别抽取 10,000 个样本，并明确要求 `Var(sigma=.20) > 25 × Var(sigma=.02)`。 |
| 11 | `memory_capacity_k` 限制有效 | `sentence_rr/tests/test_mechanisms.py::test_working_memory_capacity_and_lru_order`<br>`sentence_rr/tests/test_mechanisms.py::test_larger_memory_capacity_is_elementwise_non_decreasing_for_fixed_actions` | COVERED | 第一项核对 capacity=3 的 LRU 淘汰及容量上限，第二项在固定环境动作序列下核对增大 k 后终局 beliefs 逐元素不降且至少一项严格增大。 |
| 12 | `memory_retention_lambda=1` 时不衰减 | `sentence_rr/tests/test_mechanisms.py::test_lambda_one_is_exact_no_decay` | COVERED | 调用一次 decay 后既要求原数组对象原位返回，也要求全部 belief 与调用前逐位完全相等。 |
| 13 | `memory_retention_lambda<1` 时旧记忆逐步衰减 | `sentence_rr/tests/test_mechanisms.py::test_lambda_below_one_decays_old_memory_each_step` | COVERED | 在 lambda=.5、exponent=2 下连续执行两次 decay，逐次核对 WM 内外旧记忆分别按预期乘数继续下降。 |
| 14 | 回视不再直接将 belief 设置为 1 | `sentence_rr/tests/test_env_transitions.py::test_regress_moves_back_one_and_accumulates_read_evidence`<br>`sentence_rr/tests/test_acceptance_greps.py::test_new_mode_source_has_no_direct_belief_certainty_assignment` | COVERED | 动态测试要求回视结果等于增量公式且满足 `before < belief_after < 1.0`；AST 全源码扫描同时拒绝任何 `belief[...] = 1.0` 直接赋值。 |
| 15 | early STOP 在新奖励中可执行 | `sentence_rr/tests/test_env_tasks.py::test_early_stop_is_executable_and_has_finite_return` | COVERED | 未读任何词立即 STOP 必须正常 terminated、不 truncated，产生有限奖励，且 coverage/read_count 都为零。 |
| 16 | STOP 不会机械要求所有词都被完整读取 | `sentence_rr/tests/test_env_tasks.py::test_early_stop_is_optimal_for_some_sentences[config_path0]`<br>`sentence_rr/tests/test_env_tasks.py::test_early_stop_is_optimal_for_some_sentences[config_path1]` | COVERED | ordinary 与 time_pressure 各扫描固定 train-60，要求至少存在一句使 satisficing 提前 STOP 的回报同时严格高于该句的全 READ 与全 SKIP。 |
| 17 | ordinary 和 time_pressure 两个 config 均可 reset、step 和结束 | `sentence_rr/tests/test_env_tasks.py::test_both_tasks_can_reset_step_and_finish[mechanism_v1_ordinary.yaml]`<br>`sentence_rr/tests/test_env_tasks.py::test_both_tasks_can_reset_step_and_finish[mechanism_v1_time_pressure.yaml]` | COVERED | 两个 config 分别 reset，验证合法 observation，执行 READ 得有限奖励且继续，再 STOP 得有限奖励并正常结束。 |
| 18 | 新 sentence_rr 包不 import 词层或篇章层环境 | `sentence_rr/tests/test_isolation.py::test_new_mode_has_no_forbidden_imports`<br>`sentence_rr/tests/test_acceptance_greps.py::test_new_mode_source_has_no_step5_import`<br>`sentence_rr/tests/test_acceptance_greps.py::test_new_mode_source_has_no_forbidden_hierarchical_symbols` | COVERED | 递归 AST 扫描全部非 legacy 新模式 Python 源文件的 import，并对全部生产源码再拒绝 `step5` 路径及锁定的词层/篇章层类和模块标识。 |
| 19 | 数据 split 不重叠 | `sentence_rr/tests/test_data_split.py::test_splits_are_disjoint_and_cover_entire_dataset` | COVERED | 核对 train/validation/test 为 180/60/60、任意两组不相交，且三组并集恰好覆盖数据集全部 300 个 sentence id。 |
| 20 | resolved config 能完整保存和重新加载 | `sentence_rr/tests/test_config_schema.py::test_save_then_load_is_exactly_equal`<br>`sentence_rr/tests/test_scripts_and_io.py::test_resolved_config_can_be_reloaded_exactly` | COVERED | 先修改嵌套机制字段及模式字段后保存再加载并要求 dataclass 完全相等，同时核对真实 run artifact 中 resolved config 的精确 round-trip。 |
| 21 | smoke checkpoint 可以保存、重新加载并完成 episode | `sentence_rr/tests/test_scripts_and_io.py::test_saved_checkpoint_reloads_and_completes_at_least_five_episodes` | COVERED | module fixture 真实训练 tiny PPO、保存 zip、`PPO.load(..., device="cpu")`，再用重载模型 rollout 5 个 episode；测试核对空间及每个 episode 均 terminated 或 truncated。 |

## 额外验收扫描口径

- 源码隔离扫描递归覆盖 `sentence_rr/**/*.py` 的新模式生产代码；排除 `legacy/` 以及必须导入 legacy 层级来验收兼容性的测试 harness。
- `PLAN_FINAL.md` §7 锁定的是一个 `split_manifest_seed20260828.json`，内含 train/validation/test 三个 ID 列表。验收测试逐一检查 ordinary、time_pressure、smoke 三个 config 的 manifest 引用均存在，并核对 manifest 记录的数据路径与数据文件 SHA-256；当前三者按设计引用同一个锁定 manifest，而非三个不同物理文件。
