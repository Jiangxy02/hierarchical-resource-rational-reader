# Legacy sentence reader：可复现推理基线

本文记录冻结 checkpoint 在当前仓库与当前 Python 环境中的 100-episode
推理结果。这里的“可复现”仅指固定代码、checkpoint、参数与随机种子后，两个
CLI 入口得到相同产物；本文不声称精确复现论文结果。下文只比较本轮结果与
仓库现有 1000-episode grid 参照的差异。

## Checkpoint 与加载验证

- Checkpoint：`step5/modules/rl_envs/sentence_read_v0319/pretrained_rl_model_weights/0410_sentence_read_v0319_more_plausible_regression_mechanism_v9/rl_model_150000000_steps.zip`
- 绝对路径：`/home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/code/wt-sentence-rr/step5/modules/rl_envs/sentence_read_v0319/pretrained_rl_model_weights/0410_sentence_read_v0319_more_plausible_regression_mechanism_v9/rl_model_150000000_steps.zip`
- SHA-256：`35b223e23355b2384650aeb7ccf67bcde7e6c4c04cf107fa42455715892b58d0`
- 加载路径：A；真实模块为 `step5/STB3RL.py`，`path_a_exception=null`，未启用 shim。
- Policy 参数量：660,997；观测空间 `Box(0.0, 1.0, (7,), float32)`；动作空间 `Discrete(4)`。
- 固定输入 `np.linspace(0, 1, 7).astype(np.float32)` 的 logits 为
  `[17.0292835, 14.1571894, 16.2382793, -83.2223358]`，value 为
  `75.1667099`，确定性动作为 `0`（REGRESS）。它们均在绝对容差 `1e-4`
  内匹配锁定基准。
- `policy.pth` 与加载后 policy 的键、逐层 shape、张量值完全一致；对嵌入
  state dict 及 `policy.load_state_dict(policy.state_dict(), strict=True)` 的
  missing/unexpected keys 均为空。完整记录见
  [`load_report.json`](../artifacts/legacy_reproduction/load_report.json)。

## Resolved config 与随机种子

最终配置保存在
[`resolved_config.yaml`](../artifacts/legacy_reproduction/resolved_config.yaml)，内容如下：

```yaml
legacy_run:
  episodes: 100
  seed: 42
  w_regression_cost: 0.8
  deterministic: false
  device: cpu
  output_dir: /home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/code/wt-sentence-rr/artifacts/legacy_reproduction
checkpoint:
  path: /home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/code/wt-sentence-rr/step5/modules/rl_envs/sentence_read_v0319/pretrained_rl_model_weights/0410_sentence_read_v0319_more_plausible_regression_mechanism_v9/rl_model_150000000_steps.zip
  sha256: 35b223e23355b2384650aeb7ccf67bcde7e6c4c04cf107fa42455715892b58d0
environment:
  class: step5.modules.rl_envs.sentence_read_v0319.SentenceReadingEnv.SentenceReadingEnv
  env_version: legacy-sentence-read-v0319
  observation_schema_version: legacy-stateful-observation-v0319-7d
  rl_mode: grid_test
source_config:
  path: /home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/code/wt-sentence-rr/step5/config.yaml
  sha256: 668ad0bdf47df54052a5a0208d73504fcafb468c0d448580eeddd5f945494f1f
  rl:
    mode: grid_test
    train:
      checkpoints_folder_name: 0410_sentence_read_v0319_more_plausible_regression_mechanism_v9
    test:
      loaded_model_name: rl_model_150000000_steps
      dataset_for_testing: simulate
```

生成这份原始 100-episode 产物时，`random.seed(42)`、
`np.random.seed(42)`、`torch.manual_seed(42)` 与
`torch.cuda.manual_seed_all(42)` 均实际调用；当时
`torch.cuda.is_available()` 为 true，但 checkpoint 明确以 `device=cpu` 加载。
不过，修复前这些调用发生在 `PPO.load` **之前**，随后被 checkpoint 的
`model.seed=42` 重置；旧 manifest 只能证明调用发生过，不能证明 CLI seed 在
加载后仍生效。缺陷、修复和修复后的独立 seed 扫描见下文。实际生效的
`rl.mode` 是 `grid_test`，因此环境使用传入的 `w_regression_cost=0.8`；未修改
`step5/config.yaml`。

## 实际执行过的命令

下列命令的工作目录均为
`/home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/code/wt-sentence-rr`。

```bash
PYTHONDONTWRITEBYTECODE=1 /home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/.conda-envs/nhb_reader/bin/python -m sentence_rr.legacy.run_legacy --episodes 100 --seed 42
PYTHONDONTWRITEBYTECODE=1 /home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/.conda-envs/nhb_reader/bin/python -m sentence_rr.scripts.reproduce_legacy --episodes 100 --seed 42
PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS='-p no:cacheprovider' /home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/.conda-envs/nhb_reader/bin/python -m pytest sentence_rr/tests/test_legacy_checkpoint.py -v
```

三个命令退出码均为 0。第二个 CLI 会覆盖同一输出目录；两次 100-episode
运行后，`metrics.json`、`episode_logs.jsonl`、`word_level.csv`、
`regression_stats.tsv`、`load_report.json` 和四张 PNG 的 SHA-256 逐项相同。
最终 `run_manifest.json` 因而记录薄封装入口。

## 100-episode 指标

跳读率与回视率按 legacy 分析口径计算：分别为所有 2,107 个 episode-word
中 `is_first_pass_skip` 与 `is_regression_target` 为 true 的比例，而不是动作占比。
coverage 是环境已赋 belief 的词占句长比例。

| 指标 | 实测值 |
|---|---:|
| Episodes | 100 |
| First-pass skips | 902 / 2,107 |
| Skip rate | 0.428097 |
| Regression targets | 374 / 2,107 |
| Regression rate | 0.177504 |
| Mean episode steps | 16.970000 |
| STOP episodes | 100 / 100 |
| Mean STOP step | 16.970000 |
| Mean STOP position fraction | 1.000000 |
| Early STOP episodes | 0 |
| Truncated episodes | 0 |
| Mean sentence coverage | 1.000000 |
| Full-coverage episodes | 100 / 100 |
| Mean episode return | 82.764487 |
| Return standard deviation（population） | 8.813370 |
| Return range | 56.301209 – 98.000000 |

动作计数为 REGRESS 375、READ 309、SKIP 913、STOP 100。每个 episode
都以显式 STOP 结束，未出现 max-step truncation。完整指标及逐 episode/逐词
记录分别见 [`metrics.json`](../artifacts/legacy_reproduction/metrics.json)、
[`episode_logs.jsonl`](../artifacts/legacy_reproduction/episode_logs.jsonl) 与
[`word_level.csv`](../artifacts/legacy_reproduction/word_level.csv)。

## 四类关系与统计

分析先按 `(sentence_id, word_id, word_clean)` 聚合重复 episode，再对词长按
整数值分组，对 log frequency、logit predictability 和 difficulty 各做 12 个
等宽箱；statsmodels OLS 拟合分箱均值。该口径对齐仓库
`parameter_inference/analyze_sim_results_word_regression_and_skip_probabilities.py`
及 `plot.py`。统计表见
[`regression_stats.tsv`](../artifacts/legacy_reproduction/regression_stats.tsv)。

| Panel | Intercept | Slope | R² | 分箱 n |
|---|---:|---:|---:|---:|
| skip_vs_length | 0.583140 | -0.019754 | 0.163246 | 18 |
| skip_vs_logit_predictability | 0.360731 | -0.045362 | 0.327025 | 12 |
| skip_vs_log_frequency | 0.379934 | 0.027422 | 0.424850 | 12 |
| regression_vs_difficulty | -0.072401 | 0.297007 | 0.183751 | 12 |

![Skip probability vs word length](../artifacts/legacy_reproduction/skip_vs_length.png)

![Skip probability vs logit predictability](../artifacts/legacy_reproduction/skip_vs_logit_predictability.png)

![Skip probability vs log frequency](../artifacts/legacy_reproduction/skip_vs_log_frequency.png)

![Regression probability vs difficulty](../artifacts/legacy_reproduction/regression_vs_difficulty.png)

## 与仓库参照结果的差异

仓库参照位于
`step5/modules/rl_envs/sentence_read_v0319/parameter_inference/figures/probabilities_four_panel_regression_stats.txt`，
best `w_regression_cost=0.8`。`Δ` 均定义为“本轮斜率减参照斜率”。

| Panel | 本轮 100 ep | 仓库 simulation 1000 ep | Δ simulation | 仓库 human | Δ human |
|---|---:|---:|---:|---:|---:|
| skip_vs_length | -0.019754 | -0.022851 | +0.003097 | -0.028716 | +0.008962 |
| skip_vs_logit_predictability | -0.045362 | +0.031521 | -0.076883 | +0.032961 | -0.078323 |
| skip_vs_log_frequency | +0.027422 | +0.027402 | +0.000020 | +0.061071 | -0.033649 |
| regression_vs_difficulty | +0.297007 | +0.285148 | +0.011859 | +0.211648 | +0.085359 |

这些差异不能解释为论文结果被精确复现或被否定，可能来源包括：

- 仓库参照来自 1000 episodes 的 grid 汇总，本轮只有 100 episodes；本轮词长
  仅形成 18 个非空整数箱，参照为 20 个。
- 本轮固定全局随机种子 42，并使用默认随机动作采样
  `model.predict(..., deterministic=False)`；有限样本的句子抽样、观测噪声与
  policy 抽样轨迹都会影响每个词的跳读/回视概率。仓库统计文件没有独立固化
  它生成时的随机种子与动作采样开关，不能假设两边轨迹相同。
- Checkpoint 内记录 PyTorch `1.13.1+cu117`、NumPy `1.22.4`；本轮运行时为
  PyTorch `2.4.1+cu121`、NumPy `1.26.4`。即使权重与固定输入回归值匹配，
  跨版本的随机采样序列也不保证逐步相同。
- 连续变量使用“各自观测范围内 12 个等宽箱”。100-episode 子样本的范围、
  每箱组成和非空箱数可与 1000-episode 参照不同；OLS 又是在分箱均值而非
  原始逐词行上拟合，因此尤其会放大小样本差异。

本轮最显著的差异是 `skip_vs_logit_predictability` 斜率由参照的正值变为
负值；该数值是未修改的实际输出，未进行任何人工校正。

## 产物索引

- 配置与环境：`resolved_config.yaml`、`run_manifest.json`、`versions.json`
- 加载验证：`load_report.json`
- 指标与原始记录：`metrics.json`、`episode_logs.jsonl`（100 行）、
  `word_level.csv`（2,107 数据行）
- 统计：`regression_stats.tsv`
- 图片：`skip_vs_length.png`、`skip_vs_logit_predictability.png`、
  `skip_vs_log_frequency.png`、`regression_vs_difficulty.png`

以上文件均位于 `artifacts/legacy_reproduction/`。

## 缺陷与修复：PPO.load 重置 RNG

### 发现过程与修复前现象

修复前分别向 CLI 传入 seed 42、43、44、45、46，五次 100-episode 输出的
四组 slope、R² 和 `word_level.csv` 都逐字节相同。四个 panel 的 slope
均值 ± 样本 SD 分别为：

| Panel | 修复前 slope 均值 ± SD | 修复前 R²（5 seed 均相同） |
|---|---:|---:|
| skip_vs_length | -0.019754 ± 0.000000 | 0.163246 |
| skip_vs_logit_predictability | -0.045362 ± 0.000000 | 0.327025 |
| skip_vs_log_frequency | +0.027422 ± 0.000000 | 0.424850 |
| regression_vs_difficulty | +0.297007 ± 0.000000 | 0.183751 |

RNG 探针进一步显示：加载前，seed 42–46 的 Python 首个随机数分别为
`0.639426798458`、`0.038551839337`、`0.408535879254`、
`0.271875414384`、`0.888268076452`；`PPO.load` 后五次都变为
`0.639426798458`。NumPy 加载后也都为 `0.374540118847`，Torch 都为
`0.795656502247`；五份 `word_level.csv` 的 SHA-256 都是
`ad4a594df1ba8dc8e5d0c72077b07cfb00ea011bbc106afb5d2c0f34cb4a4712`。

根因是 SB3 在 `PPO.load` 的模型 setup 阶段调用
`model.set_random_seed(model.seed)`，而 checkpoint 保存的 `model.seed` 固定为
42。这会在 runner 已设置 CLI seed 后再次重置 Python、NumPy 和 Torch RNG；
policy 构造还会继续消耗 Torch RNG。因此旧扫描实际上是同一个 checkpoint
seed 和同一条加载后 RNG 轨迹的五次重复，不是五个独立 seed。

### 修复方式

`run_legacy.py` 现在先完成 `load_legacy_ppo()`，记录 checkpoint 中
`model.seed` 的原值，再调用 `model.set_random_seed(cli_seed)`，最后显式调用
`random.seed`、`np.random.seed`、`torch.manual_seed`，并在 CUDA 可用时调用
`torch.cuda.manual_seed_all`。显式四件套放在最后，确保它们就是 rollout 开始
前的最终全局 RNG 状态。

`model.set_random_seed()` 对当前三条实际随机链路不是额外必需条件，但仍调用
它以同步 SB3 的 action space 和可能附着的 VecEnv。SB3 2.3.2 的该方法还会
重设 Python、NumPy、Torch，却**不会**更新 `model.seed` 属性，所以 runner
随后显式把该属性更新为 CLI seed。三条必须受控的 legacy 链路是：

- `SentencesManager.reset()` 用模块级 `random` 抽句子；
- `SentenceReadingEnv._get_obs()` 用模块级 `np.random` 加观测噪声；
- `model.predict(deterministic=False)` 用 Torch RNG 抽样动作。

新 `run_manifest.json` 记录
`seed_applied_after_checkpoint_load: true`、`model_seed_original: 42`、
`model_seed_effective: <CLI seed>`，并逐项记录四件套及
`model.set_random_seed()` 是否调用。seed 43 的两次独立 100-episode 回归运行
得到相同 SHA-256：`regression_stats.tsv` 均为
`4de18c7e19ec0d4f312f20b7ad61d21cbf7f9484034e278c3a93e28d90aff7b7`，
`metrics.json` 均为
`5b8347422661d288c69e8f608b906b0783ce91fedd1e408eb20924e27d23c890`。
修复后的四个 panel slope 样本 SD 均大于 0，完整结果如下节。

## Episode 数与种子敏感性

本节保留上文原始 100-episode 数字和既有 1000-episode 数字不变，再用修复后的
runner 独立扫描五个 seed。既有 1000-episode 运行使用 seed 42、
`w_regression_cost=0.8` 和随机动作采样，命令为：

```bash
PYTHONDONTWRITEBYTECODE=1 /home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/.conda-envs/nhb_reader/bin/python -m sentence_rr.legacy.run_legacy --episodes 1000 --seed 42 --out artifacts/legacy_reproduction_1000ep
```

命令退出码为 0，完成 1000/1000 episodes，产生 21,839 个逐词记录。`Δ` 仍定义
为“本轮减仓库 simulation 参照”；仓库参照来自同一个
`probabilities_four_panel_regression_stats.txt`。完整产物见
[`legacy_reproduction_1000ep/`](../artifacts/legacy_reproduction_1000ep/)。

| Panel | Intercept | 1000 ep slope | 参照 slope | Δ slope | 1000 ep R² | 参照 R² | Δ R² | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| skip_vs_length | 0.527592 | -0.020148 | -0.022851 | +0.002703 | 0.625304 | 0.726898 | -0.101594 | 20 |
| skip_vs_logit_predictability | 0.544126 | +0.036095 | +0.031521 | +0.004574 | 0.300124 | 0.200970 | +0.099154 | 12 |
| skip_vs_log_frequency | 0.399378 | +0.019603 | +0.027402 | -0.007799 | 0.473150 | 0.739356 | -0.266206 | 12 |
| regression_vs_difficulty | -0.135797 | +0.382350 | +0.285148 | +0.097202 | 0.846662 | 0.510718 | +0.335944 | 12 |

该 1000-episode 产物生成于 seed 时序修复之前，本轮按要求未改写或重跑；其中
`skip_vs_logit_predictability` 的 `+0.036095` 保留作为大样本方向参照。由于旧
runner 没有在加载后显式重设 RNG，它与下表修复后的 seed 42 不是严格相同 RNG
流的配对实验，不能用两点差值估计收敛速度。

修复后的 100-episode 扫描分别向 CLI 请求 seed 42、43、44、45、46；五条命令
均退出码为 0。下表每格为 `slope / R²`；末列使用 `metrics.json` 中未舍入 slope
计算样本标准差（分母 `n-1`），再显示六位小数。逐次完整产物和机械汇总表见
[`legacy_reproduction_seedsweep/`](../artifacts/legacy_reproduction_seedsweep/) 和
[`summary.tsv`](../artifacts/legacy_reproduction_seedsweep/summary.tsv)。

| Panel | seed 42 | seed 43 | seed 44 | seed 45 | seed 46 | slope 均值 ± SD |
|---|---:|---:|---:|---:|---:|---:|
| skip_vs_length | -0.015432 / 0.135393 | -0.031180 / 0.489365 | -0.007799 / 0.039515 | -0.010516 / 0.107415 | -0.027254 / 0.516505 | -0.018436 ± 0.010309 |
| skip_vs_logit_predictability | -0.035459 / 0.221509 | -0.002711 / 0.005489 | -0.025610 / 0.227256 | +0.020394 / 0.042628 | +0.025934 / 0.188817 | -0.003491 ± 0.027149 |
| skip_vs_log_frequency | +0.027491 / 0.450893 | +0.006146 / 0.019862 | +0.017081 / 0.164049 | +0.027815 / 0.443905 | +0.017496 / 0.405991 | +0.019206 ± 0.008955 |
| regression_vs_difficulty | +0.328728 / 0.211319 | +0.489211 / 0.777846 | +0.354178 / 0.615849 | +0.422236 / 0.752125 | +0.384245 / 0.878914 | +0.395720 ± 0.062827 |

### 判定

**覆盖 0。** 修复后 `skip_vs_logit_predictability` 的五个 100-episode slope
为 `-0.035459, -0.002711, -0.025610, +0.020394, +0.025934`，3 个为负、
2 个为正；经验范围 `[-0.035459, +0.025934]` 跨过 0。均值
`-0.003491` 加减一个样本 SD `0.027149` 得到约
`[-0.030639, +0.023658]`，同样覆盖 0。因此，上文原始 100-episode
`-0.045362` 的负号不具跨 seed 稳定性。

作为同节的大样本对比，保留的 1000-episode slope 是 `+0.036095`，与仓库
参照 `+0.031521` 同号，差值 `+0.004574`；逐词记录由原始 100-episode 的
2,107 增至 21,839，词长非空箱由 18 增至 20。修复后的跨 seed 分布与该
1000-episode 正值共同支持“100 episodes 下符号受有限样本与随机轨迹影响”，
而不支持稳定的系统性负斜率。由于 1000-episode 是修复前保留产物，更严格的
episode 数收敛结论仍需用修复后 runner 对每个 seed 做配对的 100/1000ep 扫描；
本轮不把现有两组结果夸大为这种配对证据，也仍**不声称精确复现论文结果**。
