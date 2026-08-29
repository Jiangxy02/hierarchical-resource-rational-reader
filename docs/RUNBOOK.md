# 单层句子阅读模型运行手册

本手册只记录本轮实际执行成功、且当前代码仍可运行的命令。命令工作目录均为
`/home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/code/wt-sentence-rr`。
其中训练与分析命令会写入指定目录；若要保留现有正式产物，复跑前应另选
`--out`，不要覆盖本轮证据。

## 环境、worktree 与分支

```bash
ROOT=/home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读
WT=$ROOT/code/wt-sentence-rr
PY=$ROOT/.conda-envs/nhb_reader/bin/python
cd "$WT"
```

解释器绝对路径：

```text
/home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/.conda-envs/nhb_reader/bin/python
```

运行时版本来自
`artifacts/legacy_reproduction/versions.json`，不是由本文凭记忆填写：

| 组件 | 运行时版本 |
|---|---|
| Python | 3.10.13 |
| NumPy | 1.26.4 |
| PyTorch | 2.4.1+cu121 |
| Stable-Baselines3 | 2.3.2 |
| Gymnasium | 0.29.1 |
| pandas | 2.3.3 |
| matplotlib | 3.10.9 |
| SciPy | 1.15.3 |
| statsmodels | 0.14.5 |
| PyYAML | 6.0.3 |
| cloudpickle | 3.1.0 |

同一文件记录 checkpoint 创建环境为 PyTorch 1.13.1+cu117、NumPy 1.22.4、
SB3 2.3.2、Gymnasium 0.29.1、Cloudpickle 3.1.0；这是 checkpoint metadata，
不要与当前 runtime 混写。

本轮实际用于确认隔离工作树和分支的命令：

```bash
git worktree list
git branch --show-current
git rev-parse --short HEAD
```

目标应包含 `code/wt-sentence-rr [single-sentence-reader-v1]`；基准 commit 是
`f8425d6`。主克隆位于 `$ROOT/code/hierarchical-resource-rational-reader`。

## Legacy 复现

### 100 episodes

```bash
PYTHONDONTWRITEBYTECODE=1 "$PY" -m sentence_rr.scripts.reproduce_legacy --episodes 100 --seed 42
```

产物目录：`artifacts/legacy_reproduction/`。其中有
`metrics.json`、`episode_logs.jsonl`（100 行）、`word_level.csv`、
`run_manifest.json`、`resolved_config.yaml`、`versions.json`、
`load_report.json`、`regression_stats.tsv` 和四张 PNG。实际 command 和 cwd
也固化在 `run_manifest.json`。

### 1000 episodes

```bash
PYTHONDONTWRITEBYTECODE=1 "$PY" -m sentence_rr.legacy.run_legacy --episodes 1000 --seed 42 --out artifacts/legacy_reproduction_1000ep
```

产物目录：`artifacts/legacy_reproduction_1000ep/`。该目录包含同样的 12 类
正式产物，`episode_logs.jsonl` 为 1000 行。该运行生成于 seed 时序修复之前；
不得把它与修复后 seed 42 当作严格配对。

### 修复后的 seed sweep

以下五条均实际逐条完成：

```bash
PYTHONDONTWRITEBYTECODE=1 "$PY" -m sentence_rr.legacy.run_legacy --episodes 100 --seed 42 --out artifacts/legacy_reproduction_seedsweep/seed42
PYTHONDONTWRITEBYTECODE=1 "$PY" -m sentence_rr.legacy.run_legacy --episodes 100 --seed 43 --out artifacts/legacy_reproduction_seedsweep/seed43
PYTHONDONTWRITEBYTECODE=1 "$PY" -m sentence_rr.legacy.run_legacy --episodes 100 --seed 44 --out artifacts/legacy_reproduction_seedsweep/seed44
PYTHONDONTWRITEBYTECODE=1 "$PY" -m sentence_rr.legacy.run_legacy --episodes 100 --seed 45 --out artifacts/legacy_reproduction_seedsweep/seed45
PYTHONDONTWRITEBYTECODE=1 "$PY" -m sentence_rr.legacy.run_legacy --episodes 100 --seed 46 --out artifacts/legacy_reproduction_seedsweep/seed46
```

每个 `seedNN/` 有 12 个完整运行文件；机械汇总位于
`artifacts/legacy_reproduction_seedsweep/summary.tsv`。每个
`run_manifest.json` 都应有 `seed_applied_after_checkpoint_load=true` 与对应
`model_seed_effective`。

## 环境验收

两个配置均实际通过 SB3 `check_env`，warning count 为 0：

```bash
"$PY" -m sentence_rr.scripts.check_env --config sentence_rr/configs/mechanism_v1_ordinary.yaml
"$PY" -m sentence_rr.scripts.check_env --config sentence_rr/configs/mechanism_v1_time_pressure.yaml
```

产物分别为：

- `artifacts/check_env/mechanism_v1_ordinary/{resolved_config.yaml,check_env_report.json}`
- `artifacts/check_env/mechanism_v1_time_pressure/{resolved_config.yaml,check_env_report.json}`

`check_env` 按锁定例外只写这两个文件，不生成通用四件套。

## 估值标定网格 v3

```bash
"$PY" artifacts/valuation_calibration/run_grid_v3.py
```

产物：

- `artifacts/valuation_calibration/grid_results_v3.csv`：240 个预注册平衡
  fractional-factorial 组合；
- `artifacts/valuation_calibration/calibration_summary_v3.json`：18 个 eligible
  组合和选中的 combination 94；
- `artifacts/valuation_calibration/run_grid_v3.py`：生成器本身。

旧的 `grid_results.csv` 与 `grid_results_v2.csv` 是历史阶段产物，不是 v3
命令的输出，也不应覆盖 v3 结论。

## Smoke training

两次正式 smoke 均为 60000 actual timesteps、8 个 env。run manifest 记录的是
直接运行脚本文件的命令：

```bash
"$PY" sentence_rr/scripts/train.py --config sentence_rr/configs/mechanism_v1_smoke.yaml --out artifacts/smoke_training/ordinary
"$PY" sentence_rr/scripts/train.py --config sentence_rr/configs/mechanism_v1_time_pressure.yaml --out artifacts/smoke_training/time_pressure
```

每个输出目录包含：

```text
model.zip
resolved_config.yaml
metrics.json
episode_logs.jsonl
run_manifest.json
```

路径分别是 `artifacts/smoke_training/ordinary/` 与
`artifacts/smoke_training/time_pressure/`。这两次训练是 smoke 级连通性与
数值稳定性验证，不是最终行为拟合。

## Test split evaluation

```bash
"$PY" sentence_rr/scripts/evaluate.py --config sentence_rr/configs/mechanism_v1_smoke.yaml --checkpoint artifacts/smoke_training/ordinary/model.zip --split test --out artifacts/evaluation/ordinary_test
"$PY" sentence_rr/scripts/evaluate.py --config sentence_rr/configs/mechanism_v1_time_pressure.yaml --checkpoint artifacts/smoke_training/time_pressure/model.zip --split test --out artifacts/evaluation/time_pressure_test
```

标准 CLI 产物为各目录下
`resolved_config.yaml`、`metrics.json`、`episode_logs.jsonl` 和
`run_manifest.json`。T4c2 同一评价阶段另生成了公平的完整 test-split
`fixed_policy_comparison.json`；它让 PPO 与所有固定策略逐一看到相同的 60 个
唯一 sentence id 和 episode seed。目录：

- `artifacts/evaluation/ordinary_test/`
- `artifacts/evaluation/time_pressure_test/`

## Fixed-policy mechanism sensitivity

三条正式命令都冻结 ordinary smoke checkpoint，只改变环境机制，并在 validation
split 对 `θ-δ, θ, θ+δ` 使用相同 sentence indices 和 episode seeds：

```bash
"$PY" sentence_rr/scripts/mechanism_sensitivity.py --config sentence_rr/configs/mechanism_v1_smoke.yaml --checkpoint artifacts/smoke_training/ordinary/model.zip --mechanism perception_noise_sigma --split validation
"$PY" sentence_rr/scripts/mechanism_sensitivity.py --config sentence_rr/configs/mechanism_v1_smoke.yaml --checkpoint artifacts/smoke_training/ordinary/model.zip --mechanism memory_capacity_k --split validation
"$PY" sentence_rr/scripts/mechanism_sensitivity.py --config sentence_rr/configs/mechanism_v1_smoke.yaml --checkpoint artifacts/smoke_training/ordinary/model.zip --mechanism memory_retention_lambda --split validation
```

每条命令在
`artifacts/mechanism_sensitivity/<mechanism>/` 下生成：

```text
resolved_config.yaml
metrics.json
episode_logs.jsonl
run_manifest.json
sensitivity_report.json
```

三个实际中心点/扰动分别为 `0.1±0.02`、`4±1`、`0.98±0.02`；每个 condition
有 60 个配对 episode。`sensitivity_report.json` 保存 7 个锁定行为指标的原值、
中心差分与标准化响应。

### Additive 与 logit-Gaussian 对照

这两条脚本也实际执行过：

```bash
"$PY" artifacts/mechanism_sensitivity/perception_noise_sigma_logit/run_sensitivity.py
"$PY" artifacts/mechanism_sensitivity/perception_noise_sigma_logit/compare_signs.py
```

产物目录：
`artifacts/mechanism_sensitivity/perception_noise_sigma_logit/`。核心文件是
`scale_calibration.json`、`sensitivity_report.json` 与
`sign_comparison.json`；标准四件套和 episode log 也在同目录。

## 感知截断偏差测量

```bash
"$PY" artifacts/perception_bias/measure_bias.py
```

产物：

- `artifacts/perception_bias/bias_report.json`
- `artifacts/perception_bias/bias_table.csv`
- `artifacts/perception_bias/bias_heatmap.png`

脚本使用 seed 20260828，63 个 `q×sigma` cell，每格 500000 个 Monte Carlo
样本，并同时计算精确双边解析均值。

## Pytest 全集

本轮最终验收实际运行：

```bash
"$PY" -m pytest sentence_rr/tests -q
```

测试只输出到终端，不写正式 artifact。21 条验收需求到实际 pytest node 的映射
在 `sentence_rr/tests/TEST_MAP.md`；测试文件数多于 21，因为一条需求可由多个
边界 case 覆盖。

## Adapted-policy sensitivity — 未执行

**状态：未执行。** 当前
`artifacts/mechanism_sensitivity/adapted_policy_manifest.json` 明确记录
`executed: false`。它只生成了最后一次
`memory_retention_lambda={0.96,0.98,1.0}` 的三个重训练/评价计划，预计每个
训练 60000 timesteps；没有创建 `artifacts/mechanism_sensitivity/adapted_policy/`
下的 checkpoint，也没有任何 adapted-policy 结果。

manifest 内的 `train_command` 和 `evaluation_command` 是未来计划，**不是本轮
跑过的命令**。不得把上述 fixed-policy sensitivity 解释成 agent 在机制变化后
已经重新学习出的 adapted behavior。
