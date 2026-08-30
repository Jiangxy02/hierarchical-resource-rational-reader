# Task handoff

项目：
sentence_rr unified cognitive no-op scaffold
仓库：
`hierarchical-resource-rational-reader`
工作分支：
`exp/unified-cogrl-noop`
基线分支：
`single-sentence-reader-ideal-reference`
基线 commit：
`3f266317a3cc7e1e48382274b58d453b20243b92`
工作 commit：
implementation scaffold `62cd24a8da668cf137fe298fed1aeb39823a385b`; final pin/evidence is the branch HEAD containing this handoff
统一契约版本：
`1.0`
共享 Core 版本：
`feat/contract-v1-noop @ 98481976b73309c6e1ba431edd99fd7492713d44`（Python 3.10 verified、enabled mechanisms fail closed，未合并 main）

## 阶段

本阶段目标：
只增加 reading 侧透明 no-op 骨架、文档 pin 和回归测试，不导入共享 Core，不改变现有 env/reward/mechanism 行为。
本阶段实际完成：
已建立 branch-local no-op profile/config、adapter、diagnostics 与三组回归测试；所有 Core-8 默认关闭；未接入共享 Core。

## 改动

修改文件：
`AGENTS.md`；`AGENT_LOG.md`；`docs/cognitive/*`；`sentence_rr/cognitive/*`；`sentence_rr/tests/cognitive/*`
直接改变的中间变量：
无。adapter 仅转抄原生 observation、action mask、reward、termination/truncation、elapsed time 和 native trace。

## No-op 等价

- observation：固定 seed + 固定动作序列下与原生 env 完全一致。
- action mask：reset/step 后与原生 env 完全一致，并透传给 mask-aware policy。
- reward：固定 seed + 固定动作序列下逐步完全一致。
- termination/truncation：固定 seed + 固定动作序列下完全一致。
- deterministic action：adapter 仅透传原生 mask 给 policy，不改 action 选择。
- elapsed time / native trajectory：adapter 只把原生 step duration 纯转换为秒，并转抄原生 episode log。
- random stream：通过 baseline-vs-adapter exact replay 间接锁住；adapter 不额外采样。

## 测试

- 命令：Ubuntu 项目环境 `python -m pytest sentence_rr/tests/cognitive -q -p no:cacheprovider`；完整套件 `python -m pytest sentence_rr/tests -q -p no:cacheprovider`
- passed：认知套件 `4 passed in 0.16s`；完整套件 `166 passed`
- failed：完整套件 `1 failed`，原始根因是 tracked `summary.json` 引用被 `.gitignore` 排除且 clean worktree 不存在的 `ledger_*.jsonl`
- 未运行：完整训练；Mac 默认解释器的 env-level tests 因 `ModuleNotFoundError: No module named 'gymnasium'` 跳过，已由 Ubuntu 4/4 结果覆盖。

## 边界与冲突

未改变的原生行为：
`sentence_rr/envs/sentence_rr_env.py`、reward、memory、perception、belief update 全未改动。
发现的 HTML / 代码冲突：
本仓库 README 与当前治理 spec 同时出现两套动作时长：v1 `225/235/275 ms`，v2 ideal `225/30/250 ms`。
需要总控决定的 RFC：
`memory_retention_lambda` 如何基于真实物理秒映射到统一 `B1`，以及 v1/v2 timing split 的治理口径。
当前阻塞：
clean-clone reward-ledger artifact contract 尚未自包含；`memory_retention_lambda` 的秒级 `B1` 映射与 v1/v2 timing split 仍未裁决。本分支保持 no-op，不做正式 Core 接线。

## 下一阶段许可

- 继续工程接入：NO（先修复 clean-clone baseline artifact contract）
- smoke training：NO
- 正式训练：NO
