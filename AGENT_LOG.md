## [2026-08-30 20:18 CST] 收敛 Reading 仓库规则

- **意图**: 为 sentence_rr 的 Core 接入 worktree 写简洁可执行的 `AGENTS.md`，锁住 clean-baseline repair/no-op 范围、原生语义和真实测试入口。
- **改动**: `AGENTS.md:1-12` 明确只用 `wt-cogrl-reading/exp/unified-cogrl-noop`、禁止复制 dirty 历史 worktree、读取 cognitive docs、正式接线/机制/训练 No-Go、保护 SKIP/mask/timing/RNG，并写入 cognitive 与完整测试命令；未修改 reading 代码。
- **结果**: 部分成。Ubuntu cognitive suite 为 `4 passed in 0.16s`；完整 suite 为 `166 passed, 1 failed in 27.85s`，失败原文仍是 `summary references missing artifact: .../ledger_all_read.jsonl`。AGENTS 明确禁止跳过或弱化该失败。
- **决策**: 把 clean-baseline 修复写成当前首要 scope，而不是泛写“等待 Core freeze”，因为 Core 已冻结，真实阻塞是 ignored ledger 不自包含。
- **坑**: 无。
- **下一步**: 修复 clean-clone reward-ledger artifact contract；完成前不接正式 Core、不启用机制、不训练。

## [2026-08-30 17:24 CST] 前移 reading Core fail-closed pin

- **意图**: 把 reading no-op 分支固定到独立 review 修复后的 Shared Core，避免继续引用 enabled 机制会静默 no-op、Packet 校验不完整的旧 snapshot。
- **改动**: `docs/cognitive/{CONTRACT_PIN,STATUS,HANDOFF,OPEN_QUESTIONS}.md` 将 Core pin 从 `d830a61` 前移到 `98481976b73309c6e1ba431edd99fd7492713d44`，注明 Python 3.10 验证与 fail-closed 边界。
- **结果**: 成。只改治理 pin，没有改 reading Adapter/env/tests；Shared Core 在 Ubuntu Python 3.10.12 为 `14 tests / OK`。
- **决策**: 不因 pin 更新解除 reading No-Go；clean baseline ledger 缺件仍是优先阻塞，所有机制仍关闭。
- **坑**: `OPEN_QUESTIONS.md` 仍残留更早 `448d099` pin，独立 review 将其识别为 stale duplicate；本次统一清除。
- **下一步**: 解决 clean-clone reward-ledger artifact contract 后重跑完整 reading gate；通过前不接正式 Core。

## [2026-08-30 17:02 CST] 用 Ubuntu 证据收紧 reading gate

- **意图**: 把 Reading contract pin 前移到 Python 3.10 实测后的 Shared Core，并在真正的 Ubuntu clean worktree 运行认知与完整基线测试，不能沿用 dirty worktree 的假绿结果。
- **改动**: `docs/cognitive/CONTRACT_PIN.md` 与 `STATUS.md` pin 到 Core `d830a61ae5cfcf0e8683d783b37806ba7aa97279`；`BASELINE.md` 与 `HANDOFF.md` 记录 clean-worktree reward-ledger 缺件根因、真实测试结果和 No-Go。
- **结果**: 部分成。Ubuntu `sentence_rr/tests/cognitive` 为 `4 passed in 0.16s`；完整 `sentence_rr/tests` 为 `166 passed, 1 failed in 35.48s`。失败原文：`summary references missing artifact: .../ledger_all_read.jsonl`；`git check-ignore` 证明这些 `ledger_*.jsonl` 被 `.gitignore:249` 明确排除。
- **决策**: 不复制含 24 项未提交改动的旧 worktree，也不 skip/删除断言；将它定性为冻结基线打包契约不自包含，并把继续工程接入改为 NO，直到基线能在 clean clone 自证。
- **坑**: 旧审计的 `211 passed` 来自保留了本地 ignored ledger 和额外 T7c 文件的 dirty worktree，不能作为 `3f26631` clean baseline 的可重复证据。
- **下一步**: 由阅读基线维护者决定提交可再生 ledger、提供外部受控 artifact，或重设计 artifact acceptance contract；完成前不接正式 Core、不启用机制、不训练。

## [2026-08-30 16:49 CST] 建 reading no-op 骨架

- **意图**: 在 `exp/unified-cogrl-noop` 上只加 reading 侧可验证 no-op 骨架，固定 shared Core snapshot，不能改现有 env/reward/mechanism，也不能做完整训练。
- **改动**: `AGENTS.md:1-10` 新增本仓库规则；`docs/cognitive/CONTRACT_PIN.md:1-19`、`INTEGRATION_SPEC.md:1-32`、`BASELINE.md:1-26`、`STATUS.md:1-22`、`HANDOFF.md:1-66`、`OPEN_QUESTIONS.md:1-7` 建立契约 pin、基线、状态与交接；`sentence_rr/cognitive/config.py:1-101`、`adapter.py:1-102`、`diagnostics.py:1-47`、`__init__.py:1-52` 新增 no-op profile / wrapper / 归一化诊断；`sentence_rr/tests/cognitive/test_noop_equivalence.py:1-100`、`test_action_mask_unchanged.py:1-76`、`test_mechanism_locality.py:1-36` 新增 no-op 回归测试。
- **结果**: 成。`python -m pytest sentence_rr/tests/cognitive -q` -> `2 passed, 2 skipped in 0.32s`；`python -m compileall sentence_rr/cognitive sentence_rr/tests/cognitive docs/cognitive` 通过；`git diff --check` 通过。已把 shared Core pin 到 `feat/contract-v1-noop@448d099985e55e87c099162105a3c3100adc35e3`。
- **决策**: 选“新增 branch-local wrapper + profile 骨架 + 文档 pin”，不改 `sentence_rr/envs/sentence_rr_env.py`。因为本阶段目标是 all-off 等价和 future hook 位，直接碰 env 会扩大风险并破坏 no-op 审计边界。
- **坑**: 默认解释器缺依赖，原始错误：`ModuleNotFoundError: No module named 'gymnasium'`。第一次把 `pytest.importorskip("gymnasium")` 放在 env import 后面，仍在 collection 阶段炸掉；后改成测试文件顶部 skip，并把 `sentence_rr.cognitive.__init__` 改成延迟导入才稳定。
- **下一步**: Ubuntu worktree 上用项目环境重跑 `sentence_rr/tests/cognitive/test_noop_equivalence.py` 和 `test_action_mask_unchanged.py`，补足真正的 env-level no-op 回放证据；随后再决定正式 Core 接线点。
