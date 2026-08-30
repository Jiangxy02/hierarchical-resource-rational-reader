## [2026-08-30 16:49 CST] 建 reading no-op 骨架

- **意图**: 在 `exp/unified-cogrl-noop` 上只加 reading 侧可验证 no-op 骨架，固定 shared Core snapshot，不能改现有 env/reward/mechanism，也不能做完整训练。
- **改动**: `AGENTS.md:1-10` 新增本仓库规则；`docs/cognitive/CONTRACT_PIN.md:1-19`、`INTEGRATION_SPEC.md:1-32`、`BASELINE.md:1-26`、`STATUS.md:1-22`、`HANDOFF.md:1-66`、`OPEN_QUESTIONS.md:1-7` 建立契约 pin、基线、状态与交接；`sentence_rr/cognitive/config.py:1-101`、`adapter.py:1-102`、`diagnostics.py:1-47`、`__init__.py:1-52` 新增 no-op profile / wrapper / 归一化诊断；`sentence_rr/tests/cognitive/test_noop_equivalence.py:1-100`、`test_action_mask_unchanged.py:1-76`、`test_mechanism_locality.py:1-36` 新增 no-op 回归测试。
- **结果**: 成。`python -m pytest sentence_rr/tests/cognitive -q` -> `2 passed, 2 skipped in 0.32s`；`python -m compileall sentence_rr/cognitive sentence_rr/tests/cognitive docs/cognitive` 通过；`git diff --check` 通过。已把 shared Core pin 到 `feat/contract-v1-noop@448d099985e55e87c099162105a3c3100adc35e3`。
- **决策**: 选“新增 branch-local wrapper + profile 骨架 + 文档 pin”，不改 `sentence_rr/envs/sentence_rr_env.py`。因为本阶段目标是 all-off 等价和 future hook 位，直接碰 env 会扩大风险并破坏 no-op 审计边界。
- **坑**: 默认解释器缺依赖，原始错误：`ModuleNotFoundError: No module named 'gymnasium'`。第一次把 `pytest.importorskip("gymnasium")` 放在 env import 后面，仍在 collection 阶段炸掉；后改成测试文件顶部 skip，并把 `sentence_rr.cognitive.__init__` 改成延迟导入才稳定。
- **下一步**: Ubuntu worktree 上用项目环境重跑 `sentence_rr/tests/cognitive/test_noop_equivalence.py` 和 `test_action_mask_unchanged.py`，补足真正的 env-level no-op 回放证据；随后再决定正式 Core 接线点。
