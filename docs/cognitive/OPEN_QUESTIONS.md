# Reading open questions

1. `memory_retention_lambda` 当前在 `sentence_rr/envs/sentence_rr_env.py` 中按每 step 调一次 `decay_step(...)`；它何时、如何合法转换成统一契约要求的秒级 `tau_M_s`？
2. v1 配置使用 `READ=225 ms`, `SKIP=235 ms`, `REGRESS=275 ms`，而 `ideal_rational_reader.yaml` 使用 `READ=225 ms`, `SKIP=30 ms`, `REGRESS=250 ms`。哪一组才是未来 unified adapter 的基线时间学解释？
3. 当前 `preview_signal` 在 `_observation()` 中会直接走采样路径；Phase 1 adapter 必须避免第二次采样，因此正式 Core 接线时 packet 生成点应落在 native step 之后还是 observation 构造之前？
4. `read_gain` / `skip_gain` 在当前仓库内是 evidence-strength 参数，不等同于 unified `B2`。若未来需要 unified `B2`，native gain 与 Core gain 的先后顺序必须单独裁决。
5. 当前 branch 已 pin `feat/contract-v1-noop@98481976b73309c6e1ba431edd99fd7492713d44` 作为 fail-closed feature-branch snapshot；后续若 Core 再改 contract，reading 侧必须重新 pin，不能沿用旧 snapshot 假定兼容。
