# Reading contract pin

- task_repo: `hierarchical-resource-rational-reader`
- task_branch: `exp/unified-cogrl-noop`
- baseline_branch: `single-sentence-reader-ideal-reference`
- baseline_commit: `3f266317a3cc7e1e48382274b58d453b20243b92`
- unified_contract_version: `1.0`
- unified_contract_source: `机制加入方法/contracts/UNIFIED_COGNITIVE_CONTRACT_v1.0.md`
- packet_schema_version: `1.0`
- shared_test_spec_version: `1.0`
- core_branch: `feat/contract-v1-noop`
- core_contract_tag: `v1.0`
- core_commit: `98481976b73309c6e1ba431edd99fd7492713d44`

## Constraints

- Core-8 stays all-off in this repository during this no-op phase even though the shared Core snapshot is now frozen on a feature branch.
- The pinned shared Core snapshot is `feat/contract-v1-noop@98481976b73309c6e1ba431edd99fd7492713d44`; it is Python 3.10 compatible, fail-closed for unimplemented mechanisms, and is not merged to `main`.
- `legacy_equivalent`, `cognitive_ideal`, and `cognitive_bounded` are local no-op profile names only in this phase.
