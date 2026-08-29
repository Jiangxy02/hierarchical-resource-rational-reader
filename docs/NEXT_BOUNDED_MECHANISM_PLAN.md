# 下一阶段：有界认知机制的顺序计划

## 当前入口状态

T7a 的 exact environment gate 已通过，但 learned `ideal_rational` policy 仍有跨 seed
决策边界漂移：micro exact 一致率为 80%/95%/85%，只有 seed 43 同时满足 micro 与
L=2..8 两种 `>=90%` 门槛。当前状态因此是：

**NOT_READY_FOR_ADDING_COGNITIVE_BOUNDS**

本计划描述阻塞解除后的执行顺序，不授权现在开始训练有界 agent，也不把当前参数
解释为人类行为参数。

## 所有级别固定不变的实验契约

五个级别使用同一份可比较契约：

- **相同任务**：同一 `ideal_rational_reader` 任务、同一 processed data 与固定
  train/validation/test split、同一 READ/SKIP/REGRESS/STOP 动作语义。
- **相同 reward**：保持 `per_word` comprehension utility、动作时间/effort、
  `understood_threshold`、missed-information cost 和所有 terminal cost 不变。
- **相同 observation interface**：保持 `environment_semantics_version=v2_ideal`、
  `observation_schema_version=srr-obs-v2`、维度、顺序、缩放与 action mask 契约不变。
- **只改对应 cognitive bound**：不得同时调 task truth、reward、理解阈值、网络规模
  或 gate 判据来补偿结果。
- **每一级重新训练 adapted policy**：每个条件从独立初始化按相同 seed 集重新训练；
  fixed-policy rollout 可以作为附加诊断，但不能冒充 agent 已适应新机制。
- **相同评价口径**：报告 invalid-action rate、READ/SKIP/REGRESS、information
  coverage、return、与可用 reference/exact policy 的一致率，并保存 resolved config、
  checkpoint、manifest 和 episode logs。

为保证单机制归因，第 2--4 级是相对第 1 级的**单边界实验臂**：未轮到的限制保持
中性，不把上一单机制臂的 bound 自动带入下一臂。第 5 级才把前三个已锁定 bound
同时启用。这样“combined”不会与第 4 级重复。

## 五级顺序

| 级别 | Cognitive bounds | 本级唯一允许的机制变化 | Adapted-policy 要求 | 进入下一级前的证据 |
|---:|---|---|---|---|
| 1 | **ideal reference** | `perception_noise_sigma=0`、`memory_capacity_k>=65`、`memory_retention_lambda=1`；motor/action/time-estimation 扰动为 0 | 先把无约束 rational policy 训练到跨 seed 稳定；这是所有差分的共同基线 | 本文下方“T7a 阻塞解除门槛”全部通过 |
| 2 | **+ perception noise** | 只把 `perception_noise_sigma` 从 0 改为预注册的非零值；memory capacity/retention 保持中性 | 每个噪声条件独立重训三 seed adapted policy；同时保留同 episode pairs 的 fixed-policy 诊断 | 信号分布、条件均值/方差、边界偏差和三 seed 学习稳定性通过；不得用 reward 改动抵消噪声 |
| 3 | **+ memory capacity** | 回到 ideal 的无噪声/无衰减条件，只把 `memory_capacity_k` 从 `>=65` 改为预注册的有限容量 | 每个 k 独立重训 adapted policy；验证 LRU 占用、逐出和句长分层表现 | 容量变化只通过 memory state 生效；短句/长句结果和三 seed 稳定性满足预注册标准 |
| 4 | **+ memory decay** | 回到 ideal 的无噪声/无限容量条件，只把 `memory_retention_lambda` 从 1 改为预注册的 `<1` 值；其余 memory 规则不变 | 每个 lambda 独立重训 adapted policy；按时间距/回视位置分层报告 | 衰减轨迹、无衰减对照、数值稳定性和三 seed adapted-policy 验收通过 |
| 5 | **combined bounded agent** | 同时启用第 2--4 级已分别锁定的 perception noise、有限 capacity 和 memory decay；不新增第四种机制 | 对组合条件重新训练独立 adapted policy，不能复用任一单机制 checkpoint 作为最终结果 | 组合 config 与三个单机制取值一致；交互效应、三 seed 稳健性和完整回归均通过后，才可讨论后续行为拟合 |

如果研究目标改为累计阶梯，也必须另立实验名和 manifest；不能把上述单机制臂与累计
臂混在同一图或同一 adapted-policy 结论中。

## T7a 阻塞解除门槛

进入第 2 级前，必须先解决 `docs/OPEN_ISSUES.md` 的
`T7a / BLOCKING_NEXT_STAGE`，至少满足以下条件：

1. **PPO 决策边界跨 seed 稳定。** 在一套 seed-independent 配置和预注册 checkpoint
   选择规则下，seed 42/43/44 都要同时达到 micro 与 L=2..8 两个 `>=90%` 一致率
   门槛。当前经验 q 阈值 `0.405947/0.472627/0.691581` 相对理论
   `0.5997667` 漂移过大，尚未通过。
2. **延长训练不再重新塌缩或反向偏移。** 当前公共有效点只有 20,480 steps；诊断
   已观察到更长训练回到全 READ、提前 STOP 或 q/action 方向反转。必须预注册按 q
   与句长分层的 validation 规则，并证明同一训练设置在三 seed 没有相互冲突的有效
   checkpoint 窗口。
3. **不改问题真值换取通过。** exact gate 仍须 14/14 PASS，`b7_satisfied=true`，
   task truth、reward、`understood_threshold`、网络 `[64,64]` 与 gate 判据均保持
   锁定；训练与评价 `invalid_action_rate` 继续为 0。
4. **完成 advantage/value 偏差诊断。** 先按 preview q 与句长检查 advantage、value
   和 action boundary，再在现有约束内评估 `target_kl`、clip range、GAE lambda 与
   value-loss balance。不得按 exact fixtures 为每个 seed 单独挑 checkpoint。

上述门槛在后续每一级也重复适用：当前级的 adapted policy 若不稳定，就停在当前级
诊断，不能把不稳定传播到下一级后再归因于新 cognitive bound。

## 人类参数拟合前的额外门槛

即使五级工程比较通过，也不能立即声称拟合了人类阅读。至少还要：

- 用版本化 causal-LM 预处理替换只依赖词长/词频的 preview placeholder，并从 reward
  标定与训练起重跑；
- 用行为数据校准 `time_cost_per_ms`、每词理解效用、动作时长/effort 与 cognitive
  bound 数值；
- 解决 legacy q 的 82.4% 顶格与 11.9% 无 preview 所导致的证据可识别性问题；
- 将 motor noise 建立在空间落点表示上，而不是随机翻转离散动作。

这些要求属于“可解释为人类参数”的门槛，不得用五级管线可运行来替代。
