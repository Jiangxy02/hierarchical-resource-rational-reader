# T7a 信息核算与环境语义

本文定义 `environment_semantics_version: v1 | v2_ideal` 的信息、覆盖、奖励与
动作合法性契约。已落盘的配置必须显式写该字段；加载缺失字段的旧
`resolved_config.yaml` 会硬报错并提示“需显式迁移，禁止静默默认”。

## 四个不能混用的量

对词位 (i)：

1. `prior_i` 是本次读取前、仅由左侧上下文形成的预期。它属于 belief，不是本轮
   已获取信息。当前 processed dataset 尚无 causal-LM prior；v2 第一版使用不含未来
   信息的 `0.0` 无信息先验，micro task 可显式提供合成 `prior`。禁止拿 legacy
   双向 BERT q 充当 causal prior。
2. `evidence_strength` 是当前 READ、REGRESS 或 SKIP 实际送入 belief 更新的有界
   证据强度。
3. `posterior_belief_i` 保留增量 belief 语义：

   
   \[
   posterior_i = prior_i + evidence_i(1-prior_i).
   \]

   重复采样时，动作前的当前 posterior 是下一次更新的 prior；原始左上下文先验仍
   单独保存在 `priors` 中。
4. `acquired_information_i` 是独立的、由有限信息格映射出的实际获取量。v2 理解
   只从它计算，不从 prior、posterior belief、游标或位置覆盖计算。

环境在 `info` 中分别输出 `priors`、每步 evidence event、`beliefs`、
`information_levels` 和 `acquired_information`，便于逐词审计。

## 有限信息格

每词状态为 `{0, 1, 2}`：

| level | 含义 | 动作转移 | 数值映射 |
|---:|---|---|---:|
| 0 | 未获取 | 初始状态 | `0.0` |
| 1 | preview | SKIP 且该词有 preview、原状态为 0 | `preview_strength × causal_preview_quality_i` |
| 2 | full | READ 或 REGRESS | `1.0` |

SKIP 作用于已为 1 或 2 的同一词时保持不变。这是显式建模假设：从同一相对位置
发生的第二次旁中央凹瞥视不带来新增信息。它既防止把重复瞥视虚构成独立样本，也
使后续 exact solver 的状态空间保持有限；若未来要累积多次 preview，必须升级环境
语义版本。

硬边界如下：

- `0 <= preview_strength < 1`；
- 同一词 `preview_evidence <= full_read_evidence`，违反即报错；
- `has_preview=False` 时 preview evidence 是位级严格的 `0.0`，不加噪，也不调用
  RNG；
- READ/REGRESS 的 full level 映射恒为 1.0。`read_evidence` 仍单独决定 posterior
  belief，因此 belief 和 acquired information 不会被偷换。

## 三个覆盖量

设句长为 (L)，`ever_reached_i` 是显式布尔位图，(w_i\ge0) 是任务相关权重且
总和为正：

\[
frontier\_coverage = \frac{\sum_i 1[ever\_reached_i]}{L}
\]

它只会单调不降。它不是 `max(cursor)`，回视不会删掉历史到达位。

\[
cursor\_position = clip\left(\frac{cursor+1}{L},0,1\right)
\]

它描述当前游标，REGRESS 后可下降。

\[
information\_coverage =
\frac{\sum_i w_i\,acquired\_information_i}{\sum_i w_i}
\]

无任务标签的 processed dataset 默认所有 (w_i=1)；micro task 可手工指定非负
权重。v2 第一版定义：

\[
comprehension\_score = information\_coverage.
\]

`frontier_coverage` 绝不进入 comprehension 或终局理解奖励。sanity 配置下全 SKIP
会逐词到达句尾，得到 `frontier_coverage=1`，但 preview 关闭，因此
`information_coverage=comprehension_score=0`。这条轨迹是位置进展与理解分离的
回归门禁。

`coverage` 是兼容别名：v1 严格保留“belief>0 的词位比例”；v2 环境也输出该键并
令其等于 `information_coverage`，但新分析必须使用三个无歧义字段。聚合 metrics
同时输出 `frontier_coverage`、`cursor_position`、`information_coverage` 和
`comprehension_score`。

## Preview 质量来源

`preview_quality_source` 有三个锁定值：

- `none`：完全关闭 preview。即使原数据有候选，SKIP 也得到严格零信息；用于
  `ideal_accuracy_sanity.yaml`。
- `length_frequency_causal_placeholder`：只使用旁中央凹可得的 `word_length` 与
  unigram `log_frequency`：

  
  \[
  quality=0.05+0.90\,\sigma(0.85(logfreq-2)-0.35(length-4)).
  \]

  固定其他量时，词越短或频率越高，质量严格越高；输出有界于 `(0.05, 0.95)`。
  这是等待 causal LM 预处理完成前的占位，不是经验估计，也不是人类 preview
  质量拟合值。它不使用目标词右侧上下文或 legacy q。
- `legacy_bidirectional_q`：只允许 v1，已标 deprecated；保留它仅为冻结 v1
  行为复现。

在当前 6,589 词 processed dataset 上，placeholder 的全词分布为
`min=0.050106, median=0.388881, mean=0.474778, max=0.916775`，共有 1,614 个
唯一值；在 5,805 个 `has_preview=True` 词上为
`min=0.052353, median=0.482864, mean=0.506722, max=0.907861`，共有 1,451 个
唯一值。它没有 legacy preview p“70.8% 恰为 1.0”的顶端挤压。

micro task 是确定性合成测试源，其 `preview_quality` 由 fixture 手工指定；它不被
解释为 processed dataset 的经验估计。

## v1 / v2 对照

| 契约 | `v1` | `v2_ideal` |
|---|---|---|
| SKIP 游标 | `+2` | `+1` |
| SKIP 证据 | 被跨词 preview + 落点词 READ 级证据 | 当前词最多 preview；绝无免费 full read |
| 重复 SKIP | 连续 belief 累积保持冻结实现 | 信息格 1/2 不再增加 |
| READ evidence | legacy 双向 BERT ranked q | `ideal_full_read=1.0`；未来可换 causal 预处理 |
| preview source | deprecated `legacy_bidirectional_q` | `none` 或 length/frequency placeholder |
| `coverage` | belief>0 词位比例，键名保留 | 兼容别名为 information coverage |
| comprehension | posterior belief 算术均值 | task-weighted information coverage |
| observation | `(9,) float32`, `srr-obs-v1` | `(10,) float32`, `srr-obs-v2` |
| 训练算法配置 | `PPO` | `MaskablePPO` |

v2 的 10 维观测依次为：当前游标位置、frontier coverage、information coverage、
当前 posterior belief、上一游标 posterior belief、下一词 preview signal、加权
posterior belief 均值、已到达词中的最小 acquired information、剩余时间、step
进度。posterior belief 明确作为独立诊断/决策信号存在，不冒充 comprehension。

## 动作合法性与奖励

环境自身实现 `action_masks() -> bool[4]`，顺序是 READ/SKIP/REGRESS/STOP，True
表示合法。无前方词时 READ 非法；无可跳词时 SKIP 非法；无历史词时 REGRESS
非法；STOP 只在任务允许时合法。若四项全非法，环境硬报错并解释边界与 STOP
状态。mask 的副本写入每步 `info["action_mask"]`。

mask 不改变直接调用 `step()` 的契约。外部若传入非法动作，环境不会重采样、替换
或映射动作：游标、证据和信息格不变，`invalid_action_count += 1`，但仍支付该动作
的时间/effort 成本，并执行冻结的每步 belief decay。

统一 episode return 为：

\[
R = terminal\ comprehension\ utility
- time\ cost - effort\ cost
- missed\ information\ cost
- deadline/overtime\ cost.
\]

其中 v2 的 missed fraction 是按 (w_i) 加权的
`1[acquired_information_i < understood_threshold]`。没有 READ bonus、没有专门压
skip rate 的 SKIP penalty，也没有按词身份写 reward 分支。`ideal_rational_reader`
暂定 READ 225 ms/0.15、SKIP 30 ms/0.05、REGRESS 275 ms/0.30、STOP 0 ms/0；SKIP
不产生注视停留，只付扫视/眼跳代价，典型眼跳为 20--50 ms。以上数值是 S3 精确
求解前的 provisional 设定。
