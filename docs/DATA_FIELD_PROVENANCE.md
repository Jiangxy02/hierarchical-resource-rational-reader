# 句子数据字段来源审计

## 审计元数据与范围

- Git 分支：`single-sentence-reader-v1`
- Git commit：`f8425d69b2d3e42af04166d7b0959821e22a003c`
- 审计日期：2026-08-28（Asia/Shanghai）
- 解释器：Python 3.10.13（`/home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/.conda-envs/nhb_reader/bin/python`）
- 目标数据：`step5/modules/rl_envs/sentence_read_v0319/assets/sentences_dataset_processed.json`
- 数据 SHA-256：`100dcdfb32904029c0322dac96725f9268ae0d5105ae6ee2088a955fb31571f8`
- 生成代码审计对象：`step5/modules/rl_envs/sentence_read_v0319/Utilities.py`

本轮不重跑 BERT/GPT 预处理。下文的“来源”来自静态代码追踪、raw/processed 全量逐值比较和只读统计；没有生成 manifest 支撑的部分明确标为“当前来源不明确”。

## 核心结论

当前 `ranked_word_integration_probability` **使用了未来右侧上下文**。它来自把目标词替换成 `[MASK]`、但保留该词右侧直到句末所有词的双向 BERT logits。legacy 环境把它直接用于 READ 和 SKIP 落点 belief；计划中的新模式又拟把它作为 READ 证据。因此，只要新模式仍使用该字段，就必须在模型文档和产物 manifest 中声明这一限制，**不得称为完全认知合理的在线阅读模型**。

`prediction_candidates` 是混合来源，不能整体称为“纯左上下文特征”：候选词及其 `probability` 来自左上下文 BERT + 有限 parafoveal preview；但每个候选项的 `ranked_word_integration_probability` 来自使用完整右上下文构造的 `integration_ranks`，仍然泄漏未来信息。

## 当前文件与 raw 文件的全量核查

只读扫描结果：

- 300 句，sentence id 为 `0..299`；共 6,589 个词；句长 `6..65`，均值 `21.9633`。
- sentence 层只有 `sentence_content`、`words` 两个字段。
- 全部嵌套 key 中没有 `participant_id`、原始语料来源 id、`source_id`、`corpus_id` 或 `stimulus_id`。
- `word_id`、`word`、`word_clean`、`length`、`frequency`、`log_frequency`、`difficulty`、`predictability`、`logit_predictability` 在 raw 与 processed 间均为 `6589/6589` 逐值相同。
- 因而当前 processed 文件的上述基础字段是从 raw 原样带入，不是 `Utilities.py` 计算出来的；其更上游语料/参与者来源无法从仓库内这条生成链确定。
- 数值一致性检查显示：所有词均满足 `length == len(word_clean)`、`log_frequency == log10(frequency)`、`difficulty == 1 - log_frequency/11`、`logit_predictability == 0.5 * ln(predictability/(1-predictability))`（最大浮点误差 `8.88e-16`）。这是对现有数值的反推一致性，不是生成源码证据，不能替代缺失的上游 provenance。

`Utilities.py:389-404` 只加载 raw 数据并取出已有词条：

```python
print("Loading raw dataset...")
with open(input_path, 'r') as f:
    dataset = json.load(f)
    
print("Loading language model and tokenizer...")
model_name = Constants.LANGUAGE_MODEL_NAME
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForMaskedLM.from_pretrained(model_name)
```

```python
for sentence_id, sentence_data in tqdm(dataset.items()):
    words = sentence_data["words"]
    sentence = [word_data["word"] for word_data in words]
```

`Utilities.py:487-489` 将这个被原位扩充的 dict 写出：

```python
print("Saving processed dataset...")
with open(output_path, 'w') as f:
    json.dump(dataset, f, indent=2)
```

此外，`Utilities.py:493-496` 的 `__main__` 只定义输入/输出路径，没有调用任何处理函数；仓库也没有为当前 JSON 保存模型 revision、RNG seed、运行时间或输入 hash 的 manifest。因此当前文件“与 combined `process_dataset()` 的结果语义一致”，但不能仅凭源码证明当时确实执行了哪条入口。

## 两条模型特征生成路径

### 1. 实际词 integration 路径：完整句子双向 BERT

`Utilities.py:32-38`：

```python
# Prepare input by replacing the target word with [MASK]
masked_sentence = full_sentence.copy()
masked_sentence[current_word_idx] = "[MASK]"
masked_text = "[CLS] " + " ".join(masked_sentence) + " [SEP]"

# Tokenize the masked input
inputs = tokenizer(masked_text, return_tensors="pt", padding=True, truncation=True)
```

`Utilities.py:53-65`：

```python
# Compute probability distribution over vocabulary
probs = torch.softmax(logits, dim=0)  # Shape: [vocab_size]

# Get probability of the actual word in this context
word_probability = probs[word_token_id]  # Keep as tensor for computation # P(word | context)

# Compute surprisal: -log P(word | context)
eps = 1e-10  # Small epsilon to avoid log(0)
surprisal = -torch.log(word_probability + eps).item()
```

```python
# Convert surprisal to integration difficulty using sigmoid
alpha = 0.5  # Scaling factor
difficulty = torch.sigmoid(alpha * torch.tensor(surprisal)).item()
```

`Utilities.py:67-92` 再按词在完整句子 MLM 分布中的 rank 离散化为 `0.2/0.4/0.8/1.0`。`context` 参数虽然传入函数，却没有参与输入构造；右侧上下文明确存在。

另一个实现限制：`Utilities.py:49-51` 对可能被拆成多个 WordPiece 的词只取第一个 token id，因此 `word_integration_probability` 不是严格的整词联合概率。

### 2. 下一词预测路径：左上下文 + 有限 parafoveal preview

`Utilities.py:160-176`：

```python
# Create input with [MASK] token after context
input_text = " ".join(context + ["[MASK]"])

# Tokenize input
inputs = tokenizer(input_text, return_tensors="pt", padding=True, truncation=True)
```

```python
# Get probabilities for all words
probs = torch.softmax(logits, dim=0)
```

这里 `context = sentence[:i]`（`Utilities.py:308-312` 或 `408-410`），所以 BERT 本身没有看到目标右侧词。候选过滤额外使用目标词前两个字母和词长容差：

`Utilities.py:215-223`：

```python
# Check length constraints with blurry length estimation
min_length = max(1, target_length - 2)
max_length = target_length + 2
if not (min_length <= word_len <= max_length):
    continue

# Check clear preview (first 2 letters must match exactly)
if not word.startswith(clear_preview):
    continue
```

`Utilities.py:225-240` 还最多检查 preview 后的三个字符，并通过 `torch.rand` 随机接受。候选概率在过滤后的全集上重新归一化，再截取 top 5（`Utilities.py:261-280`），所以 `prediction_candidates[].probability` 是“过滤后条件分布”，不是原始 BERT softmax 概率，也不保证保存下来的 top 5 概率之和为 1。

### 3. 混合点：候选 probability 是左上下文，候选 ranked 值却用完整右上下文

在 combined 路径中，`Utilities.py:428-447` 再次用完整句子构造候选词的 rank 表：

```python
# Get top 100 predictions for integration difficulty ranking
masked_sentence = sentence.copy()
masked_sentence[i] = "[MASK]"
masked_text = "[CLS] " + " ".join(masked_sentence) + " [SEP]"
inputs = tokenizer(masked_text, return_tensors="pt", padding=True, truncation=True)
mask_position = (inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero().item()
```

```python
# Create dictionary mapping words to their ranks
integration_ranks = {}
for rank, (token_id, _) in enumerate(zip(top_indices, top_probs)):
    word = tokenizer.decode([token_id]).strip().lower()
    if word and not word.startswith('['):
        integration_ranks[word] = rank + 1
```

这个 `integration_ranks` 被传入 `compute_word_prediction()`（`Utilities.py:457-465`）；后者在 `243-258` 把候选词的完整句子 rank 映射成 `ranked_prob`，最终写入 `prediction_candidates[].ranked_word_integration_probability`（`478-484`）。因此候选结构同时含无右泄漏的 probability 与有右泄漏的 ranked 值。

## `process_dataset_with_predictions()` 与 combined `process_dataset()` 的差异

这两个函数对同名 `predictability` 字段处理不同，不能混为一谈。

- `process_dataset_with_predictions()` 在 `Utilities.py:343-355` 接收 `compute_word_prediction()` 的第二个返回值，并覆盖 `word_data["predictability"]`。该值来自左上下文 + 有限 preview 的过滤后最高候选概率。
- combined `process_dataset()` 在 `Utilities.py:457-468` 用 `_` 丢弃第二个返回值，并明确保留 raw 的 original `predictability`，只新增 `next_word_predicted`。

对应原文一（`Utilities.py:343-355`）：

```python
predicted_word, predictability, top_predictions = compute_word_prediction(
    tokenizer,
    model,
    context,
    target_word,
    preview_letters,
    integration_ranks
)
```

```python
# Add prediction information to word data
word_data["next_word_predicted"] = predicted_word
word_data["predictability"] = predictability
```

对应原文二（`Utilities.py:457-468`）：

```python
# Step 3: Compute word prediction with integration ranks
predicted_word, _, top_predictions = compute_word_prediction(
    tokenizer,
    model,
    context,
    target_word,
    preview_letters,
    integration_ranks
)
```

```python
# Add prediction information, using original predictability values
word_data["next_word_predicted"] = predicted_word
```

当前 processed 文件的 6,589 个 `predictability` 与 raw 全部逐值相等，所以当前字段没有被第一条函数覆盖；它是 raw 来源，combined 路径只保留它。由于没有运行 manifest，上游 raw predictability 究竟来自 cloze、n-gram、其他模型还是人工数据仍为“当前来源不明确”。

## 字段逐项结论

表中“当前运行用途”指 legacy `SentenceReadingEnv`，不是未来新环境的意图。

| 字段 | 实际来源与变换 | 标注 | 生成代码行号 | 当前运行用途 |
|---|---|---|---|---|
| `length`（word length） | raw 原样带入；全量等于 `len(word_clean)`，但仓库没有其上游生成代码 | 在线阅读时可直接获得；可通过有限 parafoveal preview 获得；当前来源不明确 | `Utilities.py:389-404,487-489`（仅透传）；raw 示例 `assets/raw_sentences_dataset.json:6-14` | 不读该字段；`SentencesManager.py:75` 反而重算 `len(word["word"])` 供离线分析 |
| `frequency` | raw 原样带入；语料库和词频表未记录 | 仅可作为环境真值；仅用于离线分析；当前来源不明确 | `Utilities.py:389-404,487-489`；raw 示例 `assets/raw_sentences_dataset.json:6-14` | `SentencesManager.py:76` → episode log，未进 observation/belief |
| `log_frequency` | raw 原样带入；数值全量等于 `log10(frequency)`，但计算源码缺失 | 仅可作为环境真值；仅用于离线分析；当前来源不明确 | `Utilities.py:389-404,487-489`；raw 示例 `assets/raw_sentences_dataset.json:6-14` | `SentencesManager.py:77` → episode log，未进 observation/belief |
| `predictability` | 当前文件为 raw 原值；另一入口可用左上下文 + preview 的最高候选概率覆盖它 | 仅可作为环境真值；仅用于离线分析；当前来源不明确 | 保留：`Utilities.py:457-468`；可覆盖：`343-355` | raw 字段只在 `SentencesManager.py:79` 供分析；运行时“next predictability”其实来自 candidate max probability |
| `logit_predictability` | raw 原样带入；数值全量等于 `0.5*ln(p/(1-p))`，但计算源码缺失，且 alternate overwrite 不同步更新它 | 仅可作为环境真值；仅用于离线分析；当前来源不明确 | `Utilities.py:389-404,487-489`；raw 示例 `assets/raw_sentences_dataset.json:6-14` | `SentencesManager.py:80` → episode log，未进 observation/belief |
| `difficulty` | raw 原样带入；全量等于 `1-log_frequency/11`，不是下方 BERT `integration_difficulty` | 仅可作为环境真值；仅用于离线分析；当前来源不明确 | `Utilities.py:389-404,487-489`；raw 示例 `assets/raw_sentences_dataset.json:6-14` | `SentencesManager.py:78` → episode log，未进 observation/belief |
| `word_integration_probability` | 实际目标首个 WordPiece 在完整句子 BERT MLM 分布中的概率 | 仅可作为环境真值；**使用了未来右侧上下文**；仅用于离线分析 | `Utilities.py:32-57,92,413-426` | manager/env 不读取 |
| `surprisal` | `-ln(word_integration_probability + 1e-10)` | 仅可作为环境真值；**使用了未来右侧上下文**；仅用于离线分析 | `Utilities.py:53-65,92,413-426` | manager/env 不读取 |
| `integration_difficulty` | `sigmoid(0.5 * surprisal)` | 仅可作为环境真值；**使用了未来右侧上下文**；仅用于离线分析 | `Utilities.py:59-65,92,413-426` | manager/env 不读取 |
| `ranked_word_integration_probability` | 实际目标在完整句子 BERT MLM top-100 的 rank 分箱；不在 top-100 为 0.2，rank≤20 为 1.0，≤50 为 0.8，其余为 0.4 | 仅可作为环境真值；**使用了未来右侧上下文** | `Utilities.py:32-47,67-92,413-426` | `SentencesManager.py:81`；READ 与 SKIP 落点 belief 使用（`SentenceReadingEnv.py:175,220`） |
| `next_word_predicted` | 左上下文 BERT 候选经目标词有限 preview 过滤后的最高概率词 | 可通过有限 parafoveal preview 获得；仅用于离线分析（当前 env 未消费） | `Utilities.py:143-180,195-280,457-468` | manager 在 `SentencesManager.py:83` 装载，但 `SentenceReadingEnv.py` 无消费点 |
| `prediction_metadata` | 保存 `preview_letters=2`、真实目标前缀、真实目标长度和 ±2 长度容差 | 可通过有限 parafoveal preview 获得；仅用于离线分析 | `Utilities.py:449-477` | manager/env 不读取 |
| `prediction_candidates` | top-1000 左上下文候选经有限 preview 过滤、归一化后取 top 5；其子字段来源混合 | 可通过有限 parafoveal preview 获得；其 ranked 子字段**使用了未来右侧上下文** | `Utilities.py:195-280,428-485` | manager 遍历并取最高 probability 候选（`SentencesManager.py:48-64`） |
| `prediction_candidates[].probability` | 左上下文 BERT softmax 经 preview 过滤后的条件概率；在完整过滤集合上归一化后才截 top 5 | 仅可作为环境真值；可通过有限 parafoveal preview 获得 | `Utilities.py:160-176,195-240,261-280,478-484` | 最大值成为 legacy observation 的 next-word predictability（`SentencesManager.py:57-64` → `SentenceReadingEnv.py:266`） |
| `prediction_candidates[].ranked_word_integration_probability` | 候选词在“目标位置 + 完整句子右上下文”BERT 分布中的 rank 分箱 | 仅可作为环境真值；**使用了未来右侧上下文** | `Utilities.py:243-258,322-350,365-372,428-465,478-484` | 最高-probability 候选的该值成为 legacy SKIP 被跳词 belief（`SentencesManager.py:57-64` → `SentenceReadingEnv.py:169`） |

### 字段接口的两个运行时陷阱

1. `SentencesManager.py:48-64` 把 `prediction_candidates` 最高 probability 的词、probability 和 ranked 值捆绑选择。probability 本身不含右侧词，但随它取出的 ranked 值含右侧词；不能因为 argmax 依据是左上下文概率，就把最终 preview evidence 也标成无泄漏。
2. 全量 6,589 个词中有 784 个 `prediction_candidates=[]`。manager 对这些词返回 `max_prob=0` 和 `max_prob_word_ranked_integration_prob=1e-4`（`SentencesManager.py:54-64`），这是硬编码 fallback，不是模型证据。

## 新环境 9 维 observation 的字段映射与泄漏审计

本节对照锁定计划 §2.4 和 §3.1；它审计的是新环境的既定接口设计，不声称本轮已实现新环境。

| 维 | 计划定义 | 直接/间接数据来源 | `legacy_feature_mode=True` 时是否泄漏未来信息 |
|---:|---|---|---|
| 0 | `(idx+1)/L` 归一化位置 | 内部游标；JSON 词数 `L` | 否；只含布局/长度，不含未来词内容 |
| 1 | `#{b_i>0}/L` 覆盖率 | belief 的访问掩码与 `L` | 无直接字段泄漏；数值不暴露未来词内容 |
| 2 | 当前词 belief | 历次 READ/REGRESS/SKIP 落点 evidence；legacy read evidence 为 `ranked_word_integration_probability` | **是，间接继承** |
| 3 | 上一个游标位置词 belief | 同维 2 的历史 evidence | **是，间接继承** |
| 4 | 下一词左上下文 preview 信号（加噪后） | 计划 §3.1 的 `predicted_words_ranked_integration_probabilities[j]`，即最高-probability candidate 的 ranked 子字段 | **是，直接泄漏**；字段名称“左上下文 preview”不能消除 ranked 子字段的完整右上下文来源 |
| 5 | 全句 belief 算术均值 | 所有 belief 聚合 | **是，间接继承** |
| 6 | 已访问词最小 belief | 已访问 belief 聚合 | **是，间接继承** |
| 7 | 归一化剩余时间或常量 1 | task config 与内部 `time_spent` | 否 |
| 8 | `steps/max_steps` | 内部 step 计数 | 否 |

计划中的 READ/REGRESS/SKIP 落点证据 `q_i = ranked_word_integration_probability[i]` 是泄漏进入 belief 的首要入口；SKIP 被跳词的 `p_j = predicted_words_ranked_integration_probabilities[j]` 是第二入口。即使原始字段不直接出现在 observation 数组，维 2/3/5/6 仍会携带它们更新后的结果。

## `legacy_feature_mode` 的必要性与严格含义

当前数据没有一个可覆盖所有 6,589 个词、且只依赖左上下文的 READ evidence 字段。因此若不重跑预处理，无法既复用现有 JSON 又宣称消除了右侧上下文。`legacy_feature_mode` 必须是明确的数据适配开关，而不是模糊的训练超参：

- `legacy_feature_mode=True`：允许读取现有 `ranked_word_integration_probability` 作为 READ/REGRESS/SKIP 落点证据，并读取最高-probability candidate 的 `ranked_word_integration_probability` 作为 preview evidence。所有运行 manifest 与结果文档必须标记 `future_right_context_leakage=true`；只适合 legacy 对照和迁移期复现。
- `legacy_feature_mode=False`：只允许读取未来新增的 causal/left-context 字段；缺字段时应立即报 schema 错误，**禁止静默 fallback 到 legacy ranked 字段**。此模式才可作为无右上下文泄漏的新模式基础。
- 该开关只选择字段来源，不应改变动作编号、belief 更新公式、噪声、记忆、奖励或任务定义；否则无法把数据泄漏效应与机制改动分开比较。

建议默认新实验使用 `False`；在本轮不重跑预处理的条件下，`False` 会合理地处于“数据尚未准备好”的显式失败状态，而不是伪造 causal 特征。

## 未来替换为 causal/left-context 特征的具体位置

本轮不重跑 BERT/GPT，但接口应预留以下可替换点：

1. **实际词 READ evidence 生成器**：替换 `Utilities.compute_integration_difficulty()` 的 `full_sentence` 掩码路径（`Utilities.py:32-47`）。新增只接收 `sentence[:i]` 的 causal LM/left-context 实现，并对完整多-token 目标词求联合 log probability，而不是只取第一个 WordPiece。
2. **实际词字段写入点**：替换 `process_dataset()` 的 `word_integration_probability/surprisal/integration_difficulty/ranked_word_integration_probability` 写入（`Utilities.py:412-426`），写入版本化字段，例如 `causal_word_probability`、`causal_surprisal`、`causal_read_evidence`，并记录模型名、revision、tokenizer 和算法版本。
3. **preview rank 生成器**：移除 `process_dataset()` 中完整句子 `integration_ranks`（`Utilities.py:428-447`）。可直接使用已经由左上下文 + preview 得到的 `prediction_candidates[].probability`，或另建只依赖左上下文的候选 rank；不能继续把 full-sentence rank 塞回候选项。
4. **legacy loader 适配点**：替换 `SentencesManager.py:48-64,81-84` 的字段选择。loader 应输出语义稳定的 `read_evidence` 与 `preview_evidence`，由 `legacy_feature_mode` 决定读取旧字段还是 causal 字段。
5. **新环境感知入口**：计划中的 `perception.py` 只消费上述抽象 evidence，不直接知道 JSON 的 legacy key；这样未来替换数据不会改 belief、memory 或 reward 代码。
6. **数据 manifest**：新数据至少记录 raw/processed SHA-256、模型与 tokenizer revision、随机种子、preview 算法版本、上下文方向（`left_only`/`bidirectional`）和字段 schema version。当前预处理在 `Utilities.py:225-240` 使用未设 seed 的 `torch.rand`，没有这些记录就无法严格复现候选集。

## 参与者级泛化限制

数据集本身没有 `participant_id`，也没有原始语料来源 id；顶层仅有 `sentence_content` 与 `words`。`SentencesManager.py:67-70` 中的 `participant_id: "SIM"` 是运行时人为常量，不是数据参与者标识：

```python
sentence_info = {
    "sentence_id": sentence_idx,
    "participant_id": "SIM",
    "sentence_content": sentence_data["sentence_content"],
```

因此可以按 sentence id 做刺激级 train/validation/test 划分，但**无法做参与者级泛化评估**，也无法按原始语料来源分组防止同源刺激泄漏。任何结果都不得表述为“跨参与者泛化已验证”。

## 最终约束性结论

1. 当前 `ranked_word_integration_probability` 明确使用目标词右侧完整上下文。
2. 当前 `prediction_candidates[].probability` 是左上下文 + 有限 preview；同一 candidate 的 ranked 子字段却使用右上下文。
3. 新模式若把上述 legacy ranked 字段作为 READ 或 preview 证据，必须显式声明限制，不得称为完全认知合理的在线阅读模型。
4. 在 causal 数据重建完成前，只能以 `legacy_feature_mode=True` 做带泄漏的兼容实验；严格新模式应缺字段即失败。
5. 当前数据缺 participant/source provenance，无法做参与者级泛化或语料来源分组泛化评估。
