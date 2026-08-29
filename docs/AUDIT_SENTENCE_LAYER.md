# 句子层真实代码审计

## 审计元数据

- 审计对象分支：`single-sentence-reader-v1`
- 审计对象 commit：`f8425d69b2d3e42af04166d7b0959821e22a003c`
- 审计日期：2026-08-28（Asia/Shanghai）
- 解释器：`/home/jxy/Desktop/OneDriveUbuntu/1_Projects/20260822_阅读/.conda-envs/nhb_reader/bin/python`
- 解释器与关键库：Python 3.10.13；NumPy 1.26.4；PyTorch 2.4.1+cu121；Gymnasium 0.29.1；Stable-Baselines3 2.3.2
- 主要审计目录：`step5/modules/rl_envs/sentence_read_v0319/`，并追踪到 `step5/STB3RL.py`、`step5/config.yaml` 及 checkpoint 内嵌元数据。
- 方法：逐项读取真实源码，不以 README 作为行为证据；对 JSON 全量扫描；对环境做只读 reset 探针；复核 T0 的真实 `STB3RL` 导入与 checkpoint 加载原始输出。

标签含义：`CONFIRMED` 表示题述现象有直接代码或实测证据；`NOT_CONFIRMED` 表示代码与题述相反；`PARTIALLY_CONFIRMED` 表示只有题述的一部分成立或存在重要限定；`BLOCKED` 表示证据不足以判定。

## 11 项结论一览

| 项号 | 用户任务书原文 | 标签 | 关键证据位置 |
|---:|---|---|---|
| 1 | 当前 REGRESS 是否直接将当前词和相邻词 belief 设为 1.0 | **CONFIRMED** | `step5/modules/rl_envs/sentence_read_v0319/SentenceReadingEnv.py:127-146` |
| 2 | 当前 REGRESS 是否出现“回视后自动跳回原位置”的特殊处理 | **CONFIRMED** | `step5/modules/rl_envs/sentence_read_v0319/TransitionFunction.py:38-52`；`step5/modules/rl_envs/sentence_read_v0319/SentenceReadingEnv.py:145-147` |
| 3 | 当前 STOP 是否在 num_words_read < sentence_len 时固定返回 -100，从而实际上禁止合理的提前停止 | **CONFIRMED** | `step5/modules/rl_envs/sentence_read_v0319/RewardFunction.py:49-56` |
| 4 | 当前 READ 和 SKIP 是否具有相同即时成本，但没有明确动作持续时间 | **CONFIRMED** | `step5/modules/rl_envs/sentence_read_v0319/RewardFunction.py:37-47`；`step5/modules/rl_envs/sentence_read_v0319/SentenceReadingEnv.py:119-122` |
| 5 | 当前 NOISY_OBS_SIGMA 是否只是给策略输入加噪声，而没有真正作用于：观测证据 → belief 更新过程 | **CONFIRMED** | `step5/modules/rl_envs/sentence_read_v0319/SentenceReadingEnv.py:164-175,216-220,269-274` |
| 6 | 当前记忆容量是否只是一个概念说明，而没有真正实现容量限制 | **CONFIRMED** | `step5/modules/rl_envs/sentence_read_v0319/SentenceReadingEnv.py:24-29`；`step5/config.yaml:67-73` |
| 7 | 当前是否没有逐步记忆衰减 | **CONFIRMED** | `step5/modules/rl_envs/sentence_read_v0319/SentenceReadingEnv.py:216-246` |
| 8 | 当前 BERT masked language model 特征是否使用目标词右侧完整上下文，从而可能包含阅读时尚未获得的未来信息 | **CONFIRMED** | `step5/modules/rl_envs/sentence_read_v0319/Utilities.py:32-47` |
| 9 | 当前训练、验证和参数搜索是否存在同一批刺激重复使用、数据划分不明确的问题 | **CONFIRMED** | `step5/modules/rl_envs/sentence_read_v0319/SentencesManager.py:11-22,35-41`；`step5/STB3RL.py:407-419,660-669,763-776` |
| 10 | 当前 STB3RL.py 是否混入大量与句子层无关的旧环境和 import | **CONFIRMED** | `step5/STB3RL.py:25-62,74-274,337-444` |
| 11 | 当前 checkpoint 的 observation shape / action space / Stable-Baselines3 版本 / config 是否能够在当前代码上正常加载 | **PARTIALLY_CONFIRMED** | `step5/modules/rl_envs/sentence_read_v0319/SentenceReadingEnv.py:64-74`；`step5/STB3RL.py:186-198,472-481,527-542`；checkpoint `data:23-36,72-94` 与 `system_info.txt:1-9` |

## 逐项证据

### 1. 当前 REGRESS 是否直接将当前词和相邻词 belief 设为 1.0

**结论：CONFIRMED**

证据：`step5/modules/rl_envs/sentence_read_v0319/SentenceReadingEnv.py:134-143`

```python
if action_validity:
    self._regressed_words_indexes.append(self._current_word_index)
    self._reading_sequence.append(self._current_word_index)
    # NOTE: plan 1 -- Reset belief to 1 for regressed word -- results: too many regressions
    # self._word_beliefs[self._current_word_index] = 1.0
    # NOTE: plan 2 -- a small increment for regressed word -- results: no regressions at all with original dataset
    # self._word_beliefs[self._current_word_index] = np.clip(0.5*(self._word_beliefs[self._current_word_index]+1.0), 0, 1)
    # NOTE: plan 3 -- reinforce both the revisited word and the difficult word: source: https://docs.google.com/presentation/d/1JYPKUz5k5Ncp_WJHWshXA4j_h5Nnnd_D2RlHfh9Taoo/edit?slide=id.g349565993ea_0_0#slide=id.g349565993ea_0_0
    self._word_beliefs[self._current_word_index] = 1.0
    self._word_beliefs[self._current_word_index+1] = 1.0    # Simple reinforcment, directly set to 1.0
```

一句话解释：回视先把游标移到前一词，随后无条件把该回视目标和其右邻词（即回视前的位置）都直接设为 `1.0`，没有证据强度或渐进更新。

### 2. 当前 REGRESS 是否出现“回视后自动跳回原位置”的特殊处理

**结论：CONFIRMED**

证据一：`step5/modules/rl_envs/sentence_read_v0319/TransitionFunction.py:48-52`

```python
if current_word_index <= 0:
    return current_word_index, False
    
new_word_index = current_word_index - 1
return new_word_index, True
```

证据二：`step5/modules/rl_envs/sentence_read_v0319/SentenceReadingEnv.py:145-147`

```python
# Lower the cost of regression: jump to thye last and automatically jump back. Objective: see whether the agent would try regressions more often
self._current_word_index += 1
self._previous_word_index = self._current_word_index - 1
```

一句话解释：转移函数先执行 `idx - 1`，环境随后立即执行 `idx + 1`，因此有效回视在同一步结束时自动回到原位置。

### 3. 当前 STOP 是否在 num_words_read < sentence_len 时固定返回 -100，从而实际上禁止合理的提前停止

**结论：CONFIRMED**

证据：`step5/modules/rl_envs/sentence_read_v0319/RewardFunction.py:49-56`

```python
def compute_terminate_reward(self, sentence_len: int, num_words_read: int, words_beliefs: list[float]):
    """
    Compute reward for terminating reading.
    Uses sigmoid saturation to encourage more human-like reading behavior.
    """
    # Penalize for not finishing the sentence reading task
    if num_words_read < sentence_len:
        return -100
```

一句话解释：只要存在一个 belief 仍为未读标记 `-1`，STOP 就固定得到 `-100`，没有基于已有理解度权衡的合理提前停止区间。

### 4. 当前 READ 和 SKIP 是否具有相同即时成本，但没有明确动作持续时间

**结论：CONFIRMED**

证据一：`step5/modules/rl_envs/sentence_read_v0319/RewardFunction.py:37-47`

```python
def compute_read_reward(self):
    """
    Compute the reward for the read action
    """
    return -0.1 * self._coefficient_eye_movement_cost
```

```python
def compute_skip_reward(self):
    """
    Compute the reward for the skip action
    """
    return -0.1 * self._coefficient_eye_movement_cost
```

证据二：`step5/modules/rl_envs/sentence_read_v0319/SentenceReadingEnv.py:119-122`

```python
def step(self, action):
    """Take action and update states"""
    self._steps += 1
    reward = 0
```

一句话解释：两动作都固定返回 `-0.5`，环境只累计统一 step；目标目录中没有 `duration`、`time_spent` 或按动作计时的实现。

### 5. 当前 NOISY_OBS_SIGMA 是否只是给策略输入加噪声，而没有真正作用于：观测证据 → belief 更新过程

**结论：CONFIRMED**

证据一：`step5/modules/rl_envs/sentence_read_v0319/SentenceReadingEnv.py:269-274`

```python
# Apply noisy observation for a more robust model -- compensation for the limited data
# NOTE: the noisy observation is applied to the normalized values. 
# NOTE: if it is too small, no effect to model's stochasticity, if too large, the agent finds it hard to learn reasonable policy (no regression or skipping)
observed_previous_word_belief = np.clip(norm_previous_word_belief + np.random.normal(0, self._noisy_obs_sigma), 0, 1)
observed_current_word_belief = np.clip(norm_current_word_belief + np.random.normal(0, self._noisy_obs_sigma), 0, 1) 
observed_next_word_predictability = np.clip(norm_next_word_predictability + np.random.normal(0, self._noisy_obs_sigma), 0, 1)
```

证据二：`step5/modules/rl_envs/sentence_read_v0319/SentenceReadingEnv.py:168-175`

```python
# If the skipped word has not been read before, use the pre-processed integration values
self._word_beliefs[skipped_word_index] = self._sentence_info['predicted_words_ranked_integration_probabilities_for_running_model'][skipped_word_index]

# If the skip destination word has been read before, use the original integration values
if self._current_word_index in self._read_words:
    pass
else:
    self._word_beliefs[self._current_word_index] = self._sentence_info['words_ranked_word_integration_probabilities_for_running_model'][self._current_word_index]
```

证据三：`step5/modules/rl_envs/sentence_read_v0319/SentenceReadingEnv.py:216-220`

```python
# If the read word has been read before, use the original integration values
if self._current_word_index in self._read_words:
    pass
else:
    self._word_beliefs[self._current_word_index] = self._sentence_info['words_ranked_word_integration_probabilities_for_running_model'][self._current_word_index]
```

一句话解释：三个高斯噪声调用全部位于 `_get_obs()`；READ/SKIP 的 belief 写入直接复制预计算值，未经过含噪“证据 → belief”更新。

### 6. 当前记忆容量是否只是一个概念说明，而没有真正实现容量限制

**结论：CONFIRMED**

证据一：`step5/modules/rl_envs/sentence_read_v0319/SentenceReadingEnv.py:24-29`

```python
Features: predict the word skipping and word revisiting decisions, and when to stop reading.
Cognitive constraints: (limited time and cognitive resources) 
    Foveal vision (so need multiple fixations), 
    STM (so need to revisit sometimes, provide limited contextual predictability),
    attention resource (so need to skip the unnecessary words),
    Time pressure (so need to finish reading before time runs out)
```

证据二：`step5/config.yaml:67-73`

```yaml
  working_memory:
    env_name: 'WorkingMemoryEnv'            # Options: WorkingMemoryEnv
    task_spec: "You are a human reader, please read these texts, comprehend, and answer the questions later."
    short_term_memory:
      capacity: 4
    central_executive:
    episodic_buffer:
```

一句话解释：STM 和 `capacity: 4` 只出现在说明/另一 `simulate.working_memory` 配置块中；对句子环境源码做 `working_memory|short_term_memory|capacity` 搜索没有任何消费点或 LRU/淘汰逻辑。

### 7. 当前是否没有逐步记忆衰减

**结论：CONFIRMED**

证据一：`step5/modules/rl_envs/sentence_read_v0319/SentenceReadingEnv.py:216-222`

```python
# If the read word has been read before, use the original integration values
if self._current_word_index in self._read_words:
    pass
else:
    self._word_beliefs[self._current_word_index] = self._sentence_info['words_ranked_word_integration_probabilities_for_running_model'][self._current_word_index]

reward = self.reward_function.compute_read_reward()
```

证据二：`step5/modules/rl_envs/sentence_read_v0319/SentenceReadingEnv.py:237-246`

```python
if self._steps >= self.ep_len:
    self._terminate = True
    self._truncated = True

if self._terminate: 
    info = self.get_episode_log()
else:
    info = {}

return self._get_obs(), reward, self._terminate, self._truncated, info
```

一句话解释：belief 只会初始化或被离散地覆盖，`step()` 末尾直接返回；目标目录源码搜索 `decay|retention|forget` 无实现命中，因此不存在每步衰减。

### 8. 当前 BERT masked language model 特征是否使用目标词右侧完整上下文，从而可能包含阅读时尚未获得的未来信息

**结论：CONFIRMED**

证据：`step5/modules/rl_envs/sentence_read_v0319/Utilities.py:32-38`

```python
# Prepare input by replacing the target word with [MASK]
masked_sentence = full_sentence.copy()
masked_sentence[current_word_idx] = "[MASK]"
masked_text = "[CLS] " + " ".join(masked_sentence) + " [SEP]"

# Tokenize the masked input
inputs = tokenizer(masked_text, return_tensors="pt", padding=True, truncation=True)
```

证据补充：`step5/modules/rl_envs/sentence_read_v0319/Utilities.py:44-47`

```python
# Get model predictions at mask position
with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits[0, mask_position]  # Shape: [vocab_size]
```

一句话解释：只替换目标词，目标右侧直到句末的全部词仍进入双向 BERT，因此由该 logits 生成的 integration/rank 特征含未来右侧上下文。

### 9. 当前训练、验证和参数搜索是否存在同一批刺激重复使用、数据划分不明确的问题

**结论：CONFIRMED**

证据一：`step5/modules/rl_envs/sentence_read_v0319/SentencesManager.py:11-22`

```python
def __init__(self):
    # Read all the sentences from the assets/sentences_dataset.json
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets', 'sentences_dataset_processed.json'), 'r') as f:
        self._sentences_dataset = json.load(f)
        
    # Store dataset statistics
    self._num_sentences = len(self._sentences_dataset)
```

```python
# Get sentence length bounds
all_lengths = [len(self._sentences_dataset[str(i)]["words"]) for i in range(self._num_sentences)]
self._max_sent_len = max(all_lengths)
self._min_sent_len = min(all_lengths)
```

证据二：`step5/modules/rl_envs/sentence_read_v0319/SentencesManager.py:35-41`

```python
# Get sentence data either by index or randomly
if sentence_idx is not None and 0 <= sentence_idx < self._num_sentences:
    sentence_data = self._sentences_dataset[str(sentence_idx)]
else:
    random_idx = random.randint(0, self._num_sentences - 1)
    sentence_data = self._sentences_dataset[str(random_idx)]
    sentence_idx = random_idx
```

证据三：`step5/STB3RL.py:407-419`

```python
elif env_class == SentenceReadingEnv:
    self._env = SentenceReadingEnv()
    def make_env():
        env = SentenceReadingEnv()
        # env = Monitor(env)
        return env
```

```python
# Initialise parallel environments
self._parallel_envs = make_vec_env(
    env_id=make_env,
    # env_id=self._env.__class__,
    n_envs=self._config_rl['train']["num_workers"],
    seed=42,
    vec_env_cls=SubprocVecEnv,
)
```

证据四：`step5/STB3RL.py:660-669`

```python
for episode in range(1, self._num_episodes + 1):
    obs, info = self._env.reset(episode_id=episode)
    done = False
    score = 0

    while not done:
        if self._mode == _MODES['debug']:
            action = self._env.action_space.sample()
        elif self._mode == _MODES['test']:
            action, _states = self._model.predict(obs, deterministic=False)
```

一句话解释：训练、测试与 grid 参数搜索都实例化同一个加载全部 300 句的 manager，并在未给 `sentence_idx` 时从全体随机抽取；源码中没有 validation split，`config.yaml:29` 的 `dataset_for_testing` 也未被句子环境消费。

### 10. 当前 STB3RL.py 是否混入大量与句子层无关的旧环境和 import

**结论：CONFIRMED**

证据一：`step5/STB3RL.py:25-37`

```python
import step5.utils.constants as constants

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
```

```python
from step5.utils import constants as constants
from step5.utils import auxiliaries as aux
from utils import plot_word_activation_without_vision_figures as plot_word_activation_figures
from utils import plot_sentence_reading_figures as plot_sentence_reading_figures
```

证据二：`step5/STB3RL.py:45-61`

```python
from step5.modules.rl_envs.SupervisoryControllerEnv_v1101_2 import SupervisoryControllerEnv

# from step5.modules.rl_envs.SentenceLevelControllerEnv_v0925 import SentenceLevelControllerEnv
# from step5.modules.rl_envs.SentenceLevelControllerEnv_v1011 import SentenceLevelControllerEnv
from step5.modules.rl_envs.SentenceLevelControllerEnv_v1014 import SentenceLevelControllerEnv
```

```python
from modules.rl_envs.GeneralOculomotorControllerEnv_v1126 import GeneralOculomotorControllerEnv
from modules.rl_envs.OMCRLEnvV0128 import OculomotorControllerRLEnv
# from modules.rl_envs.WordActivationEnvV0205 import WordActivationRLEnv
from modules.rl_envs.word_activation_v0218.WordActivationEnvV0218 import WordActivationRLEnv
# from modules.rl_envs.sentence_read_v0306.SentenceReadingEnvV0306 import SentenceReadingEnv
from modules.rl_envs.sentence_read_v0319.SentenceReadingEnv import SentenceReadingEnv
```

一句话解释：单个 846 行入口同时导入并分支处理视觉 CNN、监督层、旧句控制器、眼动控制器和词激活环境；真实导入成功不改变其依赖面远超句子层的事实。

### 11. 当前 checkpoint 的 observation shape / action space / Stable-Baselines3 版本 / config 是否能够在当前代码上正常加载

**结论：PARTIALLY_CONFIRMED**

已确认部分：T0 在同一 commit 与解释器下从真实 `step5/STB3RL.py` 成功导入（路径 A），随后对仓库实际 zip 执行 `PPO.load(..., device="cpu")` 成功；总参数量 `660997`，固定 float32 观测可完成 logits/value 与确定性预测。T0 原始输出位于锁定计划 scratchpad 的 `T0_probe_output.txt:1-54`。

证据一：`step5/modules/rl_envs/sentence_read_v0319/SentenceReadingEnv.py:64-74`

```python
# Action space
self._REGRESS_ACTION = 0
self._READ_ACTION = 1
self._SKIP_ACTION = 2
self._STOP_ACTION = 3    
self.action_space = Discrete(4)     
```

```python
# Observation space - simplified to scalar signals
self._num_stateful_obs = 6 + 1      # +1 for the regression cost
self.observation_space = Box(low=0, high=1, shape=(self._num_stateful_obs,))
self._noisy_obs_sigma = Constants.NOISY_OBS_SIGMA
```

证据二：checkpoint 成员 `data:23-36`（虚拟路径：`step5/modules/rl_envs/sentence_read_v0319/pretrained_rl_model_weights/0410_sentence_read_v0319_more_plausible_regression_mechanism_v9/rl_model_150000000_steps.zip!/data`）

```json
"features_extractor_class": "<class 'STB3RL.StatefulInformationExtractor'>",
"features_extractor_kwargs": {
    "features_dim": 128
},
"activation_fn": "<class 'torch.nn.modules.activation.LeakyReLU'>",
"net_arch": [
    512,
    512
],
```

证据三：`step5/STB3RL.py:472-481`

```python
elif isinstance(self._env, WordActivationRLEnv) or isinstance(self._env, SentenceReadingEnv):
    policy_kwargs = dict(
        features_extractor_class=StatefulInformationExtractor,       
        features_extractor_kwargs=dict(features_dim=128),
        activation_fn=th.nn.LeakyReLU,
        net_arch=[512, 512],
        log_std_init=-1.0,
        normalize_images=False
    )
    policy = "MlpPolicy"     # Choose from CnnPolicy, MlpPolicy, MultiInputPolicy
```

checkpoint 与当前环境/代码的结构复核结果：

| 项目 | checkpoint / T0 实测 | 当前代码或环境 | 判定 |
|---|---|---|---|
| observation | `Box(0.0, 1.0, (7,), float32)` | 声明同为 `(7,) float32` | 匹配声明；实际返回值另见额外问题 |
| action | `Discrete(4)` | `Discrete(4)` | 匹配 |
| policy | `STB3RL.StatefulInformationExtractor`；`features_dim=128`；`net_arch=[512,512]` | `STB3RL.py:186-198,472-481` 同结构 | 匹配 |
| 参数量 | `660997` | T0 加载后实测 `660997` | 匹配 |
| SB3 | 2.3.2 | 2.3.2 | 匹配 |
| Gymnasium | 0.29.1 | 0.29.1 | 匹配 |
| PyTorch | 1.13.1+cu117 | 2.4.1+cu121 | 不同，但 CPU 反序列化/推理成功 |
| NumPy | 1.22.4 | 1.26.4 | 不同，但反序列化/推理成功 |

checkpoint 成员 `system_info.txt:2-8` 原文：

```text
- Python: 3.10.13
- Stable-Baselines3: 2.3.2
- PyTorch: 1.13.1+cu117
- GPU Enabled: True
- Numpy: 1.22.4
- Cloudpickle: 3.1.0
- Gymnasium: 0.29.1
```

当前选择配置也确实指向同名模型（`step5/config.yaml:3-8,25-29`）：

```yaml
rl:
  mode: grid_test   # Options: train, continual_train, test, debug, simulate (run modules), and grid_test.

  train:
    total_timesteps: 200000000
    checkpoints_folder_name: 0410_sentence_read_v0319_more_plausible_regression_mechanism_v9
```

```yaml
  test:
    num_episodes: 1000
    loaded_model_name: 'rl_model_150000000_steps'
    continual_logs_name: 'PPO_90'
    dataset_for_testing: 'simulate'   # OPTIONS: 'test', 'train', 'simulate'
```

未完全确认部分：默认 config 不是开箱即用的 checkpoint 路径。`step5/STB3RL.py:529-542` 会拼出 `step5/training/saved_models/0410_sentence_read_v0319_more_plausible_regression_mechanism_v9/rl_model_150000000_steps`，只读存在性检查显示该路径及 `.zip` 均不存在；实际 zip 位于 `step5/modules/rl_envs/sentence_read_v0319/pretrained_rl_model_weights/...`。T0 成功探针使用的是这个实际绝对路径，而不是 config 拼出的路径。

```python
self._loaded_model_name = self._config_rl['test']['loaded_model_name']
self._checkpoints_folder_name = self._config_rl['train']['checkpoints_folder_name']
self._models_save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'training', 'saved_models', self._checkpoints_folder_name)
self._loaded_model_path = os.path.join(self._models_save_path, self._loaded_model_name)
```

```python
if self._mode == _MODES['test'] or self._mode == _MODES['grid_test']:
    self._model = PPO.load(self._loaded_model_path, self._env)
```

一句话解释：显式指向真实 zip 时，类、空间、架构、SB3 版本和权重均能成功加载并推理；但默认 config 拼出的文件不存在，且当前环境实际观测违反其声明空间，所以不能把“直接探针成功”扩大为“现有 config + env 全链开箱即用”。

## 审计过程中额外发现的问题

### A. `_get_obs()` dtype 与 `observation_space.dtype` 不一致，reset 观测还越界

`Box(...)` 默认声明 `float32`（`SentenceReadingEnv.py:71-74`），但 `_get_obs()` 在 `SentenceReadingEnv.py:292-304` 使用未指定 `dtype` 的 `np.array`：

```python
stateful_obs = np.array([
    current_position,
    remaining_words,
    observed_previous_word_belief,
    observed_current_word_belief,
    observed_next_word_predictability,
    on_going_comprehension_log_scalar,
    norm_w_regression_cost
])
```

```python
assert stateful_obs.shape == (self._num_stateful_obs,)

return stateful_obs
```

只读探针 `env.reset(seed=123, sentence_idx=0)` 的事实：`space.dtype=float32`，`obs.dtype=float64`，`np.can_cast(float64,float32)=False`，`observation_space.contains(obs)=False`。此外 reset 把游标设为 `-1`（`SentenceReadingEnv.py:96-98`），而位置按 `[0,L-1]` 归一化（`SentenceReadingEnv.py:253-256`），实测首维为 `-0.07142857142857142`，也低于 Box 下界 0。

### B. `reset()` 不符合 Gymnasium 0.29 API

当前签名位于 `SentenceReadingEnv.py:79-81`：

```python
def reset(self, seed=42, sentence_idx=None, episode_id=None, params=None):
    """Reset environment and initialize states"""
    super().reset(seed=seed)
```

本地安装的 Gymnasium 0.29.1 `gymnasium/core.py:121-126` 基类签名是 keyword-only 的 `reset(self, *, seed=None, options=None)`。当前实现缺少 `options`，额外参数未置于 `options`，`seed` 默认值也从 `None` 改为 42，因此不符合约定。

### C. 环境随机数没有使用 `self.np_random`

- `SentenceReadingEnv.py:105-108` 使用全局 `random.uniform(0, 1)`。
- `SentencesManager.py:35-40` 使用全局 `random.randint(...)` 抽句子。
- `SentenceReadingEnv.py:269-274` 使用全局 `np.random.normal(...)` 加观测噪声。
- 句子层源码没有 `self.np_random` 的消费点；`super().reset(seed=seed)` 因此没有控制上述 RNG。

实测连续两次 `reset(seed=123, sentence_idx=0)` 返回不同观测，`np.array_equal=False`。这不仅是风格问题，而是相同 Gymnasium seed 无法复现实验。

### D. `Constants.MAX_SENTENCE_LENGTH` 与数据集实际最长句长不一致

`step5/modules/rl_envs/sentence_read_v0319/Constants.py:1-3`：

```python
# Sentences dataset
# Sentence length
MAX_SENTENCE_LENGTH = 70
```

对 `assets/sentences_dataset_processed.json` 的 300 句全量扫描得到句长范围 `6..65`、均值 `21.9633`，最长为 sentence id `298` 的 65 词。因此常量 70 比真实最大值大 5，并非数据驱动的一致值。`SentenceReadingEnv.py:57-60` 又用它把所有句子的 `ep_len` 固定成 140，而非随句长变化。

### E. `RewardFunction` 的关键数值全部硬编码

| 位置 | 硬编码 | 作用 |
|---|---:|---|
| `RewardFunction.py:10-15` | `5`、`1`、`10.0`、`0.5` | 眼动成本系数、理解系数、sigmoid scale/shift |
| `RewardFunction.py:31-35` | `-0.1`、`[0,6]` | REGRESS 即时成本映射 |
| `RewardFunction.py:37-47` | `-0.1` | READ/SKIP 即时成本 |
| `RewardFunction.py:54-56` | `-100` | 未覆盖全句时 STOP 惩罚 |
| `RewardFunction.py:68-76` | `100` | 终止理解奖励缩放 |

核心初始化原文（`RewardFunction.py:10-15`）：

```python
def __init__(self):
    self._coefficient_eye_movement_cost = 5
    self._coefficeint_comprehension = 1
    # Sigmoid parameters for comprehension saturation
    self._sigmoid_scale = 10.0  # Controls how quickly the sigmoid saturates, larger the agent more easily to please
    self._sigmoid_shift = 0.5  # Controls where the sigmoid saturates, smaller the agent more easily to please
```

这些量没有来自 config，无法在不改代码的情况下区分动作持续时间、努力成本和理解价值。

### F. `_read_words` 从未记录读过的词

`SentenceReadingEnv.py:49-50,93-94` 初始化 `_read_words`，READ/SKIP 在 `164-175,216-220` 用它判断是否读过；但对整个文件搜索仅有这些引用，没有任何 `append`/`add`。因此“已读则保持原 belief”的分支实际上永远不会进入。

### G. 步数上限同时设置 terminated 与 truncated

`SentenceReadingEnv.py:236-239` 在唯一条件 `_steps >= ep_len` 下同时设置 `self._terminate=True` 和 `self._truncated=True`。这把任务终止与时间/步数截断混在同一事件中，不利于 Gymnasium/SB3 正确区分 bootstrap 语义。

### H. 配置中存在明文 credential-like 字符串

`step5/config.yaml:75-79` 含两个明文 credential-like 值。本文有意不复制其内容；应按“可能已经泄露”处理并轮换/撤销，然后改用环境变量或本地未跟踪 secret 文件。该问题不在本轮允许修改的文件范围内。

## 总结

11 项中 10 项为 `CONFIRMED`，第 11 项为 `PARTIALLY_CONFIRMED`。legacy checkpoint 的直接反序列化和固定输入推理确实成功，但 legacy 句子环境仍有 config 路径、观测 dtype/边界、Gymnasium reset、随机数可复现性等全链问题，不能由一次 `PPO.load` 成功掩盖。
