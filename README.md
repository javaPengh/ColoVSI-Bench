# ColoVSI-Bench Evaluation

ColoVSI-Bench 用结肠镜图像和视频问答评估多模态模型的空间理解能力。统一评估入口为 `evaluate_all_in_one.sh`。

任务 ID 为 `colovsi_bench`。统一启动脚本默认使用此任务，直接运行 `lmms-eval` 时传入 `--tasks colovsi_bench`。

默认在 `logs/` 下保存评估分数、token 用量和逐题结果。追加 `--generate_reports true` 可同时更新评估看板和题目级对错矩阵。

## 数据目录

在 `lmms_eval/tasks/colovsi_bench/colovsi_bench.yaml` 中将 `dataset_path` 指向本地 ColoVSI-Bench 问答数据。现有服务器的问答数据目录为：

```text
/home/ph/.cache/huggingface/datasets/datasets--nyu-visionx--VSI-Bench
```

视觉数据由同一配置里的 `dataset_kwargs.cache_dir: colovsi_bench` 和 `HF_HOME` 共同决定。默认 `HF_HOME=~/.cache/huggingface/` 时，视觉数据根目录为：

```text
~/.cache/huggingface/colovsi_bench
```

评估时如果样本里有 `media_path`，会相对这个视觉数据根目录解析；否则按下面的规则寻找视频：

```text
${HF_HOME}/colovsi_bench/{dataset}/{scene_name}.mp4
```

## 支持模型

下表列出统一启动脚本的模型 ID。

| 模型名                                   | 类型 |
|---------------------------------------| --- |
| `gemini_3_1_pro`                      | API |
| `gemini_3_1_flash_lite`               | API |
| `gpt5_4`                              | API |
| `llava_one_vision_1_5_4b`             | 本地模型 |
| `llava_one_vision_1_5_8b`             | 本地模型 |
| `internvl3_5_2b`                      | 本地模型 |
| `internvl3_5_8b`                      | 本地模型 |
| `internvl3_5_14b`                     | 本地模型 |
| `internvl3_5_38b`                     | 本地模型 |
| `qwen2_5vl_7b`                        | 本地模型 |
| `qwen2_5vl_32b`                       | 本地模型 |
| `qwen3vl_2b`                          | 本地模型 |
| `qwen3vl_8b`                          | 本地模型 |
| `qwen3vl_32b`                         | 本地模型 |
| `lingshu_7b`                          | 本地模型 |
| `lingshu_32b`                         | 本地模型 |
| `colongpt`                           | 本地模型 |
| `medmo_8b_next`                      | 本地模型 |
| `medgemma_4b`                         | 本地模型 |
| `medgemma_27b`                        | 本地模型 |
| `gemma_3_4b`                          | 本地模型 |
| `gemma_3_27b`                         | 本地模型 |
| `huatuogpt_vision_34b`                | 本地模型 |
| `internvideo2_5_chat_8b`              | 本地模型 |
| `qwen2_5vl_72b_api`                   | API |
| `qwen3vl_235b_a22b_api`               | API |
| `qwen3_5_27b`（Qwen3.5-27B）            | 本地模型 |
| `qwen3_5_35b_a3b`（Qwen3.5-35B-A3B）    | 本地模型 |
| `internvl3_5_30b_a3b`（InternVL3.5-30B-A3B） | 本地模型 |
| `gemma_4_31b`（Gemma-4-31B-it）          | 本地模型 |
| `gemma_4_26b_a4b`（Gemma-4-26B-A4B-it）  | 本地模型 |
| `gemma_4_12b`（Gemma-4-12B-it）          | 本地模型 |

可以用逗号一次评估多个模型，也可以使用 `--model all` 评估全部支持模型。

### 新接入的 6 个本地模型

上述 Qwen3.5 两个模型、InternVL3.5-30B-A3B 和 Gemma 4 三个模型已接入适配器、模型注册表及统一启动脚本，尚未在服务器加载权重或验证评估结果。

所有新增适配器强制从本地读取权重（`local_files_only=True`）。先通过魔搭下载完整模型快照，再放入以下默认目录；目录不存在或缺少 `config.json` 会直接报错，不会自动访问 Hugging Face。若魔搭快照位于其他目录，请用 `lmms-eval --model 模型名 --model_args pretrained=/绝对路径,...` 指定。

| 启动模型名 | 默认本地快照目录（相对于 `~/.cache/modelscope/hub/models/`） | Transformers 模型类 |
| --- | --- | --- |
| `qwen3_5_27b` | `Qwen/Qwen3.5-27B` | `Qwen3_5ForConditionalGeneration` |
| `qwen3_5_35b_a3b` | `Qwen/Qwen3.5-35B-A3B` | `Qwen3_5MoeForConditionalGeneration` |
| `internvl3_5_30b_a3b` | `OpenGVLab/InternVL3_5-30B-A3B` | `AutoModel`，使用快照中的 remote code |
| `gemma_4_31b` | `google/gemma-4-31B-it` | `Gemma4ForConditionalGeneration` |
| `gemma_4_26b_a4b` | `google/gemma-4-26B-A4B-it` | `Gemma4ForConditionalGeneration`（MoE 配置） |
| `gemma_4_12b` | `google/gemma-4-12B-it` | `Gemma4UnifiedForConditionalGeneration`（Unified 架构） |

**环境要求：** InternVL3.5-30B-A3B 沿用现有 InternVL3.5 环境。Qwen3.5 和 Gemma 4 需要单独准备包含上表模型类及对应 `AutoProcessor` 的新版 Transformers 环境，现有 `4.57.x` 无法加载；Gemma 4 12B 还要求支持 `gemma4_unified`，不能用 Gemma 3 或普通 Gemma 4 类替代。仓库现有依赖锁定保持不变，建议在可联网机器准备兼容环境或离线安装包后传到服务器。接口依据：[Qwen3.5 官方配置](https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/config.json)、[Gemma 4 文档](https://huggingface.co/docs/transformers/model_doc/gemma4)、[Gemma 4 Unified 文档](https://huggingface.co/docs/transformers/model_doc/gemma4_unified)。

Qwen3.5 和 Gemma 4 复用 Qwen3-VL 的均匀、fps、指定关键帧采样、盲测、保存抽帧及二轮解释流程；视频处理器接收已采样帧及原始帧索引、原始 fps，关闭二次抽帧。默认关闭 thinking，使用 `sdpa`；Qwen3.5 可通过 `max_pixels` 调整视觉预算，Gemma 4 通过 `max_soft_tokens=70/140/280/560/1120` 调整（默认 `280`）。这五个模型也沿用 token 统计和 prompt 调试。InternVL3.5-30B-A3B 复用现有 InternVL3.5 的图块处理、均匀/关键帧采样、盲测、保存抽帧及二轮解释，不支持 fps 采样。

统一脚本对这 6 个模型固定使用单进程、多卡分配权重，默认每卡为推理预留 4 GiB；InternVL 同时按单图块执行视觉编码。按服务器空闲情况选择 GPU，并先用 `--limit 2` 短测：

```bash
bash evaluate_all_in_one.sh --model qwen3_5_27b --num_processes 1 --cuda_visible_devices 0,1,2,3 --num_frames 16 --limit 2
bash evaluate_all_in_one.sh --model qwen3_5_35b_a3b --num_processes 1 --cuda_visible_devices 0,1,2,3 --num_frames 16 --limit 2
bash evaluate_all_in_one.sh --model internvl3_5_30b_a3b --num_processes 1 --cuda_visible_devices 0,1,2,3 --num_frames 16 --limit 2
bash evaluate_all_in_one.sh --model gemma_4_31b --num_processes 1 --cuda_visible_devices 0,1,2,3 --num_frames 16 --limit 2
bash evaluate_all_in_one.sh --model gemma_4_26b_a4b --num_processes 1 --cuda_visible_devices 0,1,2,3 --num_frames 16 --limit 2
bash evaluate_all_in_one.sh --model gemma_4_12b --num_processes 1 --cuda_visible_devices 0,1,2,3 --num_frames 16 --limit 2
```

## 支持评估模式

| 模式 | 参数 | 说明 |
| --- | --- | --- |
| 均匀采样 | `--num_frames N` | 从视频中均匀采样 N 帧，默认 `16` 帧。 |
| 自己控制 fps 采样 | `--video_sample_fps F` | 本地按 F fps 抽帧后送给模型。 |
| 指定关键帧采样 | `--video_sampling_strategy specific` | 使用 `data/keyframe_mapping.json` 中的关键帧。 |
| 保存采样帧 | `--save_sample_frames true` | 默认不保存采样帧；开启后把本次评估实际抽取的帧写入 `sample_frames/`，用于核查抽帧结果。 |
| 平台控制 fps 采样 | `--video_input_mode file --video_sample_fps F` | 仅 Qwen API 模型支持，上传本地视频文件，由 DashScope 按 fps 抽帧。 |
| 盲测 | `--visual_input_mode none` | 不提供图片或视频，只把问题文本送给模型。 |
| 自然输出 | `--answer_mode natural` | 允许模型自然语言解释，最后用 `Final answer: ...` 给可抽取答案。指标仍使用抽取后的受限答案计算。 |
| 兜底答案抽取 | `--extractor_enabled true\|false` | 默认 `true`。设为 `false` 时仅用本地规则抽取答案，评估无需兜底 API Key。 |
| 结肠镜专家角色 | `--role_prompt true` | 在原始提示词最前面加入专家角色句，文本在 `lmms_eval/tasks/colovsi_bench/colovsi_bench.yaml` 的 `role_prompt` 中维护；默认 `false`。 |
| 回答后二轮解释 | `--explain_answer true` | 第一轮照常回答并评分，随后在同一条样本对话中追加 `Please explain your answer step by step.`；默认关闭。 |
| 二轮解释长度 | `--explanation_max_new_tokens N` | 设置第二轮解释的最大新 token 数，默认 `2048`，不改变第一轮输出长度。 |
| 导出评估报告 | `--generate_reports true` | 默认 `false`。开启后生成评估看板和题目级对错矩阵。见[可选评估报告](#可选评估报告)。 |
| 评估备注 | `--run_note "文本"` | 给本次评估记录添加自由文本备注，方便记录额外变量或实验条件。 |
| 数据版本 | `--data_version VERSION` | 标记本次评估使用的数据源或采样版本。Dashboard 和题目级矩阵会按该字段筛选，避免新旧采样数据混在一起统计。默认 `default`。 |
| 指定 CUDA 编号 | `--cuda_visible_devices 0,1` | 指定本次评估可见的 GPU 编号，会写入 `CUDA_VISIBLE_DEVICES`。 |

## 命令示例

### 单进程评估

```bash
bash evaluate_all_in_one.sh --model qwen2_5vl_72b_api --benchmark colovsi_bench --num_processes 1
```

### Qwen2.5-VL-32B 本地评估

```bash
bash evaluate_all_in_one.sh --model qwen2_5vl_32b --benchmark colovsi_bench --num_processes 1 --cuda_visible_devices 0,1,2,3
```

`qwen2_5vl_32b` 使用 `device_map=auto` 将模型分配到 `CUDA_VISIBLE_DEVICES` 指定的 GPU，因此固定以单进程启动；例如可用 `--cuda_visible_devices 0,1,2,3` 指定四张卡。

### InternVL3.5-38B 四卡评估

```bash
bash evaluate_all_in_one.sh --model internvl3_5_38b --benchmark colovsi_bench --data_version all --num_frames 32 --num_processes 1 --cuda_visible_devices 2,3,4,5 --limit 2
```

先短测，再去掉 `--limit 2` 运行完整评估。38B 使用单进程模型并行，启动脚本配置为 `device_map=balanced,vision_batch_size=1,gpu_memory_reserve_gib=4`：按各卡当前空闲显存减去 4 GiB 后分配权重，为视觉激活和语言模型 KV cache 留出空间；视觉编码按图块分批执行，保留全部采样帧、顺序及分辨率。显存预算不足时 Accelerate 可能将部分权重卸载到 CPU，速度会下降。

原先 `balanced_low_0` 配合未限制的权重显存预算，可能把视觉编码器所在卡填满；视频 `batch_size=1` 也会一次产生 32 帧的视觉编码批量。只减少生成长度或清理 CUDA 缓存不能解决第一步视觉编码的峰值。启动日志会输出各卡权重预算和实际 `device_map`；日志中的 GPU 编号是 `CUDA_VISIBLE_DEVICES` 重映射后的进程内编号。

直接使用 `lmms-eval` 时，可在 `--model_args` 中调整 `vision_batch_size`（正整数）及 `gpu_memory_reserve_gib`（正数，单位 GiB）。预留量是加载权重时的预算，不是运行时显存硬限制；更多图块或更长上下文仍可能需要更多预留空间。

### 多进程评估

```bash
bash evaluate_all_in_one.sh --model qwen3vl_8b --benchmark colovsi_bench --num_processes 2
```

### 均匀采样 16 帧

```bash
bash evaluate_all_in_one.sh --model internvl3_5_8b --benchmark colovsi_bench --num_processes 2 --num_frames 16
```

### 均匀采样 32 帧

```bash
bash evaluate_all_in_one.sh --model qwen3vl_8b --benchmark colovsi_bench --num_processes 2 --num_frames 32
```

### 自己控制 1fps 采样

```bash
bash evaluate_all_in_one.sh --model qwen3vl_8b --benchmark colovsi_bench --num_processes 2 --video_sample_fps 1
```

### 指定关键帧采样

```bash
bash evaluate_all_in_one.sh --model qwen3vl_8b --benchmark colovsi_bench --num_processes 2 --video_sampling_strategy specific
```

### 保存采样帧用于核查

```bash
bash evaluate_all_in_one.sh --model qwen3vl_8b --benchmark colovsi_bench --num_processes 2 --num_frames 16 --save_sample_frames true
```

`--save_sample_frames` 默认关闭，正常评估不会写出采样帧，避免大量 JPG I/O 拖慢评估。传 `true`、`1` 或 `yes` 时会开启保存，采样帧会写入 `sample_frames/{model}-{sampling}/...` 目录；关闭时可传 `false`、`0` 或 `no`。该开关只影响是否额外落盘核查帧，不改变抽帧策略本身。

### Qwen API 上传视频并由平台按 1fps 采样

```bash
bash evaluate_all_in_one.sh --model qwen2_5vl_72b_api --benchmark colovsi_bench --num_processes 1 --video_input_mode file --video_sample_fps 1
```

### 盲测

```bash
bash evaluate_all_in_one.sh --model qwen3vl_8b --benchmark colovsi_bench --num_processes 2 --visual_input_mode none
```

### 自然输出

```bash
bash evaluate_all_in_one.sh --model qwen3vl_8b --benchmark colovsi_bench --num_processes 1 --limit 2 --answer_mode natural
```

### 第一轮回答后追加第二轮解释

```bash
bash evaluate_all_in_one.sh \
  --model qwen3vl_8b \
  --benchmark colovsi_bench \
  --data_version 240_sample \
  --num_frames 32 \
  --num_processes 1 \
  --answer_mode restricted \
  --explain_answer true \
  --explanation_max_new_tokens 2048
```

`--explain_answer true` 会对每个样本执行两次生成：第一轮保持原问题和输出约束，其答案仍是唯一评分依据；第二轮保留第一轮对话与相同视觉输入，追加固定追问 `Please explain your answer step by step.`。`--explanation_max_new_tokens` 只控制第二轮解释长度，必须为正整数；开关关闭时不会执行第二轮。

启动脚本支持 Qwen3-VL、Qwen2.5-VL、Qwen3.5、InternVL3.5 和 Gemma 4 的二轮解释。第二轮内容保存在样本日志的 `answer_explanations` 字段，评分始终使用第一轮答案。每题会多执行一次生成。完整的数据结构见 [`ANSWER_EXPLANATION.md`](ANSWER_EXPLANATION.md)。

### 添加评估备注

```bash
bash evaluate_all_in_one.sh --model qwen3vl_8b --benchmark colovsi_bench --num_processes 2 --num_frames 16 --run_note "prompt=v2 temperature=0 data=sampleA"
```

### 结肠镜专家角色消融

角色句与回答格式提示词统一在 `lmms_eval/tasks/colovsi_bench/colovsi_bench.yaml` 中维护，目前为 `role_prompt: "You are an expert in colonoscopy."`。`--role_prompt true` 启用，省略参数或传 `--role_prompt false` 均不启用。启用后只在原始输入文本前增加这一句，媒体说明、问题、选项和回答格式要求保持一致；图片、视频、盲测以及受限/自然输出均支持。

```bash
# 无角色组
bash evaluate_all_in_one.sh --model qwen3vl_8b --num_processes 1 --num_frames 16 --answer_mode restricted --explain_answer false --data_version 240_sample_v3 --output_path logs/role_ablation/no_role

# 专家角色组：其余参数与无角色组相同
bash evaluate_all_in_one.sh --model qwen3vl_8b --num_processes 1 --num_frames 16 --answer_mode restricted --explain_answer false --data_version 240_sample_v3 --output_path logs/role_ablation/expert --role_prompt true
```

两组使用同一个实际数据集；上面的数据版本标签按实际情况填写。原有答案抽取逻辑照常运行。`results.json` 的 `config.role_prompt`、逐题日志的 `args.role_prompt` 和评分记录的 `role_prompt` 均保存 JSON 布尔值 `true`/`false`，不添加 `role_prompt_version`。启用角色的运行目录自动附加 `_role_prompt_true`，避免同一分钟运行两组时写入相同目录。

Dashboard 和题目矩阵支持角色条件筛选；Dashboard 按角色条件分别保留最新图表记录，题目矩阵的运行列、详情和 CSV 都显示角色条件。历史记录缺少该字段时按 `false` 处理。

运行两组后，用明确的逐题日志路径进行配对比较：

```bash
python tools/compare_role_ablation.py \
  --baseline logs/role_ablation/no_role/colovsi_bench/<无角色运行目录>/colovsi_bench.json \
  --expert logs/role_ablation/expert/colovsi_bench/<专家运行目录>/colovsi_bench.json \
  --output_prefix docs/role_ablation/qwen3vl_8b
```

上述路径占位符需替换为实际目录。脚本校验模型、模型参数、数据版本、输出模式、生成参数、随机种子等记录，以及两组题号、题目、选项、标准答案和媒体是否一致；不匹配或存在重复题号会报错。输出同名 CSV、JSON、HTML，包括逐题答案/得分变化、各题型、图片/视频分数、题型宏平均 Overall、答案抽取失败率和兜底抽取次数。默认进行 2000 次配对 bootstrap，按媒体文件聚类重采样并重新计算指标；缺少媒体标识时按题重采样，并在结果中说明。`--bootstrap_resamples 0` 可关闭置信区间计算。

### 使用新的采样数据版本

```bash
bash evaluate_all_in_one.sh --model qwen3vl_8b --benchmark colovsi_bench --num_processes 2 --num_frames 16 --data_version new_sample_202606
```

`--data_version` 会写入 `results.json` 的 `config.data_version`，并同步进入 `docs/eval_dashboard_data.json` 和 `docs/eval_question_matrix.json`。同一份 dashboard 中可以保留多个数据版本的历史记录，但页面默认只展示最新评估记录对应的数据版本；需要跨版本查看时，可以在页面筛选器中选择 `全部数据版本`。

### 评估多个模型

```bash
bash evaluate_all_in_one.sh --model qwen3vl_8b,internvl3_5_8b --benchmark colovsi_bench --num_processes 2 --num_frames 16
```

### 评估全部模型

```bash
bash evaluate_all_in_one.sh --model all --benchmark colovsi_bench --num_processes 2 --num_frames 16
```

## 可选评估报告

用 `--generate_reports true` 在评估结束后生成或更新评估看板和题目级对错矩阵。两者默认关闭，常规评估仍保存 `results.json` 和逐题日志 `colovsi_bench.json`。

```bash
bash evaluate_all_in_one.sh --model qwen3vl_8b --num_processes 1 --limit 2 --generate_reports true
```

看板写入 `docs/eval_dashboard.html` 和 `docs/eval_dashboard_data.json`。题目矩阵写入 `docs/eval_question_matrix.html` 和 `docs/eval_question_matrix.json`。也可以从已有日志生成报告，无须重跑评估。

```bash
python tools/update_eval_dashboard.py /path/to/run/results.json
python tools/update_eval_question_matrix.py /path/to/run/colovsi_bench.json
```

历史逐题日志 `vsibench.json` 仍可用于生成题目矩阵和统计子集分数。

评估记录表会保留全部历史记录，并显示 `数据版本`、`角色提示` 和 `备注` 列。Dashboard 默认展示最新评估记录对应的数据版本，图表按同一数据版本、同一模型、同一采样策略、同一输出模式和同一角色条件只取最新记录；如果需要对比不同采样数据源，可以在页面筛选器中切换数据版本或选择 `全部数据版本`。

## 评估指标

VSI-Bench 当前根据每条样本的 `answer_type` 选择计分指标；旧数据如果没有该字段，则根据 `question_type` 推断。所有聚合结果最终都会乘以 100，因此控制台、`results.json` 和 Dashboard 中展示的分数范围均为 0～100。

### 题型与指标

| 答案类型 | 当前题型 | 指标 |
| --- | --- | --- |
| 选择题 `multiple_choice` | `object_rel_direction`、`fold_rel_depth`、`route_planning`、`object_order`、`action_order` | Accuracy（精确匹配准确率） |
| 数值题 `numeric` | `object_counting`、`action_counting`、`polyp_size_estimation` | `MRA:.5:.95:.05`（平均相对准确率） |

选择题先把模型输出抽取并规范化成选项字母，再与 `ground_truth` 做不区分大小写的精确匹配：

```text
单题 Accuracy = 1，预测选项字母与真实答案相同
单题 Accuracy = 0，其他情况
题型 Accuracy = 该题型所有样本单题 Accuracy 的平均值
```

输出选项正文时，答案抽取器会尝试映射回对应的选项字母。无法提取出有效选项、提取结果不在合法选项范围内或答案错误时，该题得 0 分。

数值题采用 VSI-Bench 的 Mean Relative Accuracy（MRA）。先计算相对误差：

```text
relative_error = |prediction - ground_truth| / |ground_truth|
```

然后依次使用 `0.50、0.55、0.60、...、0.95` 共 10 个准确率阈值判断：

```text
relative_error <= 1 - threshold
```

也就是对应允许的相对误差依次为 `50%、45%、40%、...、5%`。满足一个阈值得 1，否则得 0；10 次判断的平均值就是该数值题的单题 MRA。因此单题 MRA 可能为 `0、0.1、0.2、...、1.0`，题型 MRA 是该题型所有样本单题 MRA 的平均值。真实值为 0 时，只有预测值也为 0 才按零误差处理；无法提取或转换成数值时，该题得 0 分。

### 聚合分数

当前会输出以下聚合结果：

| 结果字段 | 含义 |
| --- | --- |
| `overall` | 8 个题型原始分的等权算术平均，每个题型权重均为 `1/8`，不会因题量不同而改变权重。 |
| `image_overall` | 仅图像样本的单题得分等权平均；数据中没有图像样本时不输出。 |
| `video_overall` | 仅视频样本的单题得分等权平均；数据中没有视频样本时不输出。 |
| `{question_type}_accuracy` | 对应选择题题型的平均 Accuracy。 |
| `{question_type}_MRA:.5:.95:.05` | 对应数值题题型的平均 MRA。 |

完整评估应包含全部 8 个题型；使用 `--limit` 等方式只评估部分题型时，`overall` 仅对实际出现的题型等权平均。`image_overall` 和 `video_overall` 保持逐题平均，用于观察不同媒体类型上的样本级表现。

默认八类题型的输出顺序为：`object_counting`、`action_counting`、`object_rel_direction`、`fold_rel_depth`、`route_planning`、`object_order`、`action_order`、`polyp_size_estimation`。如果同一个 `question_type` 同时包含多种 `answer_type`，结果字段会额外带上答案类型，避免不同指标重名。

自然输出模式和直接输出模式最终都使用 `restricted_prediction` 计分。大模型兜底只负责从原始回答中提取模型已经明确给出的答案，不负责重新解题；提取失败的样本仍按 0 分处理。

## 自然输出、二轮解释和题目级对错矩阵

默认 `--answer_mode restricted` 会保持原来的受限回答方式：选择题只输出选项，数值题只输出数字。

使用 `--answer_mode natural` 时，VSI-Bench prompt 会允许模型解释或描述推理过程，但要求最后给一行可抽取答案：

```text
Final answer: A
Final answer: 12.3
```

第一轮自然输出的评分字段含义如下：

| 字段 | 含义 |
| --- | --- |
| `natural_prediction` | 在任务评分记录中，natural 模式保存模型第一轮原始完整输出；restricted 模式为空。 |
| `restricted_prediction` | natural 模式保存抽取出的选项字母或数字；restricted 模式保存模型直接回答。 |
| `prediction` | 兼容旧流程，仍然等于 `restricted_prediction`。 |

现有 aggregate 指标只使用 `restricted_prediction` 计算，不直接使用自然输出计算指标。

如果同时启用 `--explain_answer true`，第二轮解释单独保存在样本日志的 `answer_explanations` 中，不参与评分。题目级对错矩阵为了统一展示，将第一轮和第二轮拆成以下字段：

| 矩阵字段 | 含义 |
| --- | --- |
| `first_turn_prediction` | 第一轮原始输出，无论第一轮使用 restricted 还是 natural 模式。 |
| `restricted_prediction` | 从第一轮得到的评分用答案。 |
| `natural_prediction` | 第一条第二轮解释；没有开启二轮解释时为空。 |
| `answer_explanations` | 全部第二轮解释记录，包含被解释的第一轮答案、追问和生成参数。 |

### 配置兜底答案抽取

受限输出和自然输出都会先用本地规则抽取答案。规则抽取失败后，兜底接口从第一轮模型原文中提取明确给出的选项或数字。接口返回 `EXTRACTION_FAILED` 时，该题计 0 分。接口返回无权限、密钥无效、模型不存在等不可恢复错误时，评估会中断并报告服务端错误。

在 Linux 启动脚本中，`--extractor_provider` 选择供应商，`--extractor_model` 填写该供应商的 API 模型 ID。`--model` 仍指定被评估的模型。以下示例使用已设置的 DeepSeek API 密钥。

```bash
VSI_LLM_EXTRACTOR_API_KEY="$DEEPSEEK_API_KEY" \
bash evaluate_all_in_one.sh --model qwen3vl_8b --num_processes 1 \
  --answer_mode natural --limit 20 \
  --extractor_provider deepseek --extractor_model deepseek-flash
```

| `--extractor_provider` | 默认抽取模型 ID |
| --- | --- |
| `siliconflow`（默认） | `Qwen/Qwen3.5-27B` |
| `deepseek` | `deepseek-flash` |
| `dashscope` | `qwen-plus` |
| `custom` | 通过 `--extractor_model` 或 `VSI_LLM_EXTRACTOR_MODEL` 指定 |

供应商和模型也可用 `VSI_LLM_EXTRACTOR_PROVIDER` 和 `VSI_LLM_EXTRACTOR_MODEL` 设置，命令行参数优先。用 `VSI_LLM_EXTRACTOR_BASE_URL` 覆盖供应商默认地址，例如百炼工作空间专属地址。`VSI_LLM_EXTRACTOR_API_URL` 可指定完整的 Chat Completions 地址，优先于 `VSI_LLM_EXTRACTOR_BASE_URL`。使用 `custom` 时须设置其中一个地址。密钥通过 `VSI_LLM_EXTRACTOR_API_KEY` 提供，百炼也可使用 `DASHSCOPE_API_KEY`。

启动脚本默认启用兜底抽取。用 `--extractor_enabled false` 关闭后，仍由本地规则解析答案并评分。规则无法提取答案的样本计 0 分。也可以通过环境变量 `VSI_LLM_EXTRACTOR_ENABLED` 设置，命令行参数优先。

```bash
bash evaluate_all_in_one.sh --model qwen3vl_8b --num_processes 1 --limit 2 --extractor_enabled false
```

## Prompt 调试

`qwen3vl.py` 适配器支持通过环境变量把真实送入模型的 prompt 落盘，用于排查模型是否收到了正确的问题、视觉消息和 chat template。默认不开启，不设置 `VSI_DEBUG_PROMPT_DIR` 时不会写任何调试文件。

调试文件是 JSON，包含：

| 字段 | 含义 |
| --- | --- |
| `messages` | 调用 `processor.apply_chat_template` 前的结构化消息。 |
| `rendered_chat_template` | 套用模型 chat template 后的完整文本。 |
| `generation_kwargs` | 当前样本实际使用的生成参数。 |
| `media_type` | 当前样本输入类型，例如 `image`、`video` 或 `text`。 |
| `metadata` | `task`、`split`、`doc_id` 等定位信息。 |

常用环境变量：

| 环境变量 | 作用 |
| --- | --- |
| `VSI_DEBUG_PROMPT_DIR` | 调试 JSON 输出目录。设置后才会启用 prompt dump。 |
| `VSI_DEBUG_PROMPT_LIMIT` | 最多输出多少条 prompt，默认 `5`。 |
| `VSI_DEBUG_PROMPT_DOC_IDS` | 只输出指定 `doc_id`，多个 id 用英文逗号分隔，例如 `362,365,370`。 |

一次性运行时开启：

```bash
VSI_DEBUG_PROMPT_DIR=docs/prompt_debug \
VSI_DEBUG_PROMPT_DOC_IDS=362,365,370 \
VSI_DEBUG_PROMPT_LIMIT=20 \
bash evaluate_all_in_one.sh --model medmo_8b_next --answer_mode natural --limit 400
```

如果希望脚本默认允许外部开关控制，可以在 `evaluate_all_in_one.sh` 初始化区加入：

```bash
export VSI_DEBUG_PROMPT_DIR="${VSI_DEBUG_PROMPT_DIR:-}"
export VSI_DEBUG_PROMPT_DOC_IDS="${VSI_DEBUG_PROMPT_DOC_IDS:-}"
export VSI_DEBUG_PROMPT_LIMIT="${VSI_DEBUG_PROMPT_LIMIT:-5}"
```

这三行不会固定开启调试；含义是保留运行命令里传入的环境变量，如果没有传入就使用空值或默认值。若要固定开启，可以直接写：

```bash
export VSI_DEBUG_PROMPT_DIR=docs/prompt_debug
```

该功能目前只对继承 `lmms_eval/models/qwen3vl.py` 的本地模型适配器生效，包括 `qwen2_5vl_7b`、`qwen2_5vl_32b`、`qwen3vl`、`qwen3vl_2b`、`qwen3vl_32b`、`medmo_8b_next`、`lingshu_7b` 和 `lingshu_32b`。它不影响 API 模型，也不影响没有继承 `Qwen3VL` 的本地模型。

## 水平基线

看板可以从 Excel 题库计算基线，并显示在「指标对比」图表中。用 `--baseline_excel` 提供题库文件。缺少题库和缓存时，看板仍会生成，并在终端提示如何指定题库路径。

```bash
python tools/update_eval_dashboard.py --baseline_excel /path/to/questions.xlsx
```

基线会同时缓存到：

```text
docs/eval_baselines.json
```

远程服务器没有本地 Excel 时，dashboard 会自动读取这个 JSON 缓存继续显示基线。更新题库后，可以只重新生成基线缓存：

```bash
python tools/update_eval_dashboard.py --update_baseline_cache_only --baseline_excel /path/to/questions.xlsx
```

或者在追加某个 `results.json` 时同时指定题库：

```bash
python tools/update_eval_dashboard.py /path/to/run/results.json --baseline_excel /path/to/questions.xlsx
```

### 基线含义

选择题类别会生成两条基线：

| 基线 | 含义 |
| --- | --- |
| 随机基线 | 每道题按选项数随机猜，分数是该类别内 `1 / 选项个数` 的平均，再乘以 100。若每题都是 4 个选项，就是 25 分。 |
| 频率基线 | 统计该类别正确答案标签分布，永远猜出现最多的那个标签，能拿到的分数比例再乘以 100。 |

数值题类别会生成一条基线：

| 基线 | 含义 |
| --- | --- |
| 常数基线MRA | 取该类别全部真值的中位数作为固定预测值，对每道题都预测这个常数，再按 VSI-Bench 的 MRA 阈值规则计算平均分并乘以 100。 |

这些基线不是模型结果，只是“地板线”：用来判断模型在某个题型上是否明显超过随机猜、答案分布偏置，或数值题的常数猜测策略。

随机基线、频率基线和数值题常数基线仅在 Dashboard 中作为参考线展示，不参与 `overall` 计算。

## 致谢与许可

评估代码改编自 [Thinking in Space](https://github.com/vision-x-nyu/thinking-in-space)，并使用 [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) 的评估框架。代码许可见 [LICENSE](LICENSE)。
