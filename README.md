# ColoVSI-Bench

This repository contains the evaluation code for *ColoVSI-Bench: A Colonoscopy Visual-Spatial Intelligence Benchmark for Multimodal Large Language Models*.

ColoVSI-Bench evaluates the visual-spatial abilities of multimodal large language models in colonoscopy. It covers eight spatial and temporal tasks with 3,255 questions from six data sources, including 1,681 image questions and 1,574 video questions.

## Installation

```bash
git clone https://github.com/javaPengh/ColoVSI-Bench.git
cd ColoVSI-Bench
python -m pip install -e .
```

## Model weights

Download the complete checkpoint for the model you want to evaluate.

## Benchmark data

The download link will be added when available.

Set the local dataset and annotation paths in the [task configuration](lmms_eval/tasks/colovsi_bench/colovsi_bench.yaml). For a local Parquet test split, use a configuration like this.

```yaml
dataset_path: /absolute/path/to/colovsi-bench
dataset_kwargs:
  data_files:
    test: /absolute/path/to/test.parquet
  cache_dir: colovsi_bench
  video: true
```

## Evaluation

![ColoVSI-Bench evaluation results](resources/eval_result.png)

Fallback answer extraction is enabled by default. Set the extraction provider and its API key in your shell before running an evaluation.

```bash
export VSI_LLM_EXTRACTOR_PROVIDER=provider_name
export VSI_LLM_EXTRACTOR_API_KEY='your_api_key'
```

Set `model` to the launcher ID of the model you want to evaluate.

```bash
bash evaluate_all_in_one.sh --model "$model"
```

## Results and scoring

Each run writes aggregate scores to `results.json` and per-question results to `colovsi_bench.json` under `logs/` by default.

- **Multiple-choice accuracy.** A question scores 1 if the extracted option letter matches the reference answer and 0 otherwise.
- **Mean Relative Accuracy (MRA) for numerical answers.** A question's score is the fraction of ten relative-error tolerances it meets, from 50% down to 5% in five-percentage-point steps. When the reference value is zero, only a prediction of zero earns credit.
- **Overall score.** The overall score is the unweighted mean of the question-type scores for the types represented in the run. Image and video scores are averaged over their respective samples. Aggregate scores are reported on a 0–100 scale.

## Attribution and license

The evaluation code is adapted from [Thinking in Space / VSI-Bench](https://github.com/vision-x-nyu/thinking-in-space), which builds on the [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) evaluation framework. Numerical questions use the MRA metric introduced by [Yang et al.](https://arxiv.org/abs/2412.14171). See [LICENSE](LICENSE) for the code license and upstream copyright notice.
