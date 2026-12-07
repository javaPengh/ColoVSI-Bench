"""Compare two explicit VSI-Bench sample logs with paired questions and fixed settings."""

import argparse
import csv
import html
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

try:
    from tools.update_eval_question_matrix import build_question_rows
except ModuleNotFoundError:
    from update_eval_question_matrix import build_question_rows


# These are the question types included in VSI-Bench's Overall macro average.
OVERALL_TYPES = {"object_counting", "action_counting", "object_rel_direction", "fold_rel_depth", "route_planning", "object_order", "action_order", "polyp_size_estimation"}
CONTROL_ARGS = ("model", "tasks", "data_version", "answer_mode", "gen_kwargs", "seed", "limit", "num_fewshot", "batch_size")
CSV_FIELDS = (
    "doc_id",
    "question_type",
    "answer_type",
    "media_type",
    "media_path",
    "question",
    "options",
    "ground_truth",
    "baseline_output",
    "expert_output",
    "baseline_answer",
    "expert_answer",
    "answer_changed",
    "baseline_score",
    "expert_score",
    "score_delta",
    "change",
)


def enabled(value):
    normalized = str(value).strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"Invalid role_prompt value: {value!r}; expected true or false.")
    return normalized == "true"


def load_run(path, expected_role):
    path = Path(path).expanduser().resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("logs"):
        raise ValueError(f"Expected a non-empty sample log with args/logs: {path}")
    args = data.get("args", {})
    if enabled(args.get("role_prompt", False)) != expected_role:
        raise ValueError(f"{path}: expected role_prompt={str(expected_role).lower()}.")
    rows = build_question_rows(data, path)
    indexed = {}
    for row in rows:
        key = str(row["doc_id"])
        if not key or key in indexed:
            raise ValueError(f"Missing or duplicate source question ID {key!r} in {path}.")
        if row.get("role_prompt") != expected_role:
            raise ValueError(f"Question {key}: role_prompt conflicts with the run condition.")
        if row.get("score") is None or not math.isfinite(float(row["score"])):
            raise ValueError(f"Question {key}: no finite score found in {path}.")
        indexed[key] = row
    return data, indexed


def model_args(value):
    if isinstance(value, dict):
        return value
    return dict(part.strip().split("=", 1) for part in str(value or "").split(",") if "=" in part)


def without_role_text(value):
    if isinstance(value, dict):
        return {key: without_role_text(item) for key, item in value.items() if key != "role_prompt"}
    if isinstance(value, list):
        return [without_role_text(item) for item in value]
    if isinstance(value, str) and value.startswith("<function "):
        # TaskConfig serializes Python functions with process-specific addresses.
        return re.sub(r" at 0x[0-9a-fA-F]+(?=>)", "", value)
    return value


def validate_controls(baseline, expert):
    left, right = baseline.get("args", {}), expert.get("args", {})
    defaults = {"data_version": "default", "answer_mode": "restricted", "gen_kwargs": None, "seed": [0, 1234, 1234, 1234], "batch_size": "1"}
    for key in CONTROL_ARGS:
        if left.get(key, defaults.get(key)) != right.get(key, defaults.get(key)):
            raise ValueError(f"Experiment settings differ: {key}. Use runs with identical settings.")
    if model_args(left.get("model_args")) != model_args(right.get("model_args")):
        raise ValueError("Experiment settings differ: model_args (weights, sampling, visual input or adapter settings).")
    left_config, right_config = baseline.get("model_configs"), expert.get("model_configs")
    if left_config is not None and right_config is not None and without_role_text(left_config) != without_role_text(right_config):
        raise ValueError("Task configurations differ beyond role_prompt.")


def same_answer(left, right, answer_type):
    if answer_type == "numeric":
        try:
            return float(left) == float(right)
        except (TypeError, ValueError):
            pass
    return str(left or "").strip().casefold() == str(right or "").strip().casefold()


def pair_rows(baseline, expert):
    if baseline.keys() != expert.keys():
        missing = len(baseline.keys() - expert.keys())
        extra = len(expert.keys() - baseline.keys())
        raise ValueError(f"Question sets differ: {missing} missing and {extra} extra expert questions. Compare complete matching runs.")
    pairs = []
    for key, left in baseline.items():
        right = expert[key]
        for field in ("question_type", "answer_type", "question", "options", "ground_truth", "media_type", "media_path"):
            if left.get(field) != right.get(field):
                raise ValueError(f"Question {key}: {field} differs between runs.")
        delta = float(right["score"]) - float(left["score"])
        pair = {field: left.get(field, "") for field in CSV_FIELDS[:9]}
        pair.update(
            baseline_output=left.get("first_turn_prediction", ""),
            expert_output=right.get("first_turn_prediction", ""),
            baseline_answer=left.get("restricted_prediction", ""),
            expert_answer=right.get("restricted_prediction", ""),
            answer_changed=not same_answer(left.get("restricted_prediction"), right.get("restricted_prediction"), left["answer_type"]),
            baseline_score=float(left["score"]),
            expert_score=float(right["score"]),
            score_delta=delta,
            change="improved" if delta > 0 else "worsened" if delta < 0 else "unchanged",
        )
        pair["baseline_extraction_failed"] = left.get("restricted_prediction") in (None, "", "提取失败")
        pair["expert_extraction_failed"] = right.get("restricted_prediction") in (None, "", "提取失败")
        pair["baseline_llm_extraction_used"] = left.get("llm_extraction_used", False)
        pair["expert_llm_extraction_used"] = right.get("llm_extraction_used", False)
        pairs.append(pair)
    return pairs


def metric_values(rows, condition):
    by_type, by_media = defaultdict(list), defaultdict(list)
    for row in rows:
        by_type[row["question_type"]].append(row[f"{condition}_score"])
        by_media[row["media_type"]].append(row[f"{condition}_score"])
    means = {key: sum(values) / len(values) for key, values in by_type.items()}
    overall = [score for key, score in means.items() if key in OVERALL_TYPES]
    result = {f"question_type/{key}": value for key, value in means.items()}
    result.update({f"media/{key}": sum(values) / len(values) for key, values in by_media.items()})
    if overall:
        result["overall"] = sum(overall) / len(overall)
    return result


def quantile(values, probability):
    values = sorted(values)
    position = (len(values) - 1) * probability
    index = int(position)
    fraction = position - index
    return values[index] * (1 - fraction) + values[min(index + 1, len(values) - 1)] * fraction


def summarize(rows, n_resamples=2000, seed=42):
    baseline, expert = metric_values(rows, "baseline"), metric_values(rows, "expert")
    metrics = {key: {"baseline": value, "expert": expert[key], "delta": expert[key] - value, "ci95": None} for key, value in baseline.items()}
    clusters = defaultdict(list)
    complete_media = all(row.get("media_path") for row in rows)
    for row in rows:
        clusters[row["media_path"] if complete_media else str(row["doc_id"])].append(row)
    groups = list(clusters.values())
    distributions = defaultdict(list)
    rng = random.Random(seed)
    overall_types = {row["question_type"] for row in rows} & OVERALL_TYPES
    for _ in range(n_resamples if len(groups) > 1 else 0):
        sample = [row for group in rng.choices(groups, k=len(groups)) for row in group]
        left, right = metric_values(sample, "baseline"), metric_values(sample, "expert")
        # Require the original metric scope, especially the Overall set of task types.
        sampled_types = {row["question_type"] for row in sample} & OVERALL_TYPES
        for key in left:
            if key != "overall" or sampled_types == overall_types:
                distributions[key].append(right[key] - left[key])
    for key, values in distributions.items():
        if len(values) >= 100:
            metrics[key]["ci95"] = [quantile(values, 0.025), quantile(values, 0.975)]
        metrics[key]["bootstrap_valid_resamples"] = len(values)
    count = len(rows)
    return {
        "question_count": count,
        "changes": dict(Counter(row["change"] for row in rows)),
        "answer_changed_count": sum(row["answer_changed"] for row in rows),
        "metrics": metrics,
        "extraction": {
            condition: {
                "failed_count": sum(row[f"{condition}_extraction_failed"] for row in rows),
                "failed_rate": sum(row[f"{condition}_extraction_failed"] for row in rows) / count,
                "llm_used_count": sum(row[f"{condition}_llm_extraction_used"] for row in rows),
            }
            for condition in ("baseline", "expert")
        },
        "bootstrap": {
            "resamples": n_resamples,
            "seed": seed,
            "unit": "media" if complete_media else "question",
            "cluster_count": len(groups),
            "method": "paired percentile",
            "note": "每次配对重采样后重新计算题型宏平均；缺少媒体标识时按题重采样。置信区间仅描述当前样本的重采样不确定性。",
        },
    }


def csv_value(value):
    if not isinstance(value, str):
        return "" if value is None else value
    text = str(value if value is not None else "")
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def write_outputs(rows, summary, prefix):
    prefix = Path(prefix).expanduser().resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = {kind: Path(str(prefix) + "." + kind) for kind in ("csv", "json", "html")}
    with paths["csv"].open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows({key: csv_value(row.get(key)) for key in CSV_FIELDS} for row in rows)
    paths["json"].write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    esc = lambda value: html.escape(str(value if value is not None else ""))
    metric_rows = "".join(f"<tr><td>{esc(key)}</td><td>{value['baseline']:.3f}</td><td>{value['expert']:.3f}</td><td>{value['delta']:+.3f}</td><td>{esc(value['ci95'])}</td></tr>" for key, value in summary["metrics"].items())
    question_rows = "".join(
        f"<tr><td>{esc(row['doc_id'])}</td><td>{esc(row['question_type'])}</td><td>{esc(row['question'])}<pre>{esc(row['options'])}</pre></td><td>{esc(row['ground_truth'])}</td><td>{esc(row['baseline_answer'])}</td><td>{esc(row['expert_answer'])}</td><td>{row['baseline_score']:.3f}</td><td>{row['expert_score']:.3f}</td><td>{row['score_delta']:+.3f}</td></tr>"
        for row in rows
    )
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>结肠镜专家角色消融</title>
<style>body{{font:15px system-ui;margin:30px;color:#172033}}table{{border-collapse:collapse;width:100%;margin:20px 0}}td,th{{padding:10px;border:1px solid #dce1e8;text-align:left}}pre{{white-space:pre-wrap}}.table{{overflow:auto}}</style>
<h1>结肠镜专家角色消融</h1><p>{len(rows)} 道配对题目 · 无角色 false / 专家角色 true · 分数范围 0–100，差值为专家组减无角色组。</p>
<p>改善 {summary['changes'].get('improved', 0)} 题；下降 {summary['changes'].get('worsened', 0)} 题；答案改变 {summary['answer_changed_count']} 题。</p>
<p>无角色日志：{esc(summary['baseline_path'])}<br>专家角色日志：{esc(summary['expert_path'])}</p>
<h2>指标比较</h2><div class="table"><table><tr><th>指标</th><th>无角色</th><th>专家角色</th><th>差值</th><th>差值 95% CI</th></tr>{metric_rows}</table></div>
<p>{esc(summary['bootstrap']['note'])} 重采样单位：{esc(summary['bootstrap']['unit'])}；单位数：{summary['bootstrap']['cluster_count']}。CI 为 None 表示未计算或有效重采样不足。</p>
<p>答案提取失败数：无角色 {summary['extraction']['baseline']['failed_count']}；专家角色 {summary['extraction']['expert']['failed_count']}。完整统计与原始输出见同名 JSON、CSV。</p>
<h2>逐题比较</h2><div class="table"><table><tr><th>题号</th><th>题型</th><th>问题与选项</th><th>标准答案</th><th>无角色答案</th><th>专家答案</th><th>无角色得分</th><th>专家得分</th><th>差值</th></tr>{question_rows}</table></div></html>"""
    paths["html"].write_text(page, encoding="utf-8")
    return {key: str(value) for key, value in paths.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path, help="VSI-Bench sample JSON with role_prompt=false (historical missing field also means false).")
    parser.add_argument("--expert", required=True, type=Path, help="VSI-Bench sample JSON with role_prompt=true.")
    parser.add_argument("--output_prefix", type=Path, default=Path("docs/role_ablation/compare"))
    parser.add_argument("--bootstrap_resamples", type=int, default=2000, help="Number of paired bootstrap samples; 0 disables confidence intervals.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap_resamples < 0:
        parser.error("--bootstrap_resamples must be non-negative")
    baseline, left = load_run(args.baseline, False)
    expert, right = load_run(args.expert, True)
    validate_controls(baseline, expert)
    rows = pair_rows(left, right)
    summary = summarize(rows, args.bootstrap_resamples, args.seed)
    summary.update(baseline_path=str(args.baseline.resolve()), expert_path=str(args.expert.resolve()), baseline_role_prompt=False, expert_role_prompt=True)
    print(json.dumps(write_outputs(rows, summary, args.output_prefix), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
