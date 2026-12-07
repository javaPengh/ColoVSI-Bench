"""CPU checks for prompt isolation, role metadata and paired ablation analysis."""

import argparse
import ast
import copy
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import OrderedDict
from functools import partial
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import compare_role_ablation as compare
from tools import update_eval_dashboard as dashboard
from tools import update_eval_question_matrix as matrix


def prompt_namespace():
    tree = ast.parse((ROOT / "lmms_eval/tasks/colovsi_bench/utils.py").read_text(encoding="utf-8"))
    constants = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(target, ast.Name) and target.id == "hf_home" for target in node.targets):
                break
            constants.append(node)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    namespace = dict(os=os, pd=pd, re=re, Path=Path)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *constants, *functions], type_ignores=[])), "utils.py", "exec"), namespace)
    return namespace


def task_config():
    source = (ROOT / "lmms_eval/tasks/colovsi_bench/colovsi_bench.yaml").read_text(encoding="utf-8")
    return yaml.safe_load("\n".join(line for line in source.splitlines() if "!function" not in line))


def task_kwargs():
    return task_config()["lmms_eval_specific_kwargs"]


def sample(role=False):
    logs = []
    for index, (kind, answer_type, score) in enumerate((("object_rel_direction", "multiple_choice", 0), ("object_rel_direction", "multiple_choice", 1), ("polyp_size_estimation", "numeric", 0.5))):
        metric = "accuracy" if answer_type == "multiple_choice" else matrix.MRA_METRIC
        doc = {
            "question_id": f"q{index}",
            "question_type": kind,
            "answer_type": answer_type,
            "question": "Which side?" if index < 2 else "How large?",
            "options": ["A. left", "B. right"] if index < 2 else [],
            "ground_truth": "A" if index < 2 else "2",
            "media_type": "video",
            "media_path": f"clip{index}.mp4",
        }
        logs.append(
            {"doc_id": index, "doc": doc, "target": doc["ground_truth"], "resps": [["A" if index == 1 else "B" if index == 0 else "3"]], "colovsi_bench_score": {metric: score, "prediction": "A" if index == 1 else "B" if index == 0 else "3"}}
        )
    return {"args": {"model": "qwen3vl", "model_args": "max_frames_num=16", "data_version": "v1", "role_prompt": role}, "logs": logs}


class PromptTests(unittest.TestCase):
    def test_aggregation_skips_the_unrepresented_media_type(self):
        namespace = prompt_namespace()
        namespace.update(OrderedDict=OrderedDict, eval_logger=logging.getLogger(__name__))
        aggregate = namespace["vsibench_aggregate_results"]
        for present, absent in (("image", "video"), ("video", "image")):
            with self.subTest(media_type=present):
                rows = [{"media_type": present, "question_type": "object_rel_direction", "accuracy": score} for score in (0, 1)]
                metrics = aggregate(rows)
                self.assertEqual(metrics["overall"], 50)
                self.assertEqual(metrics[f"{present}_overall"], 50)
                self.assertNotIn(f"{absent}_overall", metrics)

    def test_configured_metric_matches_the_emitted_sample_score(self):
        config = task_config()
        doc = dict(sample()["logs"][0]["doc"])
        with patch.dict(os.environ, {"VSI_ANSWER_MODE": "restricted", "VSI_LLM_EXTRACTOR_ENABLED": "false"}):
            scores = prompt_namespace()["vsibench_process_results"](doc, ["A"])
        self.assertEqual(config["task"], "colovsi_bench")
        self.assertEqual(config["dataset_kwargs"]["cache_dir"], "colovsi_bench")
        self.assertEqual(config["metric_list"][0]["metric"], "colovsi_bench_score")
        self.assertEqual(scores["colovsi_bench_score"]["accuracy"], 1)

    def test_only_role_sentence_changes_across_input_and_answer_modes(self):
        render = prompt_namespace()["vsibench_doc_to_text"]
        kwargs = task_kwargs()
        for model in kwargs:
            for visual in ("visual", "none"):
                for mode in ("restricted", "natural"):
                    for media, suffix in (("image", ".jpg"), ("video", ".mp4")):
                        for answer_type in ("multiple_choice", "numeric"):
                            with self.subTest(model=model, visual=visual, mode=mode, media=media, answer=answer_type):
                                doc = {"question": "Test question?", "answer_type": answer_type, "media_type": media, "media_path": "clip" + suffix, "options": ["A. left", "B. right"]}
                                with patch.dict(os.environ, {"VSI_ANSWER_MODE": mode, "VSI_VISUAL_INPUT_MODE": visual, "VSI_ROLE_PROMPT": "false"}):
                                    baseline = render(doc, kwargs[model])
                                    os.environ["VSI_ROLE_PROMPT"] = "true"
                                    expert = render(doc, kwargs[model])
                                self.assertEqual(expert, kwargs[model]["role_prompt"] + "\n" + baseline)
                                self.assertNotIn(kwargs[model]["role_prompt"], baseline)

    def test_default_is_off_and_missing_enabled_text_fails_early(self):
        render = prompt_namespace()["vsibench_doc_to_text"]
        doc = {"question": "Count?", "answer_type": "numeric"}
        with patch.dict(os.environ, {}, clear=True):
            self.assertNotIn("expert", render(doc, task_kwargs()["default"]))
            os.environ["VSI_ROLE_PROMPT"] = "true"
            with self.assertRaisesRegex(ValueError, "no role_prompt text"):
                render(doc)

    def test_actual_cli_parser_defaults_false_and_rejects_invalid_values(self):
        tree = ast.parse((ROOT / "lmms_eval/__main__.py").read_text(encoding="utf-8"))
        names = {"_bool_arg_type", "_int_or_none_list_arg_type", "check_argument_types", "parse_eval_args"}
        namespace = dict(argparse=argparse, os=os, partial=partial, logging=logging)
        exec(compile(ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[]), "__main__.py", "exec"), namespace)
        with patch.object(sys, "argv", ["lmms-eval"]):
            self.assertIs(namespace["parse_eval_args"]().role_prompt, False)
        for value, expected in (("true", True), ("false", False)):
            with patch.object(sys, "argv", ["lmms-eval", "--role_prompt", value]):
                self.assertIs(namespace["parse_eval_args"]().role_prompt, expected)
        with self.assertRaises(argparse.ArgumentTypeError):
            namespace["_bool_arg_type"]("expert")

    def test_launcher_passes_switch_and_resets_inherited_role_setting(self):
        git_bash = Path("C:/Program Files/Git/bin/bash.exe")
        bash = str(git_bash) if git_bash.exists() else shutil.which("bash")
        if not bash:
            self.skipTest("Bash is unavailable.")
        command = 'accelerate() { printf "MOCK_ROLE %s %s\\n" "$VSI_ROLE_PROMPT" "$*"; }; export -f accelerate; bash "$1" "${@:2}"'
        for options, expected in (([], "false"), (["--role_prompt", "true"], "true"), (["--role_prompt", "false"], "false")):
            result = subprocess.run(
                [bash, "-c", command, "role-test", (ROOT / "evaluate_all_in_one.sh").as_posix(), "--model", "qwen3vl_8b", "--cuda_visible_devices", "0", "--num_processes", "1", "--limit", "2", *options],
                cwd=ROOT,
                env=dict(os.environ, VSI_LLM_EXTRACTOR_API_KEY="local-protocol-test", VSI_ROLE_PROMPT="true"),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            launch = next(line for line in result.stdout.splitlines() if line.startswith("MOCK_ROLE"))
            self.assertTrue(launch.startswith(f"MOCK_ROLE {expected} "))
            self.assertIn(f"--role_prompt {expected}", launch)


class ComparisonTests(unittest.TestCase):
    def rows(self, role=False):
        return {str(row["doc_id"]): row for row in matrix.build_question_rows(sample(role), ROOT / "samples.json")}

    def test_metadata_is_boolean_and_legacy_records_default_false(self):
        self.assertIs(self.rows(True)["q0"]["role_prompt"], True)
        legacy = sample()
        del legacy["args"]["role_prompt"]
        self.assertIs(matrix.build_question_rows(legacy, ROOT / "old.json")[0]["role_prompt"], False)
        self.assertIs(matrix._normalize_row({})["role_prompt"], False)
        result = {"config": {"model": "qwen3vl", "role_prompt": "false"}, "results": {"vsibench": {"overall": 25}}}
        self.assertIs(dashboard.build_run_record(result, ROOT / "results.json")["role_prompt"], False)
        result["config"]["role_prompt"] = True
        self.assertIs(dashboard.build_run_record(result, ROOT / "results.json")["role_prompt"], True)

    def test_macro_average_numeric_partial_credit_and_paired_confidence_interval(self):
        left, right = self.rows(), self.rows(True)
        right["q0"].update(score=100, restricted_prediction="A")
        right["q2"].update(score=75, restricted_prediction="2.0")
        pairs = compare.pair_rows(left, right)
        summary = compare.summarize(pairs, 300, 42)
        self.assertEqual(summary["metrics"]["overall"]["baseline"], 50)
        self.assertEqual(summary["metrics"]["overall"]["expert"], 87.5)
        self.assertEqual(summary["metrics"]["overall"]["delta"], 37.5)
        self.assertEqual(summary["changes"], {"improved": 2, "unchanged": 1})
        self.assertEqual(summary["bootstrap"]["unit"], "media")
        self.assertIsNotNone(summary["metrics"]["overall"]["ci95"])
        self.assertEqual(summary, compare.summarize(pairs, 300, 42))
        identical = compare.summarize(compare.pair_rows(left, left), 300)
        self.assertEqual(identical["metrics"]["overall"]["ci95"], [0, 0])

    def test_mismatched_questions_media_settings_and_duplicate_ids_are_rejected(self):
        for field in ("question", "options", "ground_truth", "media_path"):
            right = self.rows(True)
            right["q0"][field] = "changed"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                compare.pair_rows(self.rows(), right)
        right = self.rows(True)
        del right["q0"]
        with self.assertRaisesRegex(ValueError, "Question sets differ"):
            compare.pair_rows(self.rows(), right)
        expert = sample(True)
        expert["args"]["model_args"] = "max_frames_num=32"
        with self.assertRaisesRegex(ValueError, "model_args"):
            compare.validate_controls(sample(), expert)
        baseline, expert = sample(), sample(True)
        baseline["model_configs"] = {"doc_to_text": "<function vsibench_doc_to_text at 0x123>", "generation_kwargs": {"temperature": 0}}
        expert["model_configs"] = {"doc_to_text": "<function vsibench_doc_to_text at 0x456>", "generation_kwargs": {"temperature": 0}, "role_prompt": "Expert sentence"}
        compare.validate_controls(baseline, expert)
        expert["model_configs"]["generation_kwargs"]["temperature"] = 1
        with self.assertRaisesRegex(ValueError, "Task configurations"):
            compare.validate_controls(baseline, expert)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.json"
            data = sample(True)
            data["logs"].append(copy.deepcopy(data["logs"][0]))
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                compare.load_run(path, True)

    def test_outputs_escape_question_html_and_keep_negative_scores_numeric(self):
        left, right = self.rows(), self.rows(True)
        for rows in (left, right):
            rows["q0"]["question"] = '<script>alert("x")</script>'
        right["q1"]["score"] = 0
        pairs = compare.pair_rows(left, right)
        summary = compare.summarize(pairs, 0)
        summary.update(baseline_path="left.json", expert_path="right.json")
        with tempfile.TemporaryDirectory() as directory:
            paths = compare.write_outputs(pairs, summary, Path(directory) / "compare")
            page = Path(paths["html"]).read_text(encoding="utf-8")
            self.assertNotIn("<script>alert", page)
            self.assertIn("&lt;script&gt;", page)
            self.assertEqual(json.loads(Path(paths["json"]).read_text(encoding="utf-8"))["question_count"], 3)
        self.assertEqual(compare.csv_value(-100.0), -100.0)
        self.assertTrue(compare.csv_value('=HYPERLINK("bad")').startswith("'"))


if __name__ == "__main__":
    unittest.main()
