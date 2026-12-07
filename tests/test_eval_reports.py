"""Verify that evaluation output files are independent of report generation."""

import argparse
import ast
import hashlib
import io
import json
import logging
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Union
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import update_eval_dashboard as dashboard
from tools import update_eval_question_matrix as matrix
from tools.score_vsibench_subset import resolve_result_files, score_result_file


class EvaluationReportTests(unittest.TestCase):
    def test_reports_are_opt_in(self):
        for report_args, expected in (([], False), (["--generate_reports", "false"], False), (["--generate_reports", "true"], True)):
            with self.subTest(report_args=report_args), tempfile.TemporaryDirectory() as directory:
                # Pass --log_samples only on the default path, as the shell launcher does.
                sample_args = [] if expected else ["--log_samples"]
                with patch.object(sys, "argv", ["lmms-eval", "--model", "qwen3vl", "--tasks", "colovsi_bench", "--output_path", directory, *sample_args, *report_args]):
                    cli = self.load_cli()
                    args = cli["parse_eval_args"]()

                report_dir = Path(directory) / "reports"
                dashboard_data = report_dir / "dashboard.json"
                dashboard_html = report_dir / "dashboard.html"
                matrix_data = report_dir / "matrix.json"
                matrix_html = report_dir / "matrix.html"
                messages = io.StringIO()
                with patch.dict(os.environ, {"HF_TOKEN": "", "LMMS_EVAL_PLUGINS": ""}), redirect_stderr(messages):
                    with patch.multiple(dashboard, DEFAULT_DATA_PATH=dashboard_data, DEFAULT_HTML_PATH=dashboard_html, DEFAULT_BASELINE_CACHE_PATH=report_dir / "baselines.json"):
                        with patch.multiple(matrix, DEFAULT_DATA_PATH=matrix_data, DEFAULT_HTML_PATH=matrix_html):
                            cli["cli_evaluate_single"](args)

                results_path = args.output_path / "results.json"
                samples_path = args.output_path / "colovsi_bench.json"
                self.assertEqual(json.loads(results_path.read_text(encoding="utf-8"))["results"]["colovsi_bench"]["overall"], 100)
                self.assertEqual(json.loads(samples_path.read_text(encoding="utf-8"))["logs"], [{"doc_id": 0}])
                for report in (dashboard_data, dashboard_html, matrix_data, matrix_html):
                    self.assertEqual(report.is_file(), expected, report.name)
                self.assertEqual("--baseline_excel" in messages.getvalue(), expected)
                if expected:
                    self.assertIn("<title>ColoVSI-Bench Evaluation Dashboard</title>", dashboard_html.read_text(encoding="utf-8"))
                    self.assertIn("<title>ColoVSI-Bench · 题目分析</title>", matrix_html.read_text(encoding="utf-8"))

    def test_invalid_baseline_excel_reports_hint_and_uses_cached_baselines(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache_path = root / "baselines.json"
            baselines = {"items": {"object_rel_direction_accuracy": [{"label": "random", "value": 25}]}}
            cache_path.write_text(json.dumps(baselines), encoding="utf-8")
            data_path = root / "dashboard.json"
            html_path = root / "dashboard.html"
            for bad_path in (root, root / "missing.xlsx"):
                with self.subTest(bad_path=bad_path), redirect_stderr(io.StringIO()) as messages:
                    dashboard.refresh_dashboard(data_path, html_path, bad_path, cache_path)
                    self.assertIn("--baseline_excel", messages.getvalue())
                    self.assertEqual(json.loads(data_path.read_text(encoding="utf-8"))["baselines"], baselines)
                    self.assertTrue(html_path.is_file())

    def test_subset_statistics_use_new_logs_by_default_and_accept_explicit_legacy_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            score = {"question_id": "1", "question": "Which side?", "options": ["A. left", "B. right"], "ground_truth": "A", "prediction": "A", "question_type": "object_rel_direction", "accuracy": 1}
            current = root / "20261207/colovsi_bench/run/colovsi_bench.json"
            historical = root / "20261207/vsibench/run/vsibench.json"
            for path, metric in ((current, "colovsi_bench_score"), (historical, "vsibench_score")):
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"logs": [{metric: score}]}), encoding="utf-8")
                self.assertEqual(score_result_file(path, ["1"])[0]["overall"], 100)
            self.assertEqual(resolve_result_files(None, root, None), [current])
            self.assertEqual(resolve_result_files(None, root, ["20261207"]), [current])
            self.assertEqual(resolve_result_files(None, root, ["20261206"]), [])
            self.assertEqual(resolve_result_files([str(historical)], root, ["20261207"]), [historical])

    @staticmethod
    def load_cli():
        tree = ast.parse((ROOT / "lmms_eval/__main__.py").read_text(encoding="utf-8"))
        names = {"_bool_arg_type", "_int_or_none_list_arg_type", "check_argument_types", "parse_eval_args", "cli_evaluate_single"}
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        evaluation = {"results": {"colovsi_bench": {"overall": 100}}, "configs": {"colovsi_bench": {}}, "samples": {"colovsi_bench": [{"doc_id": 0}]}}
        namespace = dict(
            argparse=argparse,
            hashlib=hashlib,
            json=json,
            logging=logging,
            os=os,
            partial=partial,
            Path=Path,
            Union=Union,
            _handle_non_serializable=str,
            eval_logger=logging.getLogger(__name__),
            evaluator=SimpleNamespace(simple_evaluate=Mock(return_value=evaluation)),
            EvaluationTracker=Mock(),
            TaskManager=Mock(return_value=SimpleNamespace(match_tasks=lambda tasks: tasks)),
            request_caching_arg_to_dict=Mock(return_value={}),
            simple_parse_args_string=Mock(return_value={}),
            utils=SimpleNamespace(get_datetime_str=Mock(return_value="20261207")),
        )
        exec(compile(ast.Module(body=functions, type_ignores=[]), "__main__.py", "exec"), namespace)
        return namespace
