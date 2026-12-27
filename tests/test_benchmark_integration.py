"""离线验证工具选择、预热、接受率回退和最终文件之间的完整链路。"""

import csv
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

from bench_core import benchmark, config, runner
from bench_core.bench_tools import VLLM_BENCH_DIRECT_SCRIPT, BenchRuntime, build_bench_command
from bench_core.metrics import parse_prometheus_text


def bench_output(cmd, accept_line="Accept length: 2.74"):
    count = int(cmd[cmd.index('--num-prompts') + 1])
    concurrency = int(cmd[cmd.index('--max-concurrency') + 1])
    return f"""Total input tokens: 999999
============ Serving Benchmark Result ============
Successful requests: {count}
Benchmark duration (s): 10
Total input tokens: {count * 16}
Total generated tokens (retokenized): 1
Total generated tokens: {count * 8}
Request throughput (req/s): 0.4
Peak output token throughput (tok/s): 999
Output token throughput (tok/s): 15.76
Total token throughput (tok/s): 2032.92
Mean E2E Latency (ms): 500
Mean TTFT (ms): {concurrency * 10}
Median TTFT (ms): 10
P99 TTFT (ms): 20
Mean TPOT (ms): 4
Median TPOT (ms): 4
P99 TPOT (ms): 5
Mean ITL (ms): 4
Median ITL (ms): 4
P99 ITL (ms): 5
{accept_line}
"""


class BenchmarkIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for target, value in (
            ('os.getcwd', lambda: str(self.root)),
            ('bench_core.benchmark.PERF_LOG_DIR', str(self.root / 'bench' / 'perf_log')),
            ('bench_core.benchmark._bench_runtime', None),
            ('bench_core.benchmark.flush_sglang_cache', unittest.mock.Mock()),
            ('bench_core.benchmark.ENABLE_DOUBLE_RUN', True),
            ('bench_core.runner.ENABLE_DOUBLE_RUN', True),
            ('bench_core.benchmark.POST_TEST_SLEEP', 0),
            ('bench_core.csv_io.SCRIPT_START_STAMP', 'offline'),
            ('bench_core.runner.SCRIPT_START_STAMP', 'offline'),
        ):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        benchmark.reset_bench_error_counter()

    def read_csv(self, path):
        with path.open(newline='', encoding='utf-8') as stream:
            return list(csv.DictReader(stream))

    def formal(self, runtime, log, snapshots=(None, None)):
        benchmark.initialize_bench_runtime(runtime)
        with patch.object(benchmark, '_run_subprocess', return_value=log), \
             patch.object(benchmark, '_scrape_metrics_snapshot', side_effect=snapshots), \
             patch.object(benchmark, '_start_spec_rate_sampler', return_value={}), \
             patch.object(benchmark, '_stop_spec_rate_sampler', return_value=[]):
            return benchmark._formal_test_with_scrape(
                ['python', '-m', 'sglang.bench_serving'], 16, 8, 1, 2, 'random',
                'result.csv', 'sweep.csv', 3000, 100, '',
            )

    def test_flush_once_before_multiple_warmups_and_retry(self):
        benchmark.initialize_bench_runtime(BenchRuntime("sglang", "sglang", "auto"))
        events = []
        benchmark.flush_sglang_cache.side_effect = lambda: events.append("flush")

        def warmup(*args, **kwargs):
            self.assertTrue(kwargs["is_warmup"])
            self.assertNotIn("--flush-cache", args[0])
            events.append("warm")
            return 1, 1, {}

        def formal(*args, **kwargs):
            self.assertNotIn("--flush-cache", args[0])
            events.append("formal")
            return (-1, -1, {}) if events.count("formal") == 1 else (1, 1, {})

        with patch.object(benchmark, "_execute_test", side_effect=warmup), \
             patch.object(benchmark, "_formal_test_with_scrape", side_effect=formal), \
             self.assertLogs(level="WARNING"):
            benchmark.run_benchmark_with_retry_and_metrics(
                16, 8, 1, 3000, 100, "result.csv", "sweep.csv", "random", 3, 0.5, 1,
                warmup_rounds=2, retries=2)
        self.assertEqual(events, ["flush", "warm", "warm", "formal", "warm", "warm", "formal"])

    def test_skip_flush_without_warmup_or_confirmed_sglang_pair(self):
        confirmed = BenchRuntime("sglang", "sglang", server_info={"internal_states": []})
        for runtime, enabled, double, rounds in [
            (confirmed, False, True, 1), (confirmed, True, False, 1), (confirmed, True, True, 0),
            (BenchRuntime("vllm", "sglang"), True, True, 1),
            (BenchRuntime("sglang", "vllm"), True, True, 1),
            (BenchRuntime("sglang", "sglang"), True, True, 1),
        ]:
            with self.subTest(runtime=runtime, rounds=rounds), \
                 patch.object(config, "SGLANG_FLUSH_CACHE_BEFORE_CASE", enabled), \
                 patch.object(benchmark, "ENABLE_DOUBLE_RUN", double), \
                 patch.object(benchmark, "_bench_runtime", runtime), patch.object(benchmark.logging, "warning"):
                self.assertTrue(benchmark._prepare_point_cache(rounds, 16, 8, 1, "random", 0.5))
                benchmark.flush_sglang_cache.assert_not_called()

    def test_failed_flush_skips_point_without_retry(self):
        benchmark.initialize_bench_runtime(BenchRuntime("sglang", "sglang", server_info={"internal_states": []}))
        benchmark.flush_sglang_cache.side_effect = TimeoutError("timed out")
        with patch.object(benchmark, "_run_subprocess") as run, self.assertLogs(level="ERROR"):
            result = benchmark.run_benchmark_with_retry_and_metrics(
                16, 8, 1, 3000, 100, "result.csv", "sweep.csv", "prefix_repetition", 3, 0.5, 1,
                warmup_rounds=2, retries=3)
        self.assertEqual(result, (-1, -1, {}))
        benchmark.flush_sglang_cache.assert_called_once_with()
        run.assert_not_called()

    def test_ordered_groups_follow_concurrency_in_warmup_and_exports(self):
        case = dict(input_len=2048, output_len=1024, concurrency=[1, 8],
                    datasets=["prefix_repetition"], pc_ratio=0.5)
        runtime = BenchRuntime("sglang", "sglang")
        with patch.object(runner, "IO", [case]), \
             patch.object(benchmark, "resolve_bench_runtime", return_value=runtime), \
             patch.object(benchmark, "_scrape_metrics_snapshot", return_value=None), \
             patch.object(benchmark, "_run_subprocess", side_effect=bench_output) as run:
            runner.run_test_cases()
        self.assertEqual(run.call_count, 4)
        for i, (call, n) in enumerate(zip(run.call_args_list, (1, 1, 8, 8))):
            cmd = call.args[0]
            self.assertEqual(cmd[cmd.index("--seed")+1], "42")
            self.assertEqual(cmd[cmd.index("--gsp-system-prompt-len")+1], "1024")
            self.assertEqual(cmd[cmd.index("--gsp-question-len")+1], "1" if i % 2 == 0 else "1024")
            self.assertEqual(cmd[cmd.index("--gsp-output-len")+1], "16" if i % 2 == 0 else "1024")
            for flag in ("--cache-report", "--gsp-ordered", "--tokenize-prompt"):
                self.assertIn(flag, cmd)
            for flag, expected in (("--gsp-num-groups", n), ("--gsp-prompts-per-group", 3),
                                   ("--max-concurrency", n), ("--num-prompts", 3*n)):
                self.assertEqual(cmd[cmd.index(flag)+1], str(expected))
        for pattern in ("point_metrics-*.csv", "import_all_perf.csv", "summary_*.csv", "best_metrics_*.csv"):
            rows = self.read_csv(next(self.root.rglob(pattern)))
            self.assertEqual([r["num_prefixes"] for r in rows], ["1", "8"] if len(rows)==2 else ["8"])

    def test_native_cache_report_precedes_request_counts(self):
        cmd = ["--num-prompts", "12", "--max-concurrency", "4"]
        for hits, expected in [(6400, 52.08), (0, 0.0)]:
            log = bench_output(cmd) + f"""----------------Cache Hit Details-----------------
Total prompt tokens:                     12288
Total cached tokens:                     {hits}
Cache hit rate:                          {expected:.1f}%
Bench cache tokens: 3072/12288 requests=12
"""
            _, _, m = self.formal(BenchRuntime("sglang", "sglang"), log)
            self.assertEqual(m["prefix_cache_hit_rate"], expected)
            self.assertEqual(m["cache_rate_source"], "cache_report")

    def test_unsupported_cache_report_falls_back_once(self):
        runtime = benchmark.initialize_bench_runtime(BenchRuntime("sglang", "sglang"))
        args = (runtime, 1024, 128, 4, "prefix_repetition", 8, 0.5, "concurrency")
        cmd = build_bench_command(*args)
        error = subprocess.CalledProcessError(2, cmd, output="error: unrecognized arguments: --cache-report")
        with patch.object(benchmark, "_run_subprocess", side_effect=[error, "ok"]), self.assertLogs(level="WARNING"):
            output, actual = benchmark._run_bench_command_with_fallback(cmd)
        self.assertEqual(output, "ok")
        self.assertEqual(actual, [arg for arg in cmd if arg != "--cache-report"])
        self.assertEqual(build_bench_command(*args), actual)

    def test_mtp_auto_detects_nested_server_args_and_collects_tokens(self):
        for algorithm in ("EAGLE", "NEXTN", "MTP"):
            args = {"speculative_algorithm": algorithm, "speculative_num_draft_tokens": 6,
                    "speculative_num_steps": 5, "speculative_eagle_topk": 1}
            with self.subTest(algorithm=algorithm), patch.object(config, "BENCH_TOOL", "sglang"), \
                 patch("bench_core.bench_tools._request_json", return_value={"server_args": args}):
                runtime = benchmark.initialize_bench_runtime()
                cmd = build_bench_command(runtime, 16, 8, 1, "random", 2, 0, 1)
                self.assertTrue(cmd[1].endswith("sglang_report.py"))
                log = bench_output(cmd, "Accept length: 3")
                _, _, m = self.formal(runtime, log)
                self.assertEqual(m["spec_decode_accept_rate"], 40)
                _, _, m = self.formal(runtime, log + "Bench spec tokens: 7/10 requests=2\n")
                self.assertEqual(m["spec_decode_accept_rate"], 70)
                self.assertEqual(m["spec_rate_source"], "request_tokens")

    def test_dspark_native_subprocess_uses_weighted_final_counts(self):
        runtime = BenchRuntime("sglang", "sglang", server_info={
            "speculative_algorithm": "DSPARK", "speculative_num_draft_tokens": 6,
        })
        with patch.object(config, "SGLANG_BENCH_MODULE", "fake_native"), \
             patch.object(config, "SGLANG_PYTHON", sys.executable):
            cmd = build_bench_command(runtime, 16, 8, 1, "random", 2, 0, 1)
        frames = [
            {"meta_info": {"id": rid, "finish_reason": reason,
                           "spec_accept_token_num": hits, "spec_draft_token_num": drafts,
                           "cached_tokens": cached, "prompt_tokens": 16}}
            for rid, reason, hits, drafts, cached in [
                ("x", None, 5, 5, 16), ("x", "stop", 0, 5, 0),
                ("x", "stop", 0, 5, 0), ("y", {"type": "length"}, 10, 15, 8),
            ]
        ]
        # SGLang 0.5.23 使用新字段,旧版使用 spec_*_token_num。
        meta = frames[-1]["meta_info"]
        meta["spec_num_correct_drafts"] = meta.pop("spec_accept_token_num")
        meta["spec_num_proposed_drafts"] = meta.pop("spec_draft_token_num")
        (self.root / "fake_native.py").write_text(
            "import json\n" + "".join(f"json.loads({json.dumps(f)!r})\n" for f in frames)
            + f"print({bench_output(cmd)!r})\n"
        )
        log = subprocess.check_output(cmd, cwd=self.root, text=True)
        _, _, metrics = self.formal(runtime, log)
        self.assertEqual(metrics["spec_decode_accept_rate"], 50)
        self.assertEqual(metrics["spec_rate_source"], "request_tokens")
        self.assertEqual(metrics["prefix_cache_hit_rate"], 25)

    def test_dspark_partial_metadata_falls_back_to_explicit_width(self):
        runtime = BenchRuntime("sglang", "sglang", server_info={
            "server_args": {"speculative_algorithm": "DSpark", "speculative_num_draft_tokens": 6},
        })
        cmd = ["--num-prompts", "2", "--max-concurrency", "1"]
        log = bench_output(cmd, "Accept length: 3.5") + "Bench spec tokens: 1/5 requests=1\n"
        _, _, metrics = self.formal(runtime, log)
        self.assertEqual(metrics["spec_decode_accept_rate"], 50)
        self.assertEqual(metrics["spec_rate_source"], "dspark_length_estimate")

    def test_pc_ratio_list_separates_results_without_repeating_random(self):
        case = dict(input_len=1024, output_len=1024, concurrency=[1], warmup_rounds=0,
                    datasets=["random", "prefix_repetition"], num_prefixes=1, pc_ratio=[0.5, 0.9, 0.5])
        with patch.object(runner, "IO", [case]), \
             patch.object(benchmark, "resolve_bench_runtime", return_value=BenchRuntime("sglang", "sglang")), \
             patch.object(benchmark, "_scrape_metrics_snapshot", return_value=None), \
             patch.object(benchmark, "_run_subprocess", side_effect=bench_output) as run:
            runner.run_test_cases()
        self.assertEqual(run.call_count, 3)
        rows = self.read_csv(self.root / "bench" / "import_all_perf.csv")
        self.assertEqual([row["pc_ratio"] for row in rows], ["", "0.5", "0.9"])
        for ratio in ("0.5", "0.9"):
            self.assertTrue(list(self.root.rglob(f"context_1024x1024_pc{ratio}_np1")))

    def test_dataset_prompt_ratios_and_case_override(self):
        for datasets in (["random", "prefix_repetition"], ["random-ids", "generated-shared-prefix"]):
            case = dict(input_len=1024, output_len=1024, concurrency=[8], datasets=datasets, pc_ratio=0.5)
            for override, expected in ((None, [24, 24]), (4, [32, 32])):
                case["num_prompts_ratio"] = override
                counts = [config.compute_num_prompts(8, c["num_prompts_ratio"])
                          for c in config.expand_cases([case])]
                self.assertEqual(counts, expected)

    def test_default_prefix_ratios_and_scalar_override(self):
        case = dict(input_len=2048, output_len=1024, concurrency=[8], datasets=["prefix_repetition"])
        self.assertEqual([c["pc_ratio"] for c in config.expand_cases([case])], [0.5, 0.95])
        case["pc_ratio"] = 0.9
        self.assertEqual([c["pc_ratio"] for c in config.expand_cases([case])], [0.9])

    def test_invalid_pc_ratio_lists_fail_before_benchmark(self):
        for ratios in ([], [0.5, 1.1], [-1, 0.9]):
            with self.subTest(ratios=ratios), self.assertRaisesRegex(ValueError, "pc_ratio"):
                list(config.expand_cases([{"pc_ratio": ratios}]))

    def test_sglang_run_warmup_is_excluded_and_all_exports_agree(self):
        runtime = BenchRuntime('sglang', 'sglang', 'auto', {
            'speculative_algorithm': 'EAGLE', 'speculative_num_draft_tokens': 4,
        })
        cases = [{
            'input_len': 16, 'output_len': 8, 'concurrency': [1, 2, 2],
            'num_prompts_ratio': 2, 'datasets': ['random', 'generated-shared-prefix'],
            'warmup_rounds': 1, 'pc_ratio': 0.9,
        }]
        commands = []

        def execute(cmd):
            commands.append(cmd)
            # 每点首轮预热故意用100%,正式轮才是58%。
            length = '4.00' if len(commands) % 2 else '2.74'
            return bench_output(cmd, f'Accept length: {length}')

        with patch.object(runner, 'IO', cases), \
             patch.object(benchmark, 'resolve_bench_runtime', return_value=runtime) as resolve, \
             patch.object(benchmark, '_scrape_metrics_snapshot', return_value=None), \
             patch.object(benchmark, '_run_subprocess', side_effect=execute):
            runner.run_test_cases()
        resolve.assert_called_once_with()
        self.assertEqual(benchmark.flush_sglang_cache.call_count, 4)
        self.assertEqual(len(commands), 8)  # 2数据集 × 2并发点 × 预热/正式
        for cmd in commands:
            self.assertEqual(cmd[cmd.index('--warmup-requests') + 1], '0')
        rows = self.read_csv(self.root / 'bench' / 'import_all_perf.csv')
        self.assertEqual(len(rows), 4)
        self.assertEqual({r['actual_dataset'] for r in rows},
                         {'random-ids', 'generated-shared-prefix'})
        for row in rows:
            self.assertNotIn(None, row)
            self.assertEqual(row['spec_decode_accept_rate'], '58.0')
            self.assertEqual(row['spec_accept_length'], '2.74')
            self.assertEqual(row['spec_rate_source'], 'bench_accept_length')
            self.assertEqual(row['bench_tool'], 'sglang')
            self.assertEqual(row['mean_e2el'], '500.0')
            self.assertEqual(row['output_token_throughput'], '15.76')
        summary = self.read_csv(self.root / 'bench' / 'log' / 'offline' / 'summary_offline.csv')
        best = self.read_csv(self.root / 'bench' / 'best_metrics_offline.csv')
        self.assertEqual(len(summary), 2)
        self.assertEqual([r['best_concurrency'] for r in summary], ['2', '2'])
        self.assertEqual([r['concurrency'] for r in best], ['2', '2'])
        for path in self.root.rglob('*.csv'):
            self.assertTrue(all(None not in row for row in self.read_csv(path)), path)
        logs = list((self.root / 'bench' / 'perf_log').rglob('*.log'))
        self.assertEqual(len(logs), 4)
        for log in logs:
            self.assertTrue(log.parent.name.endswith('_sglang'))
            text = log.read_text()
            self.assertIn('spec_decode_accept_rate: 58.0', text)
            self.assertIn('spec_rate_source: bench_accept_length', text)
            self.assertIn('Command:', text)
            self.assertNotIn('_raw_output', text)

    def test_log_length_works_without_info_or_metrics(self):
        # 复现手动SGLang、信息接口不开放、metrics关闭时的配置兜底。
        with patch.object(config, 'BENCH_TOOL', 'sglang'), \
             patch.object(config, 'AUTO_SELECT_BENCH', False), \
             patch('bench_core.bench_tools._request_text', return_value=None):
            runtime = benchmark.initialize_bench_runtime()
        cmd = ['--num-prompts', '2', '--max-concurrency', '1']
        _, _, metrics = self.formal(runtime, bench_output(cmd))
        self.assertEqual(metrics['spec_decode_accept_rate'], '')
        with patch.object(config, 'SGLANG_SPECULATIVE_NUM_DRAFT_TOKENS', 4):
            _, _, metrics = self.formal(runtime, bench_output(cmd))
        self.assertEqual(metrics['spec_decode_accept_rate'], 58.0)
        self.assertEqual(metrics['spec_rate_source'], 'bench_accept_length')

    def test_missing_log_acceptance_falls_back_to_metrics_and_is_saved(self):
        before = parse_prometheus_text('sglang:spec_accept_rate{dp_rank="0"} 0.8')
        after = parse_prometheus_text('sglang:spec_accept_rate{dp_rank="0"} 0.93')
        cmd = ['--num-prompts', '2', '--max-concurrency', '1']
        _, _, metrics = self.formal(
            BenchRuntime('sglang', 'sglang'), bench_output(cmd, ''), (before, after),
        )
        self.assertEqual(metrics['spec_decode_accept_rate'], 93.0)
        self.assertEqual(metrics['spec_rate_source'], 'metrics')
        log = next(self.root.rglob('*.log')).read_text()
        self.assertIn('spec_decode_accept_rate: 93.0', log)
        self.assertIn('spec_rate_source: metrics', log)

    def test_log_zero_percent_beats_metrics(self):
        before = parse_prometheus_text('sglang:spec_accept_rate 0.8')
        after = parse_prometheus_text('sglang:spec_accept_rate 0.99')
        cmd = ['--num-prompts', '2', '--max-concurrency', '1']
        _, _, metrics = self.formal(
            BenchRuntime('vllm', 'sglang'), bench_output(cmd, 'Acceptance rate (%): 0'),
            (before, after),
        )
        self.assertEqual(metrics['spec_decode_accept_rate'], 0.0)
        self.assertEqual(metrics['spec_rate_source'], 'bench_acceptance_rate')
        self.assertFalse(next(self.root.rglob('*.log')).parent.name.endswith('_sglang'))

    def test_log_length_beats_metrics(self):
        before = parse_prometheus_text('sglang:spec_accept_rate 0.8')
        after = parse_prometheus_text('sglang:spec_accept_rate 0.99')
        cmd = ['--num-prompts', '2', '--max-concurrency', '1']
        _, _, metrics = self.formal(
            BenchRuntime('sglang', 'sglang', server_info={
                'speculative_algorithm': 'EAGLE', 'speculative_num_draft_tokens': 4,
            }), bench_output(cmd), (before, after),
        )
        self.assertEqual(metrics['spec_decode_accept_rate'], 58.0)
        self.assertEqual(metrics['spec_rate_source'], 'bench_accept_length')

    def test_default_vllm_run_without_warmup_preserves_unmet_points(self):
        cases = [{
            'input_len': 16, 'output_len': 8, 'concurrency': [1],
            'datasets': ['random'], 'ttft_max': 1,
        }]
        with patch.object(runner, 'IO', cases), \
             patch.object(benchmark, 'ENABLE_DOUBLE_RUN', False), \
             patch.object(benchmark, 'ENABLE_METRICS_SCRAPE', False), \
             patch.object(benchmark, 'resolve_bench_runtime', return_value=BenchRuntime('vllm')), \
             patch.object(benchmark, '_run_subprocess',
                          side_effect=lambda cmd: bench_output(cmd, 'Acceptance rate (%): 67.64')) as run, \
             self.assertLogs(level='WARNING'):
            runner.run_test_cases()
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0][:3], ['vllm', 'bench', 'serve'])
        rows = self.read_csv(self.root / 'bench' / 'import_all_perf.csv')
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['spec_decode_accept_rate'], '67.64')
        self.assertEqual(rows[0]['actual_dataset'], 'random')
        summary = self.read_csv(self.root / 'bench' / 'log' / 'offline' / 'summary_offline.csv')
        self.assertEqual(summary[0]['best_concurrency'], '0')
        self.assertEqual(summary[0]['points_total'], '1')
        self.assertEqual(summary[0]['points_passed'], '0')
        self.assertEqual(summary[0]['bench_tool'], 'vllm')
        self.assertTrue(list(self.root.rglob('vllm_bench_result-*.csv')))
        self.assertFalse(next(self.root.rglob('*.log')).parent.name.endswith('_sglang'))

    def test_both_sources_unavailable_are_blank(self):
        cmd = ['--num-prompts', '2', '--max-concurrency', '1']
        _, _, metrics = self.formal(BenchRuntime('vllm'), bench_output(cmd, ''))
        self.assertEqual(metrics['spec_decode_accept_rate'], '')
        self.assertEqual(metrics['spec_rate_source'], '')
        self.assertEqual(metrics['spec_accept_length'], '')

    def test_gsp_tokenize_prompt_warning_preserves_failure(self):
        runtime = benchmark.initialize_bench_runtime(BenchRuntime("sglang", "sglang"))
        cmd = build_bench_command(runtime, 1024, 128, 8, "prefix_repetition", 8, 0.9, 1)
        for output in (
            "bench_serving.py: error: unrecognized arguments: --tokenize-prompt",
            '    assert not getattr(args, "tokenize_prompt", False)\nAssertionError',
            "    assert not tokenize_prompt\nAssertionError",
        ):
            error = subprocess.CalledProcessError(1, cmd, output=output)
            with self.subTest(output=output), patch.object(
                benchmark, "_run_subprocess", side_effect=error,
            ) as run, self.assertLogs(level="WARNING") as logs:
                with self.assertRaises(subprocess.CalledProcessError):
                    benchmark._run_bench_command_with_fallback(cmd)
                run.assert_called_once_with(cmd)
                self.assertIn("不支持在 generated-shared-prefix 数据集使用 --tokenize-prompt", logs.output[0])

    def test_gsp_other_cli_errors_do_not_trigger_warning(self):
        runtime = benchmark.initialize_bench_runtime(BenchRuntime("sglang", "sglang"))
        cmd = build_bench_command(runtime, 1024, 128, 8, "prefix_repetition", 8, 0.9, 1)
        error = subprocess.CalledProcessError(
            2, cmd, output="usage: bench [--tokenize-prompt]\nerror: unrecognized arguments: --other",
        )
        with patch.object(benchmark, "_run_subprocess", side_effect=error), \
             patch.object(benchmark.logging, "warning") as warning:
            with self.assertRaises(subprocess.CalledProcessError):
                benchmark._run_bench_command_with_fallback(cmd)
            warning.assert_not_called()

    def test_invalid_dataset_fails_before_any_benchmark(self):
        with patch.object(runner, 'IO', [{
            'input_len': 16, 'output_len': 8, 'concurrency': [1], 'datasets': ['typo'],
        }]), patch.object(benchmark, 'resolve_bench_runtime', return_value=BenchRuntime('vllm')), \
             patch.object(benchmark, '_run_subprocess') as run:
            with self.assertRaisesRegex(ValueError, '数据集'):
                runner.run_test_cases()
            run.assert_not_called()

    def test_native_dataset_alias_keeps_prefix_fields_and_warmup_settings(self):
        self.assertEqual(config.dataset_prefix_fields('generated-shared-prefix', 0.1, 1), (0.1, 1))
        self.assertEqual(config.prefix_context_tag('generated-shared-prefix', 0.1, 1), '_pc0.1_np1')
        self.assertEqual(config.dataset_prefix_fields('random-ids', 0.1, 1), ('', ''))
        self.assertEqual(config.resolve_warmup_rounds({'prefix_repetition': 4},
                                                    'generated-shared-prefix'), 4)
        self.assertEqual(config.resolve_warmup_rounds({'random-ids': 0}, 'random'), 0)

    def test_vllm_cli_namespace_tool_import_error_falls_back_and_persists_across_run(self):
        cases = [{
            'input_len': 16, 'output_len': 8, 'concurrency': [1, 2],
            'num_prompts_ratio': 2, 'datasets': ['random'], 'warmup_rounds': 2,
        }]
        commands = []
        namespace_traceback = (
            "Traceback (most recent call last):\n"
            '  File "/usr/local/bin/vllm", line 5, in <module>\n'
            "    from vllm.entrypoints.cli.main import main\n"
            "ImportError: cannot import name 'NamespaceTool' from 'openai.types.responses' "
            "(/usr/local/lib/python3.10/dist-packages/openai/types/responses/__init__.py)\n"
        )

        def execute(cmd):
            commands.append(cmd)
            if cmd[:3] == ['vllm', 'bench', 'serve']:
                raise subprocess.CalledProcessError(1, cmd, output=namespace_traceback)
            return bench_output(cmd, 'Acceptance rate (%): 71.5')

        with patch.object(runner, 'IO', cases), \
             patch.object(config, 'VLLM_BENCH_MODE', 'auto'), \
             patch.object(config, 'VLLM_PYTHON', sys.executable), \
             patch.object(benchmark, 'ENABLE_METRICS_SCRAPE', False), \
             patch.object(benchmark, 'resolve_bench_runtime', return_value=BenchRuntime('vllm')), \
             patch.object(benchmark, '_run_subprocess', side_effect=execute), \
             self.assertLogs(level='WARNING') as captured:
            runner.run_test_cases()

        self.assertTrue(any('NamespaceTool' in msg and '回退直调' in msg for msg in captured.output))
        # 1 次失败的 CLI 启动 + 2 个并发点 × (2 轮预热 + 1 轮正式) = 7 次调用;后续不再试 CLI。
        self.assertEqual(len(commands), 7)
        self.assertEqual(commands[0][:3], ['vllm', 'bench', 'serve'])
        for cmd in commands[1:]:
            self.assertEqual(cmd[:3], [sys.executable, '-c', VLLM_BENCH_DIRECT_SCRIPT])
        self.assertEqual(commands[1][3:], commands[0][3:])
        self.assertEqual(benchmark.get_bench_runtime().vllm_launcher, 'direct')
        self.assertEqual(benchmark._bench_err_num, 0)

        rows = self.read_csv(self.root / 'bench' / 'import_all_perf.csv')
        self.assertEqual(len(rows), 2)
        self.assertEqual([r['concurrency'] for r in rows], ['1', '2'])
        logs = list((self.root / 'bench' / 'perf_log').rglob('*.log'))
        self.assertEqual(len(logs), 2)
        for log in logs:
            text = log.read_text(encoding='utf-8')
            self.assertIn('vllm.benchmarks.serve', text)
            self.assertNotIn('Command: vllm bench serve', text)
            self.assertNotIn('_executed_cmd', text)
            self.assertNotIn('_raw_output', text)

    def test_vllm_cli_fallback_during_formal_run_records_direct_command_in_perf_log(self):
        cases = [{
            'input_len': 16, 'output_len': 8, 'concurrency': [1],
            'datasets': ['random'],
        }]
        commands = []

        def execute(cmd):
            commands.append(cmd)
            if cmd[:3] == ['vllm', 'bench', 'serve']:
                raise subprocess.CalledProcessError(
                    1, cmd,
                    output="ImportError: cannot import name 'NamespaceTool' from 'openai.types.responses'\n",
                )
            return bench_output(cmd, '')

        with patch.object(runner, 'IO', cases), \
             patch.object(config, 'VLLM_BENCH_MODE', 'auto'), \
             patch.object(config, 'VLLM_PYTHON', sys.executable), \
             patch.object(benchmark, 'ENABLE_DOUBLE_RUN', False), \
             patch.object(benchmark, 'ENABLE_METRICS_SCRAPE', False), \
             patch.object(benchmark, 'resolve_bench_runtime', return_value=BenchRuntime('vllm')), \
             patch.object(benchmark, '_run_subprocess', side_effect=execute), \
             self.assertLogs(level='WARNING'):
            runner.run_test_cases()

        self.assertEqual(len(commands), 2)
        self.assertEqual(commands[0][:3], ['vllm', 'bench', 'serve'])
        self.assertEqual(commands[1][:3], [sys.executable, '-c', VLLM_BENCH_DIRECT_SCRIPT])
        log = next((self.root / 'bench' / 'perf_log').rglob('*.log')).read_text(encoding='utf-8')
        self.assertIn('Command:', log)
        self.assertIn('vllm.benchmarks.serve', log)
        self.assertNotIn('Command: vllm bench serve', log)
        self.assertNotIn('_executed_cmd', log)

    def test_vllm_bench_mode_cli_disables_fallback(self):
        cases = [{'input_len': 16, 'output_len': 8, 'concurrency': [1], 'datasets': ['random']}]
        commands = []

        def execute(cmd):
            commands.append(cmd)
            raise subprocess.CalledProcessError(
                1, cmd,
                output="ImportError: cannot import name 'NamespaceTool' from 'openai.types.responses'\n",
            )

        with patch.object(runner, 'IO', cases), \
             patch.object(config, 'VLLM_BENCH_MODE', 'cli'), \
             patch.object(benchmark, 'ENABLE_DOUBLE_RUN', False), \
             patch.object(benchmark, 'ENABLE_METRICS_SCRAPE', False), \
             patch.object(benchmark, 'RETRY_SLEEP', 0), \
             patch.object(benchmark, 'resolve_bench_runtime', return_value=BenchRuntime('vllm')), \
             patch.object(benchmark, '_run_subprocess', side_effect=execute), \
             self.assertLogs(level='WARNING'):
            runner.run_test_cases()

        self.assertEqual(len(commands), benchmark.MAX_RETRIES)
        self.assertTrue(all(cmd[:3] == ['vllm', 'bench', 'serve'] for cmd in commands))
        self.assertEqual(benchmark.get_bench_runtime().vllm_launcher, 'cli')

    def test_vllm_bench_mode_direct_skips_cli_from_start(self):
        cases = [{'input_len': 16, 'output_len': 8, 'concurrency': [1], 'datasets': ['random']}]
        commands = []

        def execute(cmd):
            commands.append(cmd)
            return bench_output(cmd, '')

        with patch.object(runner, 'IO', cases), \
             patch.object(config, 'BENCH_TOOL', 'vllm'), \
             patch.object(config, 'AUTO_SELECT_BENCH', False), \
             patch.object(config, 'VLLM_BENCH_MODE', 'direct'), \
             patch.object(config, 'VLLM_PYTHON', sys.executable), \
             patch.object(benchmark, 'ENABLE_DOUBLE_RUN', False), \
             patch.object(benchmark, 'ENABLE_METRICS_SCRAPE', False), \
             patch.object(benchmark, '_run_subprocess', side_effect=execute):
            runner.run_test_cases()

        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0][:3], [sys.executable, '-c', VLLM_BENCH_DIRECT_SCRIPT])

    def test_vllm_cli_fallback_failure_does_not_loop_and_counts_error(self):
        commands = []

        def execute(cmd):
            commands.append(cmd)
            if cmd[:3] == ['vllm', 'bench', 'serve']:
                raise FileNotFoundError(2, 'No such file or directory', 'vllm')
            raise subprocess.CalledProcessError(
                1, cmd, output="ModuleNotFoundError: No module named 'vllm'\n",
            )

        benchmark.initialize_bench_runtime(BenchRuntime('vllm'))
        with patch.object(config, 'VLLM_BENCH_MODE', 'auto'), \
             patch.object(config, 'VLLM_PYTHON', sys.executable), \
             patch.object(benchmark, 'ENABLE_DOUBLE_RUN', False), \
             patch.object(benchmark, 'ENABLE_METRICS_SCRAPE', False), \
             patch.object(benchmark, 'RETRY_SLEEP', 0), \
             patch.object(benchmark, '_run_subprocess', side_effect=execute), \
             self.assertLogs(level='WARNING'):
            ttft, tpot, metrics = benchmark.run_benchmark_with_retry_and_metrics(
                16, 8, 1, 3000, 100, 'result.csv', 'sweep.csv', 'random', 2, 0.9, 1,
                warmup_rounds=0, retries=2,
            )

        self.assertEqual((ttft, tpot, metrics), (-1, -1, {}))
        # 第 1 次尝试: CLI(缺失) -> 回退直调(失败); 第 2 次重试: 直接走直调(失败),不再重复调 CLI。
        self.assertEqual(len(commands), 3)
        self.assertEqual(commands[0][:3], ['vllm', 'bench', 'serve'])
        self.assertEqual(commands[1][:3], [sys.executable, '-c', VLLM_BENCH_DIRECT_SCRIPT])
        self.assertEqual(commands[2][:3], [sys.executable, '-c', VLLM_BENCH_DIRECT_SCRIPT])

    def test_real_subprocess_vllm_cli_import_error_falls_back_to_direct_module(self):
        """端到端真实子进程验证: 模拟海光镜像 vllm CLI NamespaceTool 导入报错并成功回退直调。"""
        bin_dir = self.root / 'fake_bin'
        site_dir = self.root / 'fake_site'
        cli_counter = self.root / 'cli_calls.txt'
        bin_dir.mkdir()
        (site_dir / 'vllm' / 'benchmarks').mkdir(parents=True)

        fake_vllm = bin_dir / 'vllm'
        fake_vllm.write_text(textwrap.dedent(f"""\
            #!{sys.executable}
            import pathlib, sys
            p = pathlib.Path({str(cli_counter)!r})
            p.write_text((p.read_text() if p.exists() else '') + '1\\n')
            sys.stderr.write(
                "Traceback (most recent call last):\\n"
                '  File "/usr/local/bin/vllm", line 5, in <module>\\n'
                "    from vllm.entrypoints.cli.main import main\\n"
                "ImportError: cannot import name 'NamespaceTool' from 'openai.types.responses' "
                "(/usr/local/lib/python3.10/dist-packages/openai/types/responses/__init__.py)\\n"
            )
            sys.exit(1)
        """), encoding='utf-8')
        fake_vllm.chmod(fake_vllm.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        (site_dir / 'vllm' / '__init__.py').write_text('', encoding='utf-8')
        (site_dir / 'vllm' / 'benchmarks' / '__init__.py').write_text('', encoding='utf-8')
        (site_dir / 'vllm' / 'benchmarks' / 'serve.py').write_text(textwrap.dedent("""\
            def add_cli_args(parser):
                parser.add_argument('--host', required=True)
                parser.add_argument('--port', type=int, required=True)
                parser.add_argument('--backend', required=True)
                parser.add_argument('--served-model-name', required=True)
                parser.add_argument('--model', required=True)
                parser.add_argument('--num-prompts', type=int, required=True)
                parser.add_argument('--max-concurrency', type=int, required=True)
                parser.add_argument('--temperature', type=float, default=0.0)
                parser.add_argument('--percentile-metrics', default='ttft,tpot,itl,e2el')
                parser.add_argument('--dataset-name', required=True)
                parser.add_argument('--random-input-len', type=int)
                parser.add_argument('--random-output-len', type=int)
                parser.add_argument('--ignore-eos', action='store_true')

            def main(args):
                print('============ Serving Benchmark Result ============')
                print(f'Successful requests: {args.num_prompts}')
                print('Benchmark duration (s): 1.5')
                print(f'Total input tokens: {args.num_prompts * args.random_input_len}')
                print(f'Total generated tokens: {args.num_prompts * args.random_output_len}')
                print('Request throughput (req/s): 2.0')
                print('Output token throughput (tok/s): 20.0')
                print('Total token throughput (tok/s): 60.0')
                print(f'Mean TTFT (ms): {args.max_concurrency * 12.0}')
                print('Median TTFT (ms): 12.0')
                print('P99 TTFT (ms): 15.0')
                print('Mean TPOT (ms): 5.0')
                print('Median TPOT (ms): 5.0')
                print('P99 TPOT (ms): 6.0')
                print('Mean ITL (ms): 5.0')
                print('Median ITL (ms): 5.0')
                print('P99 ITL (ms): 6.0')
                print('Mean E2EL (ms): 120.0')
        """), encoding='utf-8')

        cases = [{
            'input_len': 16, 'output_len': 8, 'concurrency': [1, 2],
            'num_prompts_ratio': 2, 'datasets': ['random'],
        }]
        env_patch = {
            'PATH': f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            'PYTHONPATH': f"{site_dir}{os.pathsep}{os.environ.get('PYTHONPATH', '')}".rstrip(os.pathsep),
        }
        with patch.dict(os.environ, env_patch), \
             patch.object(runner, 'IO', cases), \
             patch.object(config, 'BENCH_TOOL', 'vllm'), \
             patch.object(config, 'AUTO_SELECT_BENCH', False), \
             patch.object(config, 'VLLM_BENCH_MODE', 'auto'), \
             patch.object(config, 'VLLM_PYTHON', sys.executable), \
             patch.object(benchmark, 'ENABLE_DOUBLE_RUN', False), \
             patch.object(benchmark, 'ENABLE_METRICS_SCRAPE', False), \
             self.assertLogs(level='WARNING') as captured:
            runner.run_test_cases()

        self.assertTrue(any('NamespaceTool' in msg for msg in captured.output))
        # 损坏的 vllm CLI 只会被触发 1 次,第 2 个并发点直接走直调模块。
        self.assertEqual(len(cli_counter.read_text(encoding='utf-8').splitlines()), 1)
        rows = self.read_csv(self.root / 'bench' / 'import_all_perf.csv')
        self.assertEqual(len(rows), 2)
        self.assertEqual([r['concurrency'] for r in rows], ['1', '2'])
        self.assertEqual([r['mean_ttft'] for r in rows], ['12.0', '24.0'])
        self.assertEqual([r['mean_e2el'] for r in rows], ['120.0', '120.0'])


if __name__ == '__main__':
    unittest.main()
