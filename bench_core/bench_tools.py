"""压测工具选择、服务端只读识别与命令构造。"""

import http.client
import json
import logging
import math
import os
import re
import subprocess
import sys
import urllib.request
from dataclasses import dataclass, field

from . import config
from .network import open_service_url
from .metrics import MTP_ALGORITHMS, _spec_server_config


@dataclass
class BenchRuntime:
    """一次运行共享的工具选择与服务端信息,不在各并发点重复识别。"""

    tool: str
    server_engine: str = ""
    selection: str = "manual"
    server_info: dict = field(default_factory=dict)
    vllm_launcher: str = "cli"
    cache_report_supported: bool = True


VLLM_BENCH_CLI_PREFIX = ("vllm", "bench", "serve")
VLLM_BENCH_DIRECT_SCRIPT = (
    "import argparse; "
    "from vllm.benchmarks.serve import add_cli_args, main; "
    "p = argparse.ArgumentParser(); "
    "add_cli_args(p); "
    "main(p.parse_args())"
)
_VLLM_BENCH_MODES = ("auto", "cli", "direct")
_VLLM_LAUNCHERS = ("cli", "direct")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_VLLM_IMPORT_ERROR_RE = re.compile(r"^\s*(?:ImportError|ModuleNotFoundError)\s*:", re.MULTILINE)
_VLLM_ENTRYPOINTS_FRAME_RE = re.compile(r"vllm[/\\]entrypoints[/\\]")
_VLLM_BENCHMARKS_FRAME_RE = re.compile(r"vllm[/\\]benchmarks[/\\]")

_DATASET_FAMILIES = {
    "random": "random",
    "random-ids": "random",
    "prefix_repetition": "prefix_repetition",
    "generated-shared-prefix": "prefix_repetition",
}
_METRIC_ENGINE_RE = re.compile(r"^(vllm|sglang):", re.MULTILINE)


def _tool_name(tool: str) -> str:
    name = str(tool).strip().lower()
    if name not in ("vllm", "sglang"):
        raise ValueError(f"不支持的 BENCH_TOOL: {tool!r}; 可选 vllm / sglang")
    return name


def _vllm_bench_mode(mode: str) -> str:
    name = str(mode).strip().lower()
    if name not in _VLLM_BENCH_MODES:
        raise ValueError(f"不支持的 VLLM_BENCH_MODE: {mode!r}; 可选 auto / cli / direct")
    return name


def _vllm_launcher_name(launcher: str) -> str:
    name = str(launcher).strip().lower()
    if name not in _VLLM_LAUNCHERS:
        raise ValueError(f"不支持的 vLLM 启动方式: {launcher!r}; 可选 cli / direct")
    return name


def vllm_bench_prefix(launcher: str = "cli") -> list:
    """返回 vLLM bench 的命令前缀(CLI 或直调 vllm.benchmarks.serve)。"""
    selected = _vllm_launcher_name(launcher)
    if selected == "cli":
        return list(VLLM_BENCH_CLI_PREFIX)
    python_exec = str(config.VLLM_PYTHON or "").strip() or sys.executable
    return [python_exec, "-c", VLLM_BENCH_DIRECT_SCRIPT]


def is_vllm_cli_command(cmd: list) -> bool:
    """判断命令是否通过 vllm bench serve CLI 启动。"""
    return len(cmd) >= len(VLLM_BENCH_CLI_PREFIX) and tuple(cmd[:3]) == VLLM_BENCH_CLI_PREFIX


def to_vllm_direct_command(cmd: list) -> list:
    """把 vllm bench serve 命令替换为直调 vllm.benchmarks.serve,保留全部参数。"""
    if not is_vllm_cli_command(cmd):
        raise ValueError(f"不是 vllm bench serve CLI 命令: {cmd[:3]!r}")
    return vllm_bench_prefix("direct") + list(cmd[len(VLLM_BENCH_CLI_PREFIX):])


def _error_output_text(error: Exception) -> str:
    output = getattr(error, "output", None)
    if not output:
        output = getattr(error, "stderr", None) or ""
    if isinstance(output, bytes):
        output = output.decode("utf-8", errors="replace")
    return _ANSI_ESCAPE_RE.sub("", str(output))


def rejects_cache_report(error: Exception) -> bool:
    """仅在命令行解析器明确拒绝 --cache-report 时允许移除该选项。"""
    return bool(re.search(
        r"(?:unrecognized arguments?|unknown (?:argument|option)|no such option)"
        r":?\s+--cache-report(?:\s|$)", _error_output_text(error), re.IGNORECASE,
    ))


def rejects_gsp_tokenize_prompt(cmd: list, error: Exception) -> bool:
    """识别 CLI 缺少参数及旧版 GSP 在构建数据集时拒绝 token IDs 的情况。"""
    if "--tokenize-prompt" not in cmd or "generated-shared-prefix" not in cmd:
        return False
    output = _error_output_text(error)
    if re.search(
        r"(?:unrecognized arguments?|unknown (?:argument|option)|no such option)"
        r"[^\n]*--tokenize-prompt(?![\w-])", output, re.IGNORECASE,
    ):
        return True
    return "AssertionError" in output and bool(re.search(
        r"""assert\s+not\s+(?:getattr\(args,\s*['"]tokenize_prompt['"]|(?:args\.)?tokenize_prompt\b)""",
        output,
    ))


def should_fallback_vllm_cli(error: Exception) -> bool:
    """判断失败是否属于 vLLM CLI 启动/导入故障,适合回退直调 vllm.benchmarks.serve。"""
    if isinstance(error, FileNotFoundError):
        return True
    if not isinstance(error, subprocess.CalledProcessError):
        return False
    clean = _error_output_text(error)
    if "Serving Benchmark Result" in clean:
        return False
    if _VLLM_IMPORT_ERROR_RE.search(clean):
        return True
    return (
        "Traceback (most recent call last):" in clean
        and bool(_VLLM_ENTRYPOINTS_FRAME_RE.search(clean))
        and not bool(_VLLM_BENCHMARKS_FRAME_RE.search(clean))
    )


def can_fallback_vllm_cli(runtime: BenchRuntime, cmd: list, error: Exception) -> bool:
    """综合当前运行时、配置开关与异常内容,决定是否自动回退到直调模式。"""
    return (
        runtime.tool == "vllm"
        and runtime.vllm_launcher == "cli"
        and _vllm_bench_mode(config.VLLM_BENCH_MODE) == "auto"
        and is_vllm_cli_command(cmd)
        and should_fallback_vllm_cli(error)
    )


def summarize_cli_error(error: Exception) -> str:
    """提取一行 CLI 启动失败摘要,便于在回退告警日志中定位原因。"""
    if isinstance(error, FileNotFoundError):
        return str(error)
    clean = _error_output_text(error).strip()
    if clean:
        lines = [line.strip() for line in clean.splitlines() if line.strip()]
        for line in reversed(lines):
            if _VLLM_IMPORT_ERROR_RE.match(line):
                return line
        return lines[-1]
    return str(error)


def actual_dataset(dataset: str, tool: str) -> str:
    """把逻辑名称或原生别名映射为选定工具的数据集名称。"""
    tool = _tool_name(tool)
    try:
        family = _DATASET_FAMILIES[dataset]
    except KeyError as e:
        raise ValueError(f"不支持的数据集: {dataset!r}") from e
    if tool == "vllm":
        return family
    return "random-ids" if family == "random" else "generated-shared-prefix"


def _auth_headers():
    headers = {}
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    elif os.environ.get("API_KEY"):
        headers["Authorization"] = os.environ["API_KEY"]
    return headers


def flush_sglang_cache():
    """直接向已识别的服务发送一次 POST，不跟随重定向或自动重试。"""
    timeout = config.SGLANG_FLUSH_CACHE_TIMEOUT
    conn = http.client.HTTPConnection(config.HOST, int(config.PORT), timeout=timeout + 5)
    try:
        conn.request("POST", f"/flush_cache?timeout={timeout}", headers=_auth_headers())
        response = conn.getresponse()
        body = response.read().decode("utf-8", errors="replace").strip()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {body[:200]}")
        # 原生服务返回 Cache flushed.，部分兼容服务使用 JSON。
        if not body.startswith("Cache flushed"):
            try:
                result = json.loads(body)
            except ValueError:
                result = None
            if not isinstance(result, dict) or result.get("success") is not True:
                raise RuntimeError(f"未确认清空成功: {body[:200]}")
    finally:
        conn.close()


def _request_text(path: str):
    """只读探测失败返回 None;不受 ENABLE_METRICS_SCRAPE 开关影响。"""
    url = f"http://{config.HOST}:{config.PORT}{path}"
    request = urllib.request.Request(url, headers=_auth_headers())
    try:
        with open_service_url(request, timeout=config.BENCH_DETECT_TIMEOUT) as response:
            return response.read().decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return None


def _request_json(path: str):
    text = _request_text(path)
    if text is None:
        return None
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _load_sglang_server_info() -> dict:
    """读取 SGLang 信息,兼容旧路由和 PD 网关的 decode 包装。"""
    for path in ("/server_info", "/get_server_info"):
        value = _request_json(path)
        if not value:
            continue
        decode = value.get("decode")
        if isinstance(decode, list) and decode and isinstance(decode[0], dict):
            value = decode[0]
        # 单独的 version/model 字段不构成 SGLang 身份证据。
        args = _spec_server_config(value)
        if "internal_states" in args or (
            "model_path" in args
            and any(key in args for key in ("speculative_algorithm", "tp_size", "dp_size"))
        ) or ("speculative_algorithm" in args and any(
            key in args for key in ("speculative_num_draft_tokens", "speculative_num_steps")
        )):
            return value
    return {}


def resolve_bench_runtime() -> BenchRuntime:
    """启动时选择工具;未知或冲突时告警并回退手工 BENCH_TOOL。"""
    manual_tool = _tool_name(config.BENCH_TOOL)
    vllm_mode = _vllm_bench_mode(config.VLLM_BENCH_MODE)
    initial_vllm_launcher = "direct" if vllm_mode == "direct" else "cli"

    def _runtime(tool: str, server_engine: str, selection: str, info: dict) -> BenchRuntime:
        launcher = initial_vllm_launcher if tool == "vllm" else "cli"
        return BenchRuntime(tool, server_engine, selection, info, launcher)

    # SGLang 原生请求协议本身已明确指定目标类型。即使信息接口/metrics 不开放,
    # 仍可用 bench Accept length 和手工投机参数换算,不影响默认 vLLM 的识别行为。
    manual_engine = (
        "sglang" if manual_tool == "sglang" and config.SGLANG_BACKEND.startswith("sglang") else ""
    )
    if not config.AUTO_SELECT_BENCH:
        info = _load_sglang_server_info() if manual_tool == "sglang" else {}
        return _runtime(manual_tool, "sglang" if info else manual_engine, "manual", info)

    info = _load_sglang_server_info()
    metrics_text = _request_text(config.METRICS_SCRAPE_PATH) or ""
    candidates = set(_METRIC_ENGINE_RE.findall(metrics_text))
    if info:
        candidates.add("sglang")
    version = _request_json("/version")
    if version and isinstance(version.get("version"), str):
        candidates.add("vllm")
    if len(candidates) == 1:
        engine = candidates.pop()
        logging.info(f"自动识别服务端: {engine}; 选择 {engine} bench")
        return _runtime(engine, engine, "auto", info)

    reason = "服务端特征冲突" if candidates else "没有取得可识别的服务端特征"
    logging.warning(f"{reason}; 回退手工配置 BENCH_TOOL={manual_tool}")
    return _runtime(manual_tool, manual_engine, "fallback", info)


def _warmup_limit(length: int, limit, setting: str) -> int:
    if limit is None:
        return length
    if type(limit) is not int or limit < 1:
        raise ValueError(f"{setting} 必须为正整数或 None")
    return min(length, limit)


def build_bench_command(runtime: BenchRuntime, input_len: int, output_len: int,
                        concurrency: int, dataset: str, num_prompts: int,
                        pc_ratio: float, num_prefixes: config.PrefixCount, *,
                        is_warmup: bool = False) -> list:
    """生成命令;SGLang 内置预热关闭,由项目统一执行外部预热轮。"""
    tool = _tool_name(runtime.tool)
    selected_dataset = actual_dataset(dataset, tool)
    prefix_dataset = selected_dataset in ("prefix_repetition", "generated-shared-prefix")
    if prefix_dataset:
        if not math.isfinite(pc_ratio) or not 0 <= pc_ratio <= 1:
            raise ValueError(f"pc_ratio 必须在 [0, 1] 内: {pc_ratio}")
        num_prefixes = config.resolve_num_prefixes(num_prefixes, concurrency)
        # 原生 GSP 直接拼接 token IDs，其余模式保留原有分段取整规则。
        prefix_len = math.ceil(input_len * pc_ratio)
        tokenize_gsp = tool == "sglang" and config.SGLANG_BACKEND == "sglang"
        suffix_len = input_len - prefix_len if tokenize_gsp else math.ceil(input_len * (1 - pc_ratio))

    if tool == "vllm":
        command = vllm_bench_prefix(runtime.vllm_launcher) + [
            "--host", config.HOST,
            "--port", str(config.PORT),
            "--backend", config.BACKEND,
            "--served-model-name", config.SERVED_MODEL_NAME,
            "--model", config.MODEL,
            "--num-prompts", str(num_prompts),
            "--max-concurrency", str(concurrency),
            "--temperature", str(config.TEMPERATURE),
            "--percentile-metrics", config.PERCENTILE_METRICS,
        ]
        if prefix_dataset:
            command += [
                "--dataset-name", selected_dataset,
                "--prefix-repetition-prefix-len", str(prefix_len),
                "--prefix-repetition-suffix-len", str(suffix_len),
                "--prefix-repetition-output-len", str(output_len),
                "--prefix-repetition-num-prefixes", str(num_prefixes),
            ]
        else:
            command += [
                "--dataset-name", selected_dataset,
                "--random-input-len", str(input_len),
                "--random-output-len", str(output_len),
            ]
        if config.IGNORE_EOS:
            command.append(config.IGNORE_EOS)
        return command

    command = [
        config.SGLANG_PYTHON, "-m", config.SGLANG_BENCH_MODULE,
        "--host", config.HOST,
        "--port", str(config.SGLANG_ROUTER_PORT or config.PORT),
        "--backend", config.SGLANG_BACKEND,
        "--served-model-name", config.SERVED_MODEL_NAME,
        "--model", config.MODEL,
        "--tokenizer", config.MODEL,
        "--num-prompts", str(num_prompts),
        "--max-concurrency", str(concurrency),
        "--request-rate", "inf",
        "--warmup-requests", "0",
        "--temperature", str(config.TEMPERATURE),
        # 已由项目保存 stdout 与 CSV,避免 SGLang 在 cwd 另建默认 JSONL。
        "--output-file", os.devnull,
        "--dataset-name", selected_dataset,
    ]
    if (config.SGLANG_CACHE_REPORT and runtime.cache_report_supported
            and config.SGLANG_BACKEND in ("sglang", "sglang-native", "sglang-oai", "sglang-oai-chat")):
        command.append("--cache-report")
    algorithm = _spec_server_config(runtime.server_info).get("speculative_algorithm")
    report = config.SGLANG_REQUEST_REPORT
    if config.SGLANG_BACKEND in ("sglang", "sglang-native") and (
        report is True or (report == "auto" and str(algorithm).upper() in MTP_ALGORITHMS | {"DSPARK"})
    ):
        command[1] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sglang_report.py")
    if not config.IGNORE_EOS:
        command.append("--disable-ignore-eos")
    if config.SGLANG_BACKEND not in ("sglang", "sglang-native"):
        # v0.5.18 的 OpenAI 请求适配器从 extra_request_body 读取 temperature。
        command += ["--extra-request-body", json.dumps({"temperature": config.TEMPERATURE})]
    if prefix_dataset:
        if num_prompts <= 0 or num_prompts % num_prefixes:
            raise ValueError(
                f"generated-shared-prefix 请求数 {num_prompts} 必须能被前缀组数 "
                f"num_prefixes={num_prefixes} 整除"
            )
        if config.SGLANG_GSP_ORDERED:
            command.append("--gsp-ordered")
        if tokenize_gsp:
            # GSP 先生成所有组的公共前缀，再生成问题，缩短问题不改变前缀随机序列。
            command += ["--tokenize-prompt", "--seed", str(config.SGLANG_GSP_SEED)]
            if is_warmup:
                suffix_len = _warmup_limit(suffix_len, config.SGLANG_GSP_WARMUP_QUESTION_LEN,
                                           "SGLANG_GSP_WARMUP_QUESTION_LEN")
                output_len = _warmup_limit(output_len, config.SGLANG_GSP_WARMUP_OUTPUT_LEN,
                                           "SGLANG_GSP_WARMUP_OUTPUT_LEN")
        command += [
            "--gsp-num-groups", str(num_prefixes),
            "--gsp-prompts-per-group", str(num_prompts // num_prefixes),
            "--gsp-system-prompt-len", str(prefix_len),
            "--gsp-question-len", str(suffix_len),
            "--gsp-output-len", str(output_len),
            "--gsp-range-ratio", "1",
        ]
    else:
        command += [
            "--random-input-len", str(input_len),
            "--random-output-len", str(output_len),
            "--random-range-ratio", "1",
        ]
    return command
