"""压测配置。切换环境时先检查模型、服务地址、日志目录和压测客户端。"""

import math
import sys
from datetime import datetime
from typing import Union

VERSION = "v1.5.2"

# ============================================================
# 1. 模型与被测服务
# ============================================================
SERVED_MODEL_NAME = "DeepSeek-V4.1-Flash-1214-Channel-INT4-w4a8"  # /v1/models 返回的模型名
MODEL = f"/data3/model/{SERVED_MODEL_NAME}"  # 压测客户端可访问的模型和分词器路径
HOST = "127.0.0.1"
PORT = "30000"  # 原生服务端口，服务识别、清缓存和 /metrics 始终使用此端口
SGLANG_ROUTER_PORT = None  # 同机 Router 可设为 "30001"，仅转发 SGLang bench 请求

# ============================================================
# 2. 压测日志与结果位置（相对运行目录）
# ============================================================
PERF_LOG_DIR = "./bench/perf_log"  # 每个并发点的命令、指标和原始输出
PERF_MODEL_NAME = SERVED_MODEL_NAME
# 汇总 CSV 位于 ./bench/，每次运行的明细位于 ./bench/log/<时间戳>/。
# 服务端进程日志由服务启动方式决定，压测脚本不修改其位置。

# ============================================================
# 3. 压测客户端
# ============================================================
BENCH_TOOL = "sglang"       # 手动选择 sglang 或 vllm
AUTO_SELECT_BENCH = False   # True 时自动识别服务，识别失败时使用 BENCH_TOOL
BENCH_DETECT_TIMEOUT = 3    # 单次服务识别超时（秒）

# SGLang 客户端
SGLANG_BACKEND = "sglang"   # 原生 /generate 接口
SGLANG_PYTHON = sys.executable
SGLANG_BENCH_MODULE = "sglang.bench_serving"  # 也可用 sglang.benchmark.serving

# vLLM 客户端
BACKEND = "vllm"            # vLLM bench 的请求协议
VLLM_PYTHON = sys.executable
VLLM_BENCH_MODE = "auto"    # auto 优先 CLI，导入失败时直调。也可指定 cli 或 direct
PERCENTILE_METRICS = "ttft,tpot,itl,e2el"

# ============================================================
# 4. 数据集、请求和预热
# ============================================================
DATASET_MODES = ["random", "prefix_repetition"]  # IO 中的 datasets 优先
PREFIX_REPETITION_PC_RATIO = [0.5, 0.95]         # 每个共享前缀比例单独测试
PREFIX_REPETITION_NUM_PREFIXES = "concurrency"  # 跟随并发，也可填固定正整数
NUM_PROMPTS_RATIO = 3       # random / random-ids 默认请求数为并发数的 3 倍
PREFIX_REPETITION_NUM_PROMPTS_RATIO = 3  # 共享前缀组数等于并发时，每组 3 个请求
SGLANG_GSP_ORDERED = True   # 保持同组请求相邻，关闭随机打乱
SGLANG_CACHE_REPORT = True  # 优先使用 SGLang 原生缓存报告
TEMPERATURE = 0
IGNORE_EOS = "--ignore-eos"

# 仅限独占压测。客户端与服务端均为 SGLang 时，每个测试点首轮预热前清一次服务端 KV。
SGLANG_FLUSH_CACHE_BEFORE_CASE = True
SGLANG_FLUSH_CACHE_TIMEOUT = 60  # 服务端等待空闲的最长秒数
ENABLE_DOUBLE_RUN = True
# SGLang 原生 GSP 两轮使用相同种子和公共前缀。预热长度为上限，设为 None 沿用正式长度。
SGLANG_GSP_SEED = 42
SGLANG_GSP_WARMUP_QUESTION_LEN = 1
SGLANG_GSP_WARMUP_OUTPUT_LEN = 16
WARMUP_ROUNDS = {"random": 1, "prefix_repetition": 1}  # 也可统一设为整数，0 表示不预热

# ============================================================
# 5. 性能阈值与测试用例
# ============================================================
TTFT_LABEL = "Mean TTFT"    # 可选 Mean / Median / P99
TPOT_LABEL = "Mean TPOT"
DEFAULT_TTFT_MAX = 3000     # 毫秒
DEFAULT_TPOT_MAX = 100      # 毫秒
STOP_ON_BREACH = False      # True 时遇到超阈值的并发点就结束当前组合

# 每项必填 input_len、output_len、concurrency（单值或列表）。
# 可用 datasets、num_prompts_ratio、ttft_max、tpot_max、warmup_rounds 覆盖默认值。
# 共享前缀用例还可设置 pc_ratio（单值或列表）和 num_prefixes。
IO = [
    {
        "input_len": 1024,
        "output_len": 1024,
        "concurrency": [1, 4, 8, 16, 32, 64],
        "ttft_max": 3000,
        "tpot_max": 100,
        "datasets": ["prefix_repetition"],
    },
    {
        "input_len": 2048,
        "output_len": 1024,
        "concurrency": [1, 4, 8, 16, 32, 64],
        "ttft_max": 3000,
        "tpot_max": 100,
        "datasets": ["prefix_repetition"],
    },
    {
        "input_len": 4096,
        "output_len": 1024,
        "concurrency": [1, 4, 8, 16, 32, 64],
        "ttft_max": 3000,
        "tpot_max": 100,
        "datasets": ["prefix_repetition"],
    },
    {
        "input_len": 8192,
        "output_len": 1024,
        "concurrency": [1, 4, 8, 16, 32, 64],
        "ttft_max": 3000,
        "tpot_max": 100,
        "datasets": ["prefix_repetition"],
    },
    {
        "input_len": 16384,
        "output_len": 1024,
        "concurrency": [1, 4, 8, 16, 32, 64],
        "ttft_max": 3000,
        "tpot_max": 100,
        "datasets": ["prefix_repetition"],
    },
    {
        "input_len": 32768,
        "output_len": 1024,
        "concurrency": [1, 4, 8, 16, 32, 64],
        "ttft_max": 3000,
        "tpot_max": 100,
        "datasets": ["prefix_repetition"],
    },
    {
        "input_len": 65536,
        "output_len": 1024,
        "concurrency": [1, 4, 8, 16, 32],
        "ttft_max": 3000,
        "tpot_max": 100,
        "datasets": ["prefix_repetition"],
    },
    {
        "input_len": 131072,
        "output_len": 1024,
        "concurrency": [1, 4, 8, 16],
        "ttft_max": 3000,
        "tpot_max": 100,
        "datasets": ["prefix_repetition"],
    },
    {
        "input_len": 262144,
        "output_len": 1024,
        "concurrency": [1, 4, 8],
        "ttft_max": 3000,
        "tpot_max": 100,
        "datasets": ["prefix_repetition"],
    },
]


# ============================================================
# 6. 运行超时与重试（时间单位为秒）
# ============================================================
SUBPROCESS_TIMEOUT = 3600
POST_TEST_SLEEP = 2
MAX_RETRIES = 2
RETRY_SLEEP = 2
BENCH_MAX_ERRORS = MAX_RETRIES + 1  # 连续失败上限

# ============================================================
# 7. 指标采集与投机解码
# ============================================================
ENABLE_METRICS_SCRAPE = True
METRICS_SCRAPE_PATH = "/metrics"
METRICS_SCRAPE_TIMEOUT = 5     # 单次抓取超时（秒）
SPEC_RATE_SAMPLE_INTERVAL = 5  # SGLang 短窗口接受率的采样间隔（秒）

# auto 对 DSPARK、EAGLE、NEXTN、MTP 自动采集原生请求计数，True 强制开启，False 关闭。
SGLANG_REQUEST_REPORT = "auto"
# 优先读取服务端投机参数，只有需要手工估算且服务端未提供参数时才填写。
SGLANG_SPECULATIVE_NUM_DRAFT_TOKENS = None
SGLANG_SPECULATIVE_NUM_STEPS = None

# ============================================================
# 8. 内部常量与用例处理（通常无需修改）
# ============================================================
DATASET_NAME = "random"
PREFIX_REPETITION_DATASET_NAME = "prefix_repetition"

# 脚本启动时间戳(模块加载时取同一个时刻,全包共享);微秒避免同秒启动的运行重名。
_SCRIPT_STARTED_AT = datetime.now()
SCRIPT_START_TIME = _SCRIPT_STARTED_AT.strftime("%H%M%S")
SCRIPT_START_DATE = _SCRIPT_STARTED_AT.strftime("%Y%m%d")
SCRIPT_START_STAMP = _SCRIPT_STARTED_AT.strftime("%Y%m%d_%H%M%S_%f")


PrefixCount = Union[int, str]


def resolve_num_prefixes(value: PrefixCount, concurrency: int) -> int:
    """把共享前缀组数配置转换为当前并发点的实际组数。"""
    if value == "concurrency":
        value = concurrency
    if isinstance(value, str) and value.strip().isdecimal():
        value = int(value)
    if type(value) is not int or value <= 0:
        raise ValueError(f'num_prefixes 必须为正整数或 "concurrency"，收到 {value!r}')
    return value


def expand_cases(cases):
    """按配置顺序展开共享前缀比例，非前缀数据集每条用例只跑一次。"""
    for case in cases:
        ratios = case.get("pc_ratio", PREFIX_REPETITION_PC_RATIO)
        if not isinstance(ratios, (list, tuple)):
            ratios = [ratios]
        if not ratios:
            raise ValueError("pc_ratio 列表不能为空")
        ratios = list(dict.fromkeys(float(r) for r in ratios))
        if not all(0 <= r <= 1 for r in ratios):
            raise ValueError("pc_ratio 必须在 [0, 1] 内")
        for dataset in case.get("datasets") or DATASET_MODES:
            for ratio in ratios if is_prefix_dataset(dataset) else ratios[:1]:
                yield resolve_case(dict(case, datasets=[dataset], pc_ratio=ratio))


def resolve_case(case: dict) -> dict:
    """把用户写的用例字典补全成完整配置(缺字段用全局默认值)。"""
    datasets = list(case.get("datasets") or DATASET_MODES)
    default_ratio = (PREFIX_REPETITION_NUM_PROMPTS_RATIO
                     if all(is_prefix_dataset(ds) for ds in datasets) else NUM_PROMPTS_RATIO)
    conc = case.get("concurrency") or []
    if isinstance(conc, int):
        conc = [conc]
    return {
        "input_len": int(case["input_len"]),
        "output_len": int(case["output_len"]),
        "concurrency": [int(c) for c in conc],
        "num_prompts_ratio": float(case.get("num_prompts_ratio") or default_ratio),
        "ttft_max": float(case.get("ttft_max", DEFAULT_TTFT_MAX)),
        "tpot_max": float(case.get("tpot_max", DEFAULT_TPOT_MAX)),
        "pc_ratio": case.get("pc_ratio", PREFIX_REPETITION_PC_RATIO),
        "num_prefixes": case.get("num_prefixes", PREFIX_REPETITION_NUM_PREFIXES),
        "datasets": datasets,
        "warmup_rounds": case.get("warmup_rounds"),
    }


def compute_num_prompts(concurrency: int, ratio: float) -> int:
    """请求数 = ceil(并发 × 比例);比例 ≥ 1 时保证不少于并发数。"""
    n = int(math.ceil(concurrency * ratio))
    return max(concurrency, n) if ratio >= 1 else max(1, n)


def prefix_context_tag(dataset: str, pc_ratio: float, num_prefixes: PrefixCount) -> str:
    """prefix_repetition 数据集的上下文目录后缀。

    输入输出相同但前缀参数不同的用例,靠该后缀区分 context 目录与汇总表行;
    random 等其他数据集返回空串。
    """
    if not is_prefix_dataset(dataset):
        return ""
    return f"_pc{pc_ratio:g}_np{num_prefixes}"


def dataset_prefix_fields(dataset: str, pc_ratio: float, num_prefixes: PrefixCount):
    """前缀参数在 CSV 标识列中的取值。

    仅 prefix_repetition 数据集有意义,返回原值;random 等其他数据集返回空串,
    避免把「未参与测试的回退默认值」误记为有效配置。
    """
    if not is_prefix_dataset(dataset):
        return "", ""
    return pc_ratio, num_prefixes


def is_prefix_dataset(dataset: str) -> bool:
    return dataset in (PREFIX_REPETITION_DATASET_NAME, "generated-shared-prefix")


def resolve_warmup_rounds(case_rounds, dataset: str) -> int:
    """取某数据集的预热轮数(仅 ENABLE_DOUBLE_RUN=True 时生效)。

    用例级 warmup_rounds 与全局 WARMUP_ROUNDS 都可为 int(统一轮数)
    或 {dataset: 轮数};用例级优先,其 dict 未覆盖该数据集时回退全局,
    两级都未覆盖时为 1 轮。填 0 表示该场景不预热。
    """
    for cfg in (case_rounds, WARMUP_ROUNDS):
        if cfg is None:
            continue
        if isinstance(cfg, dict):
            if dataset in cfg:
                return int(cfg[dataset])
            alias = {
                "random": "random-ids", "random-ids": "random",
                "prefix_repetition": "generated-shared-prefix",
                "generated-shared-prefix": "prefix_repetition",
            }.get(dataset)
            if alias in cfg:
                return int(cfg[alias])
        else:
            return int(cfg)
    return 1


# ============================================================
# CSV 表头
# ============================================================
_METRIC_COLUMNS = [
    "successful_requests", "benchmark_duration",
    "total_input_tokens", "total_generated_tokens",
    "req_throughput", "output_token_throughput", "total_token_throughput",
    "mean_ttft", "median_ttft", "p99_ttft",
    "mean_tpot", "median_tpot", "p99_tpot",
    "mean_itl", "median_itl", "p99_itl",
]

RUN_METADATA_HEADERS = ["bench_tool", "server_engine", "actual_dataset"]
BENCH_METADATA_HEADERS = RUN_METADATA_HEADERS + ["spec_accept_length", "spec_rate_source"]

VLLM_BENCH_HEADERS = [
    "dataset", "input_len", "output_len", "concurrency", "num_prompts",
] + _METRIC_COLUMNS + BENCH_METADATA_HEADERS

# 每个并发点一行,passed=1 表示该点同时满足 TTFT/TPOT 阈值
SWEEP_HEADERS = [
    "dataset", "input_len", "output_len", "concurrency", "num_prompts",
    "ttft", "tpot", "passed",
]

# 每个成功并发点一行:关键性能指标 + 单并发归一化吞吐
# pc_ratio / num_prefixes 为该用例的前缀重复参数(random 数据集下不参与命令,仅作标识)
# output_throughput_per_concurrency = output_token_throughput / concurrency
# decode_throughput_per_concurrency = 1000 / mean_tpot,即单条请求流的 decode 速率(tok/s)
# spec_decode_accept_rate 优先 bench 日志,无可用值时回退 /metrics(百分数,不可用为空)
# mean_e2el = 逐 token 端到端延迟均值(ms),bench serve 未打印该指标时留空
POINT_METRICS_HEADERS = [
    "dataset", "input_len", "output_len", "concurrency", "pc_ratio", "num_prefixes",
    "mean_ttft", "mean_tpot",
    "output_token_throughput", "total_token_throughput", "benchmark_duration", "mean_e2el",
    "output_throughput_per_concurrency", "decode_throughput_per_concurrency",
    "prefix_cache_hit_rate", "spec_decode_accept_rate",
] + BENCH_METADATA_HEADERS

SUMMARY_HEADERS = [
    "dataset", "input_len", "output_len", "pc_ratio", "num_prefixes", "num_prompts_ratio",
    "ttft_threshold", "tpot_threshold",
    "best_concurrency", "ttft", "tpot",
    "points_total", "points_passed",
] + RUN_METADATA_HEADERS

BEST_METRICS_HEADERS = [
    "dataset", "input_len", "output_len", "pc_ratio", "num_prefixes",
    "concurrency", "num_prompts",
] + _METRIC_COLUMNS + RUN_METADATA_HEADERS

# 指标正则:每个指标一个独立命名组,内层再命名一个数值捕获组
METRIC_PATTERNS = {
    'successful_requests': r"[Ss]uccessful\s+[Rr]equests?:\s*(\d+)",
    'benchmark_duration': r"[Bb]enchmark\s+[Dd]uration\s*\(?s\)?:\s*(\d+(?:\.\d+)?)",
    'total_input_tokens': r"[Tt]otal\s+[Ii]nput\s+[Tt]okens?:\s*(\d+)",
    'total_generated_tokens': r"[Tt]otal\s+[Gg]enerated\s+[Tt]okens?:\s*(\d+)",
    'req_throughput': r"[Rr]equest\s+[Tt]hroughput\s*\(req/s\)?:\s*(\d+(?:\.\d+)?)",
    'output_token_throughput': r"[Oo]utput\s+[Tt]oken\s+[Tt]hroughput\s*\(tok/s\)?:\s*(\d+(?:\.\d+)?)",
    'total_token_throughput': r"[Tt]otal\s+[Tt]oken\s+[Tt]hroughput\s*\(tok/s\)?:\s*(\d+(?:\.\d+)?)",
    'mean_ttft': r"[Mm]ean\s+TTFT\s*\(ms\)?:\s*(\d+(?:\.\d+)?)",
    'median_ttft': r"[Mm]edian\s+TTFT\s*\(ms\)?:\s*(\d+(?:\.\d+)?)",
    'p99_ttft': r"P99\s+TTFT\s*\(ms\)?:\s*(\d+(?:\.\d+)?)",
    'mean_tpot': r"[Mm]ean\s+TPOT\s*\(ms\)?:\s*(\d+(?:\.\d+)?)",
    'median_tpot': r"[Mm]edian\s+TPOT\s*\(ms\)?:\s*(\d+(?:\.\d+)?)",
    'p99_tpot': r"P99\s+TPOT\s*\(ms\)?:\s*(\d+(?:\.\d+)?)",
    'mean_itl': r"[Mm]ean\s+ITL\s*\(ms\)?:\s*(\d+(?:\.\d+)?)",
    'median_itl': r"[Mm]edian\s+ITL\s*\(ms\)?:\s*(\d+(?:\.\d+)?)",
    'p99_itl': r"P99\s+ITL\s*\(ms\)?:\s*(\d+(?:\.\d+)?)",
    # 逐 token 端到端延迟均值(bench serve 未打印时为 inf 兜底,写入 CSV 转空串)
    'mean_e2el': r"[Mm]ean\s+(?:E2EL|E2E\s+[Ll]atency)\s*\(ms\)?:\s*(\d+(?:\.\d+)?)",
    # 部分厂商 fork 的 vllm bench serve 在结果里直接打印本次测试的投机采样接受率(百分数)
    'spec_accept_rate': r"[Aa]cceptance\s+[Rr]ate\s*\(%\)\s*:\s*(\d+(?:\.\d+)?)",
    'spec_accept_length': r"[Aa]ccept\s+[Ll]ength\s*:\s*(\d+(?:\.\d+)?)",
}
# 每行从指标名开始匹配,不把 Peak/retokenized 等同名后缀指标当作正式指标。
METRIC_PATTERNS = {key: r"^[ \t]*" + pattern for key, pattern in METRIC_PATTERNS.items()}

INT_METRIC_KEYS = frozenset({'successful_requests', 'total_input_tokens', 'total_generated_tokens'})

# TTFT/TPOT 标签 -> metrics 字典 key
TTFT_KEY_MAP = {
    "Mean TTFT": "mean_ttft",
    "Median TTFT": "median_ttft",
    "P99 TTFT": "p99_ttft",
}
TPOT_KEY_MAP = {
    "Mean TPOT": "mean_tpot",
    "Median TPOT": "median_tpot",
    "P99 TPOT": "p99_tpot",
}
