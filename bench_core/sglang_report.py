"""在独立的原生 SGLang bench 子进程内旁读已解析的 /generate 终帧。"""

import json
import os
import runpy
import sys


class RequestReport:
    def __init__(self):
        self.rows = {}

    def observe(self, data):
        meta = data.get("meta_info") if isinstance(data, dict) else None
        if not isinstance(meta, dict) or not meta.get("finish_reason"):
            return
        reason = meta["finish_reason"]
        if isinstance(reason, dict) and reason.get("type") not in ("stop", "length"):
            return
        rid = meta.get("id")
        if isinstance(rid, str) and rid:
            # 流式响应的计数是累计值。同一请求只保留最后一帧的计数。
            keys = ("spec_num_correct_drafts", "spec_num_proposed_drafts")
            if not any(k in meta for k in keys):
                keys = ("spec_accept_token_num", "spec_draft_token_num")
            self.rows[rid] = tuple(meta.get(k) for k in keys + ("cached_tokens", "prompt_tokens"))

    def totals(self):
        for index, name in ((0, "spec"), (2, "cache")):
            pairs = [row[index:index + 2] for row in self.rows.values()]
            if pairs and all(type(a) is int and type(b) is int and 0 <= a <= b for a, b in pairs):
                numerator, denominator = map(sum, zip(*pairs))
                if denominator:
                    yield f"Bench {name} tokens: {numerator}/{denominator} requests={len(pairs)}"


def main():
    module = sys.argv.pop(1)
    sys.path[0] = os.getcwd()  # 与 python -m 的模块搜索路径一致
    report = RequestReport()
    from contextlib import ExitStack
    from unittest.mock import patch

    def observing(loads):
        def observe_json(*args, **kwargs):
            data = loads(*args, **kwargs)
            report.observe(data)
            return data
        return observe_json

    # 原生客户端新版用 orjson 解码 SSE,旧版用 json。不重复解析响应。
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(json, "loads", observing(json.loads)))
            try:
                import orjson
            except ImportError:
                pass
            else:
                stack.enter_context(patch.object(orjson, "loads", observing(orjson.loads)))
            runpy.run_module(module, run_name="__main__", alter_sys=True)
    finally:
        for line in report.totals():
            print(line)


if __name__ == "__main__":
    main()
