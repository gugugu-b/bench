"""压测本机服务时直连，保留访问远端服务的代理配置。"""

import ipaddress
import os
import urllib.request
from urllib.parse import urlparse


def _is_loopback(host: str) -> bool:
    host = host.strip("[]").lower()
    if host.rstrip(".") == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def open_service_url(request, *, timeout):
    host = urlparse(request.full_url).hostname
    if host and _is_loopback(host):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(request, timeout=timeout)
    return urllib.request.urlopen(request, timeout=timeout)


def bench_environment(host: str) -> dict:
    env = {**os.environ, "TERM": "xterm"}
    if _is_loopback(host):
        # requests 优先读取小写 no_proxy，其他工具可能读取大写形式。
        current = env.get("no_proxy") or env.get("NO_PROXY") or ""
        for key in ("no_proxy", "NO_PROXY"):
            entries = [v.strip() for v in (env.get(key) or current).split(",") if v.strip()]
            if "*" not in entries:
                entries.extend([host.strip("[]"), "localhost", "127.0.0.1", "::1"])
            env[key] = ",".join(dict.fromkeys(entries))
    return env
