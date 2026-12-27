import os
import unittest
import urllib.request
from unittest.mock import patch

from bench_core.network import bench_environment, open_service_url


class ProxyTests(unittest.TestCase):
    def test_loopback_probes_bypass_proxy(self):
        for host in ("127.0.0.1", "localhost", "[::1]"):
            with self.subTest(host=host), patch("urllib.request.build_opener") as build:
                req = urllib.request.Request(f"http://{host}:30000/server_info")
                open_service_url(req, timeout=3)
                self.assertEqual(build.call_args.args[0].proxies, {})
                build.return_value.open.assert_called_once_with(req, timeout=3)

    def test_loopback_child_preserves_proxy_and_existing_exclusions(self):
        with patch.dict(os.environ, {"HTTP_PROXY": "http://proxy", "NO_PROXY": "internal"}, clear=True):
            env = bench_environment("127.0.0.1")
            for key in ("no_proxy", "NO_PROXY"):
                self.assertEqual(env[key], "internal,127.0.0.1,localhost,::1")
            self.assertEqual(env["HTTP_PROXY"], "http://proxy")
            self.assertNotIn("no_proxy", os.environ)
            self.assertEqual(os.environ["NO_PROXY"], "internal")

    def test_remote_service_keeps_proxy_settings(self):
        with patch.dict(os.environ, {"NO_PROXY": "internal"}, clear=True), patch("urllib.request.urlopen") as get:
            req = urllib.request.Request("http://worker.internal:30000/metrics")
            open_service_url(req, timeout=5)
            get.assert_called_once_with(req, timeout=5)
            self.assertEqual(bench_environment("worker.internal"), {"NO_PROXY": "internal", "TERM": "xterm"})
