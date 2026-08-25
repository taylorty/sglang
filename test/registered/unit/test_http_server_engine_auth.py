import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

from sglang.srt.entrypoints.http_server_engine import HttpServerEngineAdapter
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestHttpServerEngineAuth(CustomTestCase):
    def setUp(self):
        self.adapter = HttpServerEngineAdapter.__new__(HttpServerEngineAdapter)
        self.adapter.server_args = SimpleNamespace(
            api_key="user-key",
            admin_api_key="admin-key",
            url=lambda: "http://127.0.0.1:30000",
            ssl_verify=lambda: True,
        )

    def test_make_request_uses_key_for_endpoint_auth_level(self):
        response = MagicMock()
        response.json.return_value = {"ok": True}

        with patch(
            "sglang.srt.entrypoints.http_server_engine.requests.post",
            return_value=response,
        ) as post:
            self.adapter._make_request("generate", {"text": "hello"})
            self.adapter._make_request("flush_cache", admin_request=True)

        self.assertEqual(
            post.call_args_list,
            [
                call(
                    "http://127.0.0.1:30000/generate",
                    json={"text": "hello"},
                    headers={"Authorization": "Bearer user-key"},
                    verify=True,
                ),
                call(
                    "http://127.0.0.1:30000/flush_cache",
                    json={},
                    headers={"Authorization": "Bearer admin-key"},
                    verify=True,
                ),
            ],
        )

    def test_admin_request_falls_back_to_regular_api_key(self):
        self.adapter.server_args.admin_api_key = None
        response = MagicMock()

        with patch(
            "sglang.srt.entrypoints.http_server_engine.requests.post",
            return_value=response,
        ) as post:
            self.adapter._make_request("flush_cache", admin_request=True)

        self.assertEqual(
            post.call_args.kwargs["headers"],
            {"Authorization": "Bearer user-key"},
        )

    def test_management_methods_request_admin_authentication(self):
        with patch.object(self.adapter, "_make_request") as make_request:
            self.adapter.generate("hello")
            self.adapter.release_memory_occupation()
            self.adapter.resume_memory_occupation()
            self.adapter.flush_cache()

        self.assertEqual(make_request.call_args_list[0].args[0], "generate")
        self.assertNotIn("admin_request", make_request.call_args_list[0].kwargs)
        self.assertEqual(
            make_request.call_args_list[1:],
            [
                call("release_memory_occupation", admin_request=True),
                call("resume_memory_occupation", admin_request=True),
                call("flush_cache", admin_request=True),
            ],
        )


if __name__ == "__main__":
    unittest.main()
