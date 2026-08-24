import asyncio
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.lang.backend.runtime_endpoint import Runtime
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeServerArgs:
    __dataclass_fields__ = {"port": SimpleNamespace(default=30000)}

    def __init__(self, *args, log_level, port, **kwargs):
        self.api_key = kwargs.get("api_key")
        self.port = port

    def resolve_once(self):
        pass

    def url(self):
        return f"http://127.0.0.1:{self.port}"


class _FakeResponse:
    status = 200

    def __init__(self):
        self.content = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        pass

    async def iter_chunks(self):
        yield b"data: [DONE]\n\n", True

    async def json(self):
        return {"status": "ok"}


class _FakeClientSession:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        pass

    def post(self, *args, **kwargs):
        return _FakeResponse()

    def get(self, *args, **kwargs):
        return _FakeResponse()


class TestRuntimeApiKey(CustomTestCase):
    def test_api_key_is_propagated_during_initialization(self):
        launch_server = MagicMock()
        http_server_module = types.ModuleType("sglang.srt.entrypoints.http_server")
        http_server_module.launch_server = launch_server

        server_args_module = types.ModuleType("sglang.srt.server_args")
        server_args_module.ServerArgs = _FakeServerArgs

        network_module = types.ModuleType("sglang.srt.utils.network")
        network_module.is_port_available = MagicMock(return_value=True)

        process = MagicMock(pid=12345)
        process.is_alive.return_value = True
        context = MagicMock()
        context.Process.return_value = process

        session = MagicMock()
        session.__enter__.return_value = session
        session.get.return_value.status_code = 200

        endpoint = MagicMock()
        with (
            patch.dict(
                sys.modules,
                {
                    "sglang.srt.entrypoints.http_server": http_server_module,
                    "sglang.srt.server_args": server_args_module,
                    "sglang.srt.utils.network": network_module,
                },
            ),
            patch(
                "sglang.lang.backend.runtime_endpoint.multiprocessing.get_context",
                return_value=context,
            ),
            patch(
                "sglang.lang.backend.runtime_endpoint.requests.Session",
                return_value=session,
            ),
            patch(
                "sglang.lang.backend.runtime_endpoint.RuntimeEndpoint",
                endpoint,
            ),
            patch("sglang.lang.backend.runtime_endpoint.atexit.register"),
        ):
            runtime = Runtime(api_key="secret")

        # Avoid attempting to kill the fake PID from Runtime.__del__.
        runtime.pid = None

        expected_headers = {"Authorization": "Bearer secret"}
        session.get.assert_called_once_with(
            "http://127.0.0.1:30000/health_generate",
            headers=expected_headers,
        )
        endpoint.assert_called_once_with(
            "http://127.0.0.1:30000",
            api_key="secret",
        )
        self.assertEqual(runtime._request_headers, expected_headers)

    def test_api_key_is_propagated_to_sync_requests(self):
        runtime = Runtime.__new__(Runtime)
        runtime.url = "http://127.0.0.1:30000"
        runtime._request_headers = {"Authorization": "Bearer secret"}
        runtime.pid = None

        response = MagicMock()
        response.json.return_value = {"text": "ok"}
        with patch(
            "sglang.lang.backend.runtime_endpoint.requests.post",
            return_value=response,
        ) as post:
            runtime.generate("hello")
            runtime.encode("hello")

        self.assertEqual(post.call_count, 2)
        for call in post.call_args_list:
            self.assertEqual(call.kwargs["headers"], {"Authorization": "Bearer secret"})

    def test_api_key_is_propagated_to_async_requests(self):
        runtime = Runtime.__new__(Runtime)
        runtime.url = "http://127.0.0.1:30000"
        runtime.generate_url = runtime.url + "/generate"
        runtime._request_headers = {"Authorization": "Bearer secret"}
        runtime.server_args = SimpleNamespace(skip_tokenizer_init=False)
        runtime.pid = None

        client_session = MagicMock(return_value=_FakeClientSession())
        with patch(
            "sglang.lang.backend.runtime_endpoint.aiohttp.ClientSession",
            client_session,
        ):

            async def run_requests():
                chunks = [
                    chunk
                    async for chunk in runtime.async_generate(
                        "hello", {"max_new_tokens": 1}
                    )
                ]
                server_info = await runtime.get_server_info()
                return chunks, server_info

            chunks, server_info = asyncio.run(run_requests())

        self.assertEqual(chunks, [])
        self.assertEqual(server_info, {"status": "ok"})
        self.assertEqual(client_session.call_count, 2)
        for call in client_session.call_args_list:
            self.assertEqual(call.kwargs["headers"], {"Authorization": "Bearer secret"})


if __name__ == "__main__":
    unittest.main()
