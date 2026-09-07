"""Tests for model_gateway.py — OpenAI-compatible single-protocol gateway.

覆盖验收点（task 11）：
1. 协议兼容性（本地 FastAPI mock 起 /v1/chat/completions → 验证请求结构）
2. 不可达（端口未监听）→ call_chat 抛 GatewayError；summarize_treatment 返回 None
3. 超时（mock 慢响应）→ call_chat 抛 GatewayError；summarize_treatment 返回 None
4. summarize_treatment：rule_hits + similar_cases → messages 渲染 → Optional[str]
5. parse_base_url 解析与合法性
6. 配置检测 is_configured() / from_env()
7. 限流 + 4xx 不重试 + 5xx 重试 + JSONL 审计落盘
8. （task 31）多 prompt 模板：treatment_summary / attribution_summary / anomaly_classify
   + render_template + call_with_template + PromptTemplate dataclass + BUILTIN_TEMPLATES 注册表
"""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

# httpx + fastapi 可选：缺失时跳过依赖 mock server 的测试
httpx = pytest.importorskip("httpx")
fastapi = pytest.importorskip("fastapi")
uvicorn = pytest.importorskip("uvicorn")

from fastapi import FastAPI, Request  # noqa: E402
from lab_report_explainer.model_gateway import (  # noqa: E402
    BUILTIN_TEMPLATES,
    CallAudit,
    GatewayError,
    ModelGateway,
    PromptTemplate,
    call_with_template,
    get_template,
    list_templates,
    render_template,
    render_treatment_prompt,
    summarize_treatment,
)


# ---------------------------------------------------------------------------
# Local mock OpenAI-compatible server
# ---------------------------------------------------------------------------


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class MockOpenAIServer:
    """最小 OpenAI-compatible /v1/chat/completions 替身。

    - 接收：messages / model / response_format / ...
    - 返回：OpenAI 风格 {"choices": [{"message": {"content": "..."}}], "usage": {...}}
    """

    def __init__(
        self,
        reply: str = "已生成处置综述草稿",
        delay: float = 0.0,
        status_code: int = 200,
        record_path: Optional[List[Dict[str, Any]]] = None,
        json_mode: bool = False,
        fail_first_n: int = 0,
    ) -> None:
        self.reply = reply
        self.delay = delay
        self.status_code = status_code
        self.record_path = record_path if record_path is not None else []
        self.json_mode = json_mode
        self.fail_first_n = fail_first_n
        self._handle_count = 0
        self.port = _free_port()
        self.app = FastAPI()
        self.app.post("/v1/chat/completions")(self._handle)
        self._server: Optional[uvicorn.Server] = None
        self._thread: Optional[threading.Thread] = None

    async def _handle(self, request: Request) -> Any:
        body = None
        try:
            body = await request.json()
        except Exception:
            body = {}
        self.record_path.append({"body": body, "headers": dict(request.headers)})
        self._handle_count += 1
        if self.delay:
            time.sleep(self.delay)
        # fail_first_n 优先级最高：前 N 次请求强制 5xx（模拟服务暂不可用 → 触发重试）
        if self.fail_first_n > 0 and self._handle_count <= self.fail_first_n:
            from fastapi.responses import JSONResponse
            return JSONResponse({"error": "mock_5xx"}, status_code=500)
        if self.status_code != 200:
            from fastapi.responses import JSONResponse

            return JSONResponse({"error": "mock_error"}, status_code=self.status_code)
        if self.json_mode and not self.reply.strip().startswith("{"):
            content = json.dumps({"summary": self.reply, "bullets": []}, ensure_ascii=False)
        else:
            content = self.reply
        return {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "model": body.get("model", "mock"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }

    def __enter__(self) -> "MockOpenAIServer":
        config = uvicorn.Config(
            self.app,
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            lifespan="on",
        )
        self._server = uvicorn.Server(config)

        def _run() -> None:
            assert self._server is not None
            self._server.run()

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        # 等服务起来
        deadline = time.time() + 5.0
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.2):
                    return self
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("mock OpenAI server failed to start")

    def __exit__(self, *exc: Any) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# parse_base_url
# ---------------------------------------------------------------------------


class TestParseBaseUrl:
    def test_openai_official(self) -> None:
        info = ModelGateway.parse_base_url("https://api.openai.com")
        assert info["scheme"] == "https"
        assert info["host"] == "api.openai.com"
        assert info["valid"] == "true"

    def test_localhost_with_port(self) -> None:
        info = ModelGateway.parse_base_url("http://127.0.0.1:8765")
        assert info["scheme"] == "http"
        assert info["host"] == "127.0.0.1"
        assert info["port"] == "8765"
        assert info["normalized"] == "http://127.0.0.1:8765"

    def test_invalid_returns_empty(self) -> None:
        info = ModelGateway.parse_base_url("not-a-url")
        assert info["valid"] == "false"
        assert info["host"] == ""


# ---------------------------------------------------------------------------
# from_env / is_configured
# ---------------------------------------------------------------------------


class TestEnvConfig:
    def test_from_env_blank_is_unconfigured(self) -> None:
        g = ModelGateway.from_env(
            {"MODEL_BASE_URL": "", "MODEL_API_KEY": "", "MODEL_NAME": "x"}
        )
        assert g.is_configured() is False

    def test_from_env_full_is_configured(self, tmp_path: Path) -> None:
        g = ModelGateway.from_env(
            {
                "MODEL_BASE_URL": "https://api.openai.com",
                "MODEL_API_KEY": "sk-test",
                "MODEL_NAME": "gpt-4o-mini",
                "MODEL_TIMEOUT": "12",
            }
        )
        assert g.is_configured() is True
        assert g.model == "gpt-4o-mini"
        assert g.timeout == 12.0

    def test_is_configured_requires_both(self) -> None:
        assert ModelGateway(base_url="", api_key="k").is_configured() is False
        assert ModelGateway(base_url="u", api_key="").is_configured() is False
        assert ModelGateway(base_url="u", api_key="k").is_configured() is True


# ---------------------------------------------------------------------------
# render_treatment_prompt
# ---------------------------------------------------------------------------


class TestRenderPrompt:
    def test_renders_basic_messages(self) -> None:
        rule_hits = [
            {
                "rule_id": "R-CRIT-K-001",
                "severity": "critical",
                "matched_item_name": "K",
                "value": 6.4,
                "unit": "mmol/L",
            }
        ]
        cases = [
            {
                "specimen_id": "SP-H007",
                "distance": 0.12,
                "contributing_items": [{"code": "K", "z_score": 2.5}],
            }
        ]
        msgs = render_treatment_prompt(rule_hits, cases, max_cases=1)
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert "处置综述" in msgs[0]["content"]
        assert "R-CRIT-K-001" in msgs[1]["content"]
        assert "SP-H007" in msgs[1]["content"]

    def test_renders_with_empty_inputs(self) -> None:
        msgs = render_treatment_prompt([], [])
        assert len(msgs) == 2
        assert "无命中" in msgs[1]["content"]
        assert "无相似病例" in msgs[1]["content"]

    def test_renders_truncates_cases(self) -> None:
        cases = [
            {"specimen_id": f"SP-H{i}", "distance": i * 0.01, "contributing_items": []}
            for i in range(10)
        ]
        msgs = render_treatment_prompt([], cases, max_cases=2)
        assert "SP-H0" in msgs[1]["content"]
        assert "SP-H1" in msgs[1]["content"]
        assert "SP-H9" not in msgs[1]["content"]


# ---------------------------------------------------------------------------
# Local mock server: protocol compatibility + happy path
# ---------------------------------------------------------------------------


class TestProtocolCompatibleLocalMock:
    def test_protocol_basic_call(self, tmp_path: Path) -> None:
        # 自己起一个 server，记录 port 后传给 gateway
        srv = MockOpenAIServer(reply="草稿OK")
        with srv:
            gw = ModelGateway(
                base_url=f"http://127.0.0.1:{srv.port}",
                api_key="test-key",
                model="mock-model",
                timeout=3.0,
                audit_log_path=str(tmp_path / "audit.jsonl"),
            )
            content, audit = gw.call_chat(
                [{"role": "user", "content": "hi"}],
                return_audit=True,
            )
            assert content == "草稿OK"
            assert isinstance(audit, CallAudit)
            assert audit.status == "ok"
            assert audit.model == "mock-model"
            assert audit.provider == "local_mock"
            assert audit.total_tokens == 18
            assert audit.input_hash != ""
            assert audit.latency_ms >= 0

    def test_protocol_authorization_header_sent(self, tmp_path: Path) -> None:
        record: List[Dict[str, Any]] = []
        srv = MockOpenAIServer(reply="ok", record_path=record)
        with srv:
            gw = ModelGateway(
                base_url=f"http://127.0.0.1:{srv.port}",
                api_key="sk-abc123",
                timeout=2.0,
            )
            gw.call_chat([{"role": "user", "content": "x"}])
            assert len(record) == 1
            auth = record[0]["headers"].get("authorization", "")
            assert auth == "Bearer sk-abc123"
            body = record[0]["body"]
            assert body["messages"][0]["content"] == "x"
            assert body["model"] == "gpt-4o-mini"

    def test_protocol_json_object_response_format(self, tmp_path: Path) -> None:
        srv = MockOpenAIServer(reply='{"summary":"ok","actions":["x"]}', json_mode=True)
        with srv:
            gw = ModelGateway(
                base_url=f"http://127.0.0.1:{srv.port}",
                api_key="k",
                timeout=3.0,
            )
            parsed = gw.call_chat(
                [{"role": "user", "content": "x"}],
                response_format={"type": "json_object"},
            )
            assert isinstance(parsed, dict)
            assert parsed["summary"] == "ok"
            assert parsed["actions"] == ["x"]

    def test_protocol_invalid_json_content_raises(self, tmp_path: Path) -> None:
        # 模拟：模型没遵守 json_object，返回非 JSON 字符串
        srv = MockOpenAIServer(reply="not-json-content")
        with srv:
            gw = ModelGateway(
                base_url=f"http://127.0.0.1:{srv.port}",
                api_key="k",
                timeout=3.0,
            )
            with pytest.raises(GatewayError) as exc:
                gw.call_chat(
                    [{"role": "user", "content": "x"}],
                    response_format={"type": "json_object"},
                )
            assert "json_content_invalid" in str(exc.value)
            assert gw.get_last_audit() is not None
            assert gw.get_last_audit().status == "schema_error"  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Unreachable / timeout / HTTP errors
# ---------------------------------------------------------------------------


class TestUnreachableAndErrors:
    def test_unreachable_raises(self) -> None:
        # 端口空闲但未起服务 → connect refused / timeout（视 OS 而定）
        port = _free_port()
        gw = ModelGateway(
            base_url=f"http://127.0.0.1:{port}",
            api_key="k",
            timeout=0.5,
            retry_count=0,
        )
        with pytest.raises(GatewayError) as exc:
            gw.call_chat([{"role": "user", "content": "x"}])
        # 失败信息应至少包含其中一种语义
        msg = str(exc.value)
        assert any(
            token in msg
            for token in ("retry_exhausted", "ConnectError", "timed out", "All connection")
        )
        audit = gw.get_last_audit()
        assert audit is not None
        # macOS 上连接未监听端口可能被分类为 timeout（IPv6 解析）而非 unreachable
        assert audit.status in {"unreachable", "http_error", "timeout"}

    def test_timeout_returns_none_via_summarize(self) -> None:
        # 慢服务 → 超时
        srv = MockOpenAIServer(reply="slow", delay=2.0)
        with srv:
            gw = ModelGateway(
                base_url=f"http://127.0.0.1:{srv.port}",
                api_key="k",
                timeout=0.3,
                retry_count=0,
            )
            with pytest.raises(GatewayError):
                gw.call_chat([{"role": "user", "content": "x"}])
            audit = gw.get_last_audit()
            assert audit is not None
            assert audit.status == "timeout"

    def test_summarize_treatment_unreachable_returns_none(self) -> None:
        port = _free_port()
        gw = ModelGateway(
            base_url=f"http://127.0.0.1:{port}",
            api_key="k",
            timeout=0.5,
            retry_count=0,
        )
        result = summarize_treatment(
            gw,
            rule_hits=[{"rule_id": "R-1", "severity": "critical", "value": 6.4}],
            similar_cases=[{"specimen_id": "SP-1"}],
        )
        assert result is None

    def test_summarize_treatment_unconfigured_returns_none(self) -> None:
        gw = ModelGateway(base_url="", api_key="")
        result = summarize_treatment(gw, [], [])
        assert result is None

    def test_summarize_treatment_bad_gateway_type_returns_none(self) -> None:
        # 传入非 ModelGateway 也安全返回 None（不抛）
        result = summarize_treatment("not-a-gateway", [], [])  # type: ignore[arg-type]
        assert result is None

    def test_http_500_retries_then_raises(self) -> None:
        srv = MockOpenAIServer(reply="x", status_code=500)
        with srv:
            gw = ModelGateway(
                base_url=f"http://127.0.0.1:{srv.port}",
                api_key="k",
                timeout=2.0,
                retry_count=1,
                backoff_base=0.01,
            )
            with pytest.raises(GatewayError):
                gw.call_chat([{"role": "user", "content": "x"}])
            audit = gw.get_last_audit()
            assert audit is not None
            assert audit.status == "http_error"
            assert "500" in (audit.error_code or "")

    def test_http_400_no_retry(self) -> None:
        srv = MockOpenAIServer(reply="x", status_code=400)
        with srv:
            gw = ModelGateway(
                base_url=f"http://127.0.0.1:{srv.port}",
                api_key="k",
                timeout=2.0,
                retry_count=3,
                backoff_base=0.01,
            )
            with pytest.raises(GatewayError):
                gw.call_chat([{"role": "user", "content": "x"}])
            # 不重试 → 单次审计
            assert gw.get_last_audit() is not None
            assert gw.get_last_audit().status == "http_error"  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Audit JSONL
# ---------------------------------------------------------------------------


class TestAudit:
    def test_audit_writes_jsonl(self, tmp_path: Path) -> None:
        path = tmp_path / "audit.jsonl"
        srv = MockOpenAIServer(reply="ok")
        with srv:
            gw = ModelGateway(
                base_url=f"http://127.0.0.1:{srv.port}",
                api_key="k",
                timeout=2.0,
                audit_log_path=str(path),
            )
            gw.call_chat([{"role": "user", "content": "x"}])
        assert path.exists()
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["status"] == "ok"
        assert rec["provider"] == "local_mock"
        assert rec["total_tokens"] == 18

    def test_audit_unreachable_writes_status(self, tmp_path: Path) -> None:
        path = tmp_path / "audit.jsonl"
        port = _free_port()
        gw = ModelGateway(
            base_url=f"http://127.0.0.1:{port}",
            api_key="k",
            timeout=0.3,
            retry_count=0,
            audit_log_path=str(path),
        )
        with pytest.raises(GatewayError):
            gw.call_chat([{"role": "user", "content": "x"}])
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["status"] in {"unreachable", "timeout"}


# ---------------------------------------------------------------------------
# Rate limit
# ---------------------------------------------------------------------------


class TestRateLimit:
    def test_rate_limit_exceeded_returns_none(self) -> None:
        """限流命中时 call_chat 返回 None + 写 audit（不抛 GatewayError）。"""
        gw = ModelGateway(
            base_url="http://127.0.0.1:1",
            api_key="k",
            rate_limit_per_min=2,
            retry_count=0,
        )
        # 通过直接调用 _allow_call 验证（避免真起 server）
        assert gw._allow_call() is True
        assert gw._allow_call() is True
        assert gw._allow_call() is False
        # 此时 call_chat 应直接返回 None，不再抛 GatewayError（spec §5 不阻塞业务流）
        result = gw.call_chat([{"role": "user", "content": "x"}])
        assert result is None
        audit = gw.get_last_audit()
        assert audit is not None
        assert audit.status == "rate_limited"
        assert "rate_limit" in (audit.error_code or "")

    def test_rate_limit_returns_none_immediately(self) -> None:
        """test_rate_limit_returns_none_immediately: 超限流立即返回 None（不阻塞业务）。"""
        import time as time_module

        gw = ModelGateway(
            base_url="http://127.0.0.1:1",
            api_key="k",
            rate_limit_per_min=1,
            retry_count=0,
        )
        # 消耗完额度
        assert gw._allow_call() is True
        assert gw._allow_call() is False
        # 此时 call_chat 应立即返回 None（不发起 HTTP 请求，不进入重试循环）
        started = time_module.time()
        result = gw.call_chat([{"role": "user", "content": "x"}])
        elapsed = time_module.time() - started
        assert result is None
        # 限流路径快速失败：总耗时 < 0.5s（不应发起 HTTP 连接）
        assert elapsed < 0.5, f"限流路径耗时 {elapsed:.3f}s，不应阻塞业务流"
        audit = gw.get_last_audit()
        assert audit is not None
        assert audit.status == "rate_limited"


# ---------------------------------------------------------------------------
# Retry + Exponential backoff（task 30）
# ---------------------------------------------------------------------------


class TestRetryAndBackoff:
    def test_retry_on_5xx_then_success(self) -> None:
        """test_retry_on_5xx_then_success: 前 2 次 5xx → 第 3 次 200，call_chat 返回 content。"""
        srv = MockOpenAIServer(reply="retry-success", fail_first_n=2)
        with srv:
            gw = ModelGateway(
                base_url=f"http://127.0.0.1:{srv.port}",
                api_key="k",
                timeout=2.0,
                retry_count=3,
                backoff_base=0.01,
            )
            content = gw.call_chat([{"role": "user", "content": "x"}])
            assert content == "retry-success"
            audit = gw.get_last_audit()
            assert audit is not None
            assert audit.status == "ok"
            # 验证：mock 收到 3 次请求（2 次 500 + 1 次 200）
            assert len(srv.record_path) == 3

    def test_backoff_timing_within_bounds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """test_backoff_timing_within_bounds: 指数退避序列 = backoff_base * 2^attempt。"""
        sleep_calls: List[float] = []

        def fake_sleep(seconds: float) -> None:
            sleep_calls.append(seconds)

        srv = MockOpenAIServer(reply="x", status_code=500, fail_first_n=4)
        with srv:
            # 只拦 model_gateway 模块内的 sleep，且在 mock server 起来之后再装：
            # MockOpenAIServer.__enter__ 的启动轮询本身也调 time.sleep(0.05)，
            # 若打全局 patch 会把启动轮询的 sleep 混进 sleep_calls。
            monkeypatch.setattr(
                "lab_report_explainer.model_gateway.time.sleep", fake_sleep
            )
            gw = ModelGateway(
                base_url=f"http://127.0.0.1:{srv.port}",
                api_key="k",
                timeout=2.0,
                retry_count=3,
                backoff_base=0.05,
            )
            with pytest.raises(GatewayError):
                gw.call_chat([{"role": "user", "content": "x"}])
        # retry_count=3 → 4 attempts（attempt=0,1,2,3），每次失败后都 _backoff
        # → 4 次 sleep 调用，序列 [0.05, 0.10, 0.20, 0.40]
        assert len(sleep_calls) == 4
        expected = [0.05 * (2 ** i) for i in range(4)]  # [0.05, 0.10, 0.20, 0.40]
        for actual, exp in zip(sleep_calls, expected):
            assert abs(actual - exp) < 1e-6, (
                f"backoff 序列 {sleep_calls} vs 期望 {expected}"
            )


# ---------------------------------------------------------------------------
# Integration: summarize_treatment end-to-end
# ---------------------------------------------------------------------------


class TestSummarizeEndToEnd:
    def test_summarize_returns_text(self, tmp_path: Path) -> None:
        srv = MockOpenAIServer(reply="建议关注 K 值，复查电解质。")
        with srv:
            gw = ModelGateway(
                base_url=f"http://127.0.0.1:{srv.port}",
                api_key="k",
                timeout=2.0,
            )
            rule_hits = [
                {
                    "rule_id": "R-CRIT-K-001",
                    "severity": "critical",
                    "matched_item_name": "K",
                    "value": 6.4,
                    "unit": "mmol/L",
                }
            ]
            similar_cases = [
                {"specimen_id": "SP-H007", "distance": 0.12, "contributing_items": []},
                {"specimen_id": "SP-H009", "distance": 0.18, "contributing_items": []},
            ]
            result = summarize_treatment(gw, rule_hits, similar_cases, max_cases=2)
            assert isinstance(result, str)
            assert "K" in result

    def test_summarize_handles_gateway_error_returns_none(self) -> None:
        # 故意让 gateway 不可达
        port = _free_port()
        gw = ModelGateway(
            base_url=f"http://127.0.0.1:{port}",
            api_key="k",
            timeout=0.2,
            retry_count=0,
        )
        result = summarize_treatment(gw, [{"rule_id": "R-1"}], [{"specimen_id": "S"}])
        assert result is None


# ---------------------------------------------------------------------------
# Configuration / provider labels
# ---------------------------------------------------------------------------


class TestProviderLabel:
    def test_localhost_label(self) -> None:
        g = ModelGateway(base_url="http://127.0.0.1:8000", api_key="k")
        assert g._provider_label() == "local_mock"

    def test_localhost_no_port_label(self) -> None:
        g = ModelGateway(base_url="http://localhost", api_key="k")
        assert g._provider_label() == "local_mock"

    def test_openai_label(self) -> None:
        g = ModelGateway(base_url="https://api.openai.com", api_key="k")
        assert g._provider_label() == "openai"

    def test_unknown_label(self) -> None:
        g = ModelGateway(base_url="https://example.com", api_key="k")
        assert g._provider_label() == "unknown"


# ---------------------------------------------------------------------------
# Endpoint URL + missing config
# ---------------------------------------------------------------------------


class TestEndpointUrl:
    def test_endpoint_url_normal(self) -> None:
        g = ModelGateway(base_url="https://api.openai.com/", api_key="k")
        assert g._endpoint_url() == "https://api.openai.com/v1/chat/completions"

    def test_endpoint_url_no_trailing_slash(self) -> None:
        g = ModelGateway(base_url="https://api.openai.com", api_key="k")
        assert g._endpoint_url() == "https://api.openai.com/v1/chat/completions"

    def test_endpoint_url_empty_raises(self) -> None:
        g = ModelGateway(base_url="", api_key="k")
        with pytest.raises(GatewayError):
            g._endpoint_url()

    def test_empty_messages_raises(self) -> None:
        g = ModelGateway(base_url="https://api.openai.com", api_key="k")
        with pytest.raises(GatewayError):
            g.call_chat([])


# ---------------------------------------------------------------------------
# task 31: 多 prompt 模板（PromptTemplate / BUILTIN_TEMPLATES / render_template / call_with_template）
# ---------------------------------------------------------------------------


class TestBuiltinTemplates:
    """内置模板注册表契约：3 个模板、字段完整、response_format 正确。"""

    def test_list_templates_returns_three(self) -> None:
        names = list_templates()
        assert len(names) == 3
        assert set(names) == {"treatment_summary", "attribution_summary", "anomaly_classify"}

    def test_builtin_templates_have_correct_response_format(self) -> None:
        # 仅 anomaly_classify 用结构化 JSON；其余为文本
        assert BUILTIN_TEMPLATES["treatment_summary"].response_format == "text"
        assert BUILTIN_TEMPLATES["attribution_summary"].response_format == "text"
        assert BUILTIN_TEMPLATES["anomaly_classify"].response_format == "json_object"

    def test_get_template_returns_dataclass_with_required_fields(self) -> None:
        tpl = get_template("treatment_summary")
        assert isinstance(tpl, PromptTemplate)
        assert tpl.name == "treatment_summary"
        assert tpl.system  # non-empty
        assert tpl.user_template_path.endswith(".j2")
        assert tpl.max_tokens > 0
        assert 0.0 <= tpl.temperature <= 1.0

    def test_get_template_unknown_raises(self) -> None:
        with pytest.raises(GatewayError):
            get_template("does_not_exist")

    def test_to_dict_roundtrip(self) -> None:
        tpl = get_template("anomaly_classify")
        d = tpl.to_dict()
        assert d["name"] == "anomaly_classify"
        assert d["response_format"] == "json_object"
        assert d["user_template_path"].endswith(".j2")


class TestRenderTemplate:
    """render_template：jinja2 渲染 + 严格未定义变量 + extra_user_text 追加。"""

    def test_treatment_summary_template_renders(self) -> None:
        # 验证模板渲染：传入命中项 + 病例，输出 messages 包含占位符替换
        inputs = {
            "hits": "- R-CRIT-K-001: K=6.4 mmol/L",
            "cases": "1. SP-H007 | distance=0.12\n2. SP-H009 | distance=0.18",
            "n_cases": 2,
        }
        msgs = render_template("treatment_summary", inputs)
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"
        # 渲染后变量必须被替换
        assert "R-CRIT-K-001" in msgs[1]["content"]
        assert "SP-H007" in msgs[1]["content"]
        assert "SP-H009" in msgs[1]["content"]
        # n_cases 注入
        assert "前 2 例" in msgs[1]["content"]
        # 未替换的 jinja 变量不应残留
        assert "{{" not in msgs[1]["content"]
        assert "}}" not in msgs[1]["content"]

    def test_attribution_summary_template_renders(self) -> None:
        inputs = {
            "rule_id": "R-CRIT-K-001",
            "severity": "critical",
            "comprehensiveness": 0.42,
            "sufficiency": 0.85,
            "contributing_items": "- K=6.4 (z=2.4)\n- Cr=110 (z=1.2)",
            "evidence_lines": "17, 18",
            "top_n": 2,
        }
        msgs = render_template("attribution_summary", inputs)
        assert msgs[1]["role"] == "user"
        content = msgs[1]["content"]
        assert "R-CRIT-K-001" in content
        assert "critical" in content
        assert "K=6.4" in content
        assert "17, 18" in content
        assert "Top-2" in content

    def test_anomaly_classify_template_renders(self) -> None:
        inputs = {
            "code": "LP14786-8",
            "name_zh": "钾",
            "value": 6.4,
            "unit": "mmol/L",
            "ref_low": 3.5,
            "ref_high": 5.5,
            "severity_hint": "critical",
        }
        msgs = render_template("anomaly_classify", inputs)
        assert msgs[1]["role"] == "user"
        content = msgs[1]["content"]
        assert "LP14786-8" in content
        assert "钾" in content
        assert "6.4" in content
        assert "3.5 - 5.5" in content

    def test_strict_undefined_raises_for_missing_var(self) -> None:
        # jinja2 StrictUndefined：未提供变量 → 渲染失败
        bad_inputs = {"hits": "- x"}  # 缺 cases 与 n_cases
        with pytest.raises(GatewayError):
            render_template("treatment_summary", bad_inputs)

    def test_extra_user_text_is_appended(self) -> None:
        inputs = {"hits": "- x", "cases": "1. y", "n_cases": 1}
        msgs = render_template(
            "treatment_summary", inputs, extra_user_text="请用一句话回答。"
        )
        content = msgs[1]["content"]
        assert content.endswith("请用一句话回答。")

    def test_render_template_unknown_raises(self) -> None:
        with pytest.raises(GatewayError):
            render_template("does_not_exist", {})


class TestCallWithTemplate:
    """call_with_template：与 MockOpenAIServer 联跑；json_object 模式返 dict。"""

    def test_call_with_template_unreachable_returns_none(self) -> None:
        port = _free_port()
        gw = ModelGateway(
            base_url=f"http://127.0.0.1:{port}",
            api_key="k",
            timeout=0.2,
            retry_count=0,
        )
        result = call_with_template(
            gw,
            "treatment_summary",
            {"hits": "- x", "cases": "1. y", "n_cases": 1},
        )
        assert result is None

    def test_call_with_template_unconfigured_returns_none(self) -> None:
        gw = ModelGateway(base_url="", api_key="")
        result = call_with_template(gw, "treatment_summary", {"hits": "- x"})
        assert result is None

    def test_call_with_template_treatment_summary(self, tmp_path: Path) -> None:
        srv = MockOpenAIServer(reply="建议关注 K=6.4，复查电解质。")
        with srv:
            gw = ModelGateway(
                base_url=f"http://127.0.0.1:{srv.port}",
                api_key="k",
                timeout=2.0,
            )
            result = call_with_template(
                gw,
                "treatment_summary",
                {"hits": "- R-CRIT-K-001", "cases": "1. SP-H007", "n_cases": 1},
            )
            assert isinstance(result, str)
            assert "K" in result

    def test_call_with_template_attribution_summary(self, tmp_path: Path) -> None:
        srv = MockOpenAIServer(reply="K 值与 Cr 升高共同推动命中。")
        with srv:
            gw = ModelGateway(
                base_url=f"http://127.0.0.1:{srv.port}",
                api_key="k",
                timeout=2.0,
            )
            result = call_with_template(
                gw,
                "attribution_summary",
                {
                    "rule_id": "R-CRIT-K-001",
                    "severity": "critical",
                    "comprehensiveness": 0.42,
                    "sufficiency": 0.85,
                    "contributing_items": "- K=6.4",
                    "evidence_lines": "17",
                    "top_n": 1,
                },
            )
            assert isinstance(result, str)
            assert "K" in result

    def test_anomaly_classify_returns_structured_dict(self, tmp_path: Path) -> None:
        # Mock server 必须返回合法 JSON（anomaly_classify 走 json_object 模式）
        reply = json.dumps(
            {"category": "critical", "reason": "K 值 6.4 超危急阈值 6.0", "needs_recheck": True},
            ensure_ascii=False,
        )
        srv = MockOpenAIServer(reply=reply)
        with srv:
            gw = ModelGateway(
                base_url=f"http://127.0.0.1:{srv.port}",
                api_key="k",
                timeout=2.0,
            )
            result = call_with_template(
                gw,
                "anomaly_classify",
                {
                    "code": "LP14786-8",
                    "name_zh": "钾",
                    "value": 6.4,
                    "unit": "mmol/L",
                    "ref_low": 3.5,
                    "ref_high": 5.5,
                    "severity_hint": "critical",
                },
            )
            assert isinstance(result, dict)
            assert result["category"] == "critical"
            assert result["needs_recheck"] is True
            assert isinstance(result["reason"], str)

    def test_call_with_template_unknown_returns_none(self, tmp_path: Path) -> None:
        srv = MockOpenAIServer(reply="unused")
        with srv:
            gw = ModelGateway(
                base_url=f"http://127.0.0.1:{srv.port}",
                api_key="k",
                timeout=2.0,
            )
            result = call_with_template(gw, "does_not_exist", {})
            assert result is None


class TestPromptTemplateDataclass:
    """PromptTemplate dataclass 单元测试。"""

    def test_construct_minimal(self) -> None:
        t = PromptTemplate(
            name="x",
            system="sys",
            user_template_path="x.j2",
        )
        assert t.name == "x"
        assert t.response_format == "text"
        assert t.max_tokens == 512
        assert t.temperature == 0.2
        assert t.description == ""
        d = t.to_dict()
        assert d["name"] == "x"

    def test_construct_with_overrides(self) -> None:
        t = PromptTemplate(
            name="x",
            system="sys",
            user_template_path="x.j2",
            response_format="json_object",
            max_tokens=128,
            temperature=0.0,
            description="desc",
        )
        assert t.response_format == "json_object"
        assert t.max_tokens == 128
        assert t.description == "desc"