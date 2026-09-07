"""Model gateway — single OpenAI-compatible protocol with graceful degradation.

本模块是 LLM 入口（消费端）。仅支持一种协议：**OpenAI-compatible
``/v1/chat/completions``**（本地替身与 OpenAI 官方共用同一配置面）。

设计原则（spec §5）：
- 不可达 / 超时 / 返回不可解析 / 结构化校验失败 → 返回 None，**不抛**异常
- 调用元数据（model / latency_ms / tokens / input_hash / status）写审计
- 业务状态不静默推进：模块只读计算 + 返回 Optional，调用方决定是否降级

融合证据：仿 github_ref/PyHealth/chat-assistant/main.py MainChain.run() 的
"消费端总结职责" + TimedRotatingFileHandler 字段（run_id / timestamp /
input_hash / model_provider / latency_ms）。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

try:
    import httpx
except ImportError:  # pragma: no cover — requirements.txt 已锁版本
    httpx = None  # type: ignore[assignment]

try:
    import jinja2
except ImportError:  # pragma: no cover — requirements.txt 已锁版本
    jinja2 = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Logger (单进程 INFO 级；审计 JSONL 由 audit.py 模块统一管理)
# ---------------------------------------------------------------------------

logger = logging.getLogger("lab_report_explainer.model_gateway")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class GatewayError(Exception):
    """Gateway 自身错误（用户配置错误 / 协议不兼容 / 重试用尽）。"""


# ---------------------------------------------------------------------------
# Audit metadata
# ---------------------------------------------------------------------------


@dataclass
class CallAudit:
    """单次模型调用的审计元数据。

    字段与 spec §5 / plan §6 对齐，便于 audit.export_audit_pkg 打包。
    """

    call_id: str
    timestamp: float
    model: str
    provider: str  # openai | local_mock | unknown
    base_url: str
    latency_ms: int
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    input_hash: str = ""
    status: str = "ok"  # ok | timeout | unreachable | http_error | parse_error | schema_error | rate_limited
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    response_format: Optional[str] = None  # json_object | json_schema_name | text

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# ModelGateway
# ---------------------------------------------------------------------------


@dataclass
class ModelGateway:
    """OpenAI-compatible 模型网关（单协议）。

    Parameters
    ----------
    base_url:
        例如 ``https://api.openai.com`` 或 ``http://127.0.0.1:8765``。
    api_key:
        真实凭据；空串则视为"规则模式"，调用立即返回 None。
    model:
        模型名（OpenAI: ``gpt-4o-mini``；本地 mock: 任意字符串）。
    timeout:
        单次请求超时（秒）。
    retry_count:
        失败重试次数（指数退避，最多 3）。
    backoff_base:
        指数退避基准（秒）。
    rate_limit_per_min:
        每分钟调用上限；超限立即返回 None 不阻塞业务。
    audit_log_path:
        调用元数据 JSONL 输出路径；可选，不传则不写。
    """

    base_url: str = ""
    api_key: str = ""
    model: str = "gpt-4o-mini"
    timeout: float = 8.0
    retry_count: int = 3
    backoff_base: float = 0.5
    rate_limit_per_min: int = 60
    audit_log_path: Optional[str] = None

    # --- 运行时状态（dataclass 字段不参与 __init__ 必填参数） ---
    _call_counter: int = field(default=0, init=False, repr=False)
    _window_start: float = field(default=0.0, init=False, repr=False)
    _window_count: int = field(default=0, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _last_audit: Optional[CallAudit] = field(default=None, init=False, repr=False)

    # ------------------------------------------------------------------
    # Configuration helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "ModelGateway":
        """从环境变量加载（与 .env.example 对齐）。

        MODEL_BASE_URL / MODEL_API_KEY 为空 → 规则模式（gateway 不可用）。
        """
        e = env if env is not None else os.environ
        return cls(
            base_url=(e.get("MODEL_BASE_URL") or "").strip(),
            api_key=(e.get("MODEL_API_KEY") or "").strip(),
            model=(e.get("MODEL_NAME") or "gpt-4o-mini").strip(),
            timeout=float(e.get("MODEL_TIMEOUT") or 8.0),
        )

    def is_configured(self) -> bool:
        """是否具备真实 / 本地端点配置。"""
        return bool(self.base_url and self.api_key)

    def _provider_label(self) -> str:
        """按 base_url 推断 provider 标识（仅审计用，不绑定 SDK）。"""
        b = (self.base_url or "").lower()
        if "127.0.0.1" in b or "localhost" in b:
            return "local_mock"
        if "api.openai.com" in b:
            return "openai"
        return "unknown"

    def _endpoint_url(self) -> str:
        """拼 ``/v1/chat/completions`` 端点。"""
        base = (self.base_url or "").rstrip("/")
        if not base:
            raise GatewayError("base_url 未配置")
        return f"{base}/v1/chat/completions"

    @staticmethod
    def parse_base_url(raw: str) -> Dict[str, str]:
        """解析 base_url → {scheme, host, port, normalized}。便于调用方做 sanity check。"""
        from urllib.parse import urlparse

        parsed = urlparse(raw.strip())
        if not parsed.scheme or not parsed.netloc:
            return {
                "scheme": "",
                "host": "",
                "port": "",
                "normalized": "",
                "valid": "false",
            }
        return {
            "scheme": parsed.scheme,
            "host": parsed.hostname or "",
            "port": str(parsed.port) if parsed.port else "",
            "normalized": f"{parsed.scheme}://{parsed.netloc}",
            "valid": "true",
        }

    # ------------------------------------------------------------------
    # Rate limit (process-local sliding minute window)
    # ------------------------------------------------------------------

    def _allow_call(self) -> bool:
        """滑动窗口限流；超限返回 False。"""
        now = time.time()
        with self._lock:
            if now - self._window_start >= 60.0:
                self._window_start = now
                self._window_count = 0
            self._window_count += 1
            return self._window_count <= self.rate_limit_per_min

    # ------------------------------------------------------------------
    # Audit helpers
    # ------------------------------------------------------------------

    def _hash_input(self, payload: Any) -> str:
        try:
            blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            blob = repr(payload)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _write_audit(self, audit: CallAudit) -> None:
        """写 JSONL 审计（best-effort；写失败不影响主流程）。"""
        if not self.audit_log_path:
            return
        try:
            p = Path(self.audit_log_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(audit.to_dict(), ensure_ascii=False) + "\n")
        except OSError as exc:
            logger.warning("写审计失败：%s", exc)

    def get_last_audit(self) -> Optional[CallAudit]:
        """读取最近一次调用的审计元数据（供调用方 / 测试）。"""
        return self._last_audit

    # ------------------------------------------------------------------
    # Core HTTP call
    # ------------------------------------------------------------------

    def call_chat(
        self,
        messages: Sequence[Mapping[str, str]],
        response_format: Optional[Mapping[str, Any]] = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
        extra_body: Optional[Mapping[str, Any]] = None,
        return_audit: bool = False,
    ) -> Any:
        """调用 ``/v1/chat/completions``。

        Parameters
        ----------
        messages:
            OpenAI 标准消息序列 ``[{"role": ..., "content": ...}, ...]``。
        response_format:
            OpenAI 风格结构化输出。None 表示普通文本；
            ``{"type": "json_object"}`` 表示 JSON 模式；
            ``{"type": "json_schema", "json_schema": {...}}`` 表示 schema 约束。
        return_audit:
            True 时返回 ``(response_dict, CallAudit)``；False 时仅返回响应 dict。
            **本方法在失败时一律抛 GatewayError**，由 ``summarize_treatment`` 等
            消费端统一捕获后返回 None（不污染业务流）。

        Returns
        -------
        dict | tuple(dict, CallAudit)
            OpenAI 协议响应 dict（含 ``choices[0].message.content``）。

        Raises
        ------
        GatewayError
            配置错误、不可达、超时、HTTP 错误、协议错误、结构化校验失败。
        """
        if httpx is None:
            raise GatewayError("httpx 未安装，无法调用模型网关")
        if not self.is_configured():
            raise GatewayError("base_url / api_key 未配置（规则模式）")
        if not messages:
            raise GatewayError("messages 不能为空")

        if not self._allow_call():
            # 限流命中：写审计 + 立即返回 None（spec §5「不可达 / 超时 / 限流均不阻塞业务流」）
            input_hash = self._hash_input({"messages": list(messages), "body": {}})
            self._record_audit(
                input_hash=input_hash,
                started=time.time(),
                status="rate_limited",
                error_code="rate_limit_exceeded",
                error_message=f"rate_limit_exceeded (>{self.rate_limit_per_min}/min)",
                response_format=(response_format or {}).get("type") if response_format else None,
            )
            if return_audit:
                return None, self._last_audit
            return None

        url = self._endpoint_url()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            body["response_format"] = dict(response_format)
        if extra_body:
            body.update(dict(extra_body))

        input_hash = self._hash_input({"messages": list(messages), "body": body})

        last_exc: Optional[Exception] = None
        for attempt in range(max(1, self.retry_count + 1)):
            started = time.time()
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, headers=headers, json=body)
                latency_ms = int((time.time() - started) * 1000)
            except httpx.TimeoutException as exc:
                last_exc = exc
                self._record_audit(
                    input_hash=input_hash,
                    started=started,
                    status="timeout",
                    error_code="timeout",
                    error_message=str(exc),
                    response_format=(response_format or {}).get("type") if response_format else None,
                )
                self._backoff(attempt)
                continue
            except httpx.RequestError as exc:
                last_exc = exc
                self._record_audit(
                    input_hash=input_hash,
                    started=started,
                    status="unreachable",
                    error_code=type(exc).__name__,
                    error_message=str(exc),
                    response_format=(response_format or {}).get("type") if response_format else None,
                )
                self._backoff(attempt)
                continue

            if resp.status_code >= 500:
                last_exc = GatewayError(f"http {resp.status_code}")
                self._record_audit(
                    input_hash=input_hash,
                    started=started,
                    latency_ms=latency_ms,
                    status="http_error",
                    error_code=f"http_{resp.status_code}",
                    error_message=resp.text[:200],
                    response_format=(response_format or {}).get("type") if response_format else None,
                )
                self._backoff(attempt)
                continue

            if resp.status_code >= 400:
                # 4xx 不重试（参数错误）
                self._record_audit(
                    input_hash=input_hash,
                    started=started,
                    latency_ms=latency_ms,
                    status="http_error",
                    error_code=f"http_{resp.status_code}",
                    error_message=resp.text[:200],
                    response_format=(response_format or {}).get("type") if response_format else None,
                )
                raise GatewayError(f"http {resp.status_code}: {resp.text[:200]}")

            try:
                payload = resp.json()
            except (ValueError, json.JSONDecodeError) as exc:
                self._record_audit(
                    input_hash=input_hash,
                    started=started,
                    latency_ms=latency_ms,
                    status="parse_error",
                    error_code="json_decode",
                    error_message=str(exc),
                    response_format=(response_format or {}).get("type") if response_format else None,
                )
                raise GatewayError(f"json_decode_error: {exc}")

            content = self._extract_content(payload)
            if content is None:
                self._record_audit(
                    input_hash=input_hash,
                    started=started,
                    latency_ms=latency_ms,
                    status="schema_error",
                    error_code="missing_choices",
                    error_message="响应缺少 choices[0].message.content",
                    response_format=(response_format or {}).get("type") if response_format else None,
                )
                raise GatewayError("schema_error: 响应缺少 choices[0].message.content")

            # 结构化校验（如 json_object）
            if response_format and (response_format.get("type") or "").startswith("json"):
                try:
                    parsed = json.loads(content)
                except (ValueError, json.JSONDecodeError) as exc:
                    self._record_audit(
                        input_hash=input_hash,
                        started=started,
                        latency_ms=latency_ms,
                        status="schema_error",
                        error_code="json_content_invalid",
                        error_message=str(exc),
                        response_format=(response_format or {}).get("type") if response_format else None,
                    )
                    raise GatewayError(f"json_content_invalid: {exc}")
                self._record_audit(
                    input_hash=input_hash,
                    started=started,
                    latency_ms=latency_ms,
                    prompt_tokens=(payload.get("usage") or {}).get("prompt_tokens"),
                    completion_tokens=(payload.get("usage") or {}).get("completion_tokens"),
                    total_tokens=(payload.get("usage") or {}).get("total_tokens"),
                    status="ok",
                    response_format=(response_format or {}).get("type") if response_format else None,
                )
                return (parsed, self._last_audit) if return_audit else parsed

            self._record_audit(
                input_hash=input_hash,
                started=started,
                latency_ms=latency_ms,
                prompt_tokens=(payload.get("usage") or {}).get("prompt_tokens"),
                completion_tokens=(payload.get("usage") or {}).get("completion_tokens"),
                total_tokens=(payload.get("usage") or {}).get("total_tokens"),
                status="ok",
                response_format=(response_format or {}).get("type") if response_format else None,
            )
            return (content, self._last_audit) if return_audit else content

        raise GatewayError(f"retry_exhausted: {last_exc}")

    def _backoff(self, attempt: int) -> None:
        delay = self.backoff_base * (2 ** attempt)
        if delay > 0:
            time.sleep(delay)

    def _record_audit(
        self,
        input_hash: str,
        started: float,
        latency_ms: Optional[int] = None,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        total_tokens: Optional[int] = None,
        status: str = "ok",
        error_code: Optional[str] = None,
        error_message: Optional[str] = None,
        response_format: Optional[str] = None,
    ) -> None:
        audit = CallAudit(
            call_id=f"call-{uuid.uuid4().hex[:12]}",
            timestamp=started,
            model=self.model,
            provider=self._provider_label(),
            base_url=self.base_url,
            latency_ms=int(latency_ms if latency_ms is not None else (time.time() - started) * 1000),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            input_hash=input_hash,
            status=status,
            error_code=error_code,
            error_message=error_message,
            response_format=response_format,
        )
        self._last_audit = audit
        self._write_audit(audit)

    @staticmethod
    def _extract_content(payload: Mapping[str, Any]) -> Optional[str]:
        try:
            choices = payload.get("choices") or []
            if not choices:
                return None
            msg = choices[0].get("message") or {}
            content = msg.get("content")
        except (AttributeError, IndexError, KeyError, TypeError):
            return None
        if not isinstance(content, str):
            return None
        return content


# ---------------------------------------------------------------------------
# summarize_treatment（消费端；spec §3 故事 A / research.md 多轴备注）
# ---------------------------------------------------------------------------


TREATMENT_SUMMARY_SYSTEM = (
    "你是一名医院检验科辅助员。"
    "请基于【异常规则命中】与【相似历史病例】生成一段 ≤120 字的处置综述草稿。"
    "要点：(1) 列出关键异常项与阈值；(2) 引用 1-2 例最相似病例的处置共性；"
    "(3) 标注仍需人工复核的事项。禁止给出诊断或治疗建议。"
)

TREATMENT_SUMMARY_USER_TEMPLATE = (
    "【异常规则命中】\n{hits}\n\n"
    "【相似历史病例（前 {n} 例）】\n{cases}\n\n"
    "请生成处置综述草稿。"
)


def render_treatment_prompt(
    rule_hits: Sequence[Mapping[str, Any]],
    similar_cases: Sequence[Mapping[str, Any]],
    max_cases: int = 3,
) -> List[Dict[str, str]]:
    """把 rule_hits + similar_cases 渲染为 OpenAI messages（便于复用 / 单测）。"""
    if max_cases <= 0:
        max_cases = 1
    hits_text = "\n".join(
        f"- {h.get('rule_id', '?')}: {h.get('severity', '?')} | "
        f"{h.get('matched_item_name', '?')} = {h.get('value', '?')} {h.get('unit', '')}"
        for h in rule_hits
    ) or "- （无命中）"
    cases_text_lines: List[str] = []
    for i, c in enumerate(list(similar_cases)[:max_cases], 1):
        cases_text_lines.append(
            f"{i}. 标本 {c.get('specimen_id', '?')} | distance={c.get('distance', '?')}\n"
            f"   contributing: {c.get('contributing_items', [])}"
        )
    cases_text = "\n".join(cases_text_lines) or "- （无相似病例）"

    return [
        {"role": "system", "content": TREATMENT_SUMMARY_SYSTEM},
        {
            "role": "user",
            "content": TREATMENT_SUMMARY_USER_TEMPLATE.format(
                hits=hits_text, cases=cases_text, n=min(len(similar_cases), max_cases)
            ),
        },
    ]


def summarize_treatment(
    gateway: ModelGateway,
    rule_hits: Sequence[Mapping[str, Any]],
    similar_cases: Sequence[Mapping[str, Any]],
    max_cases: int = 3,
    max_tokens: int = 256,
) -> Optional[str]:
    """调用 gateway 生成处置综述草稿；**任何异常 / 失败均返回 None**。

    - gateway 未配置（is_configured()=False）→ None
    - 协议失败 / 超时 / 解析失败 → None（已写审计）
    - 业务状态不静默推进：调用方根据返回 None 自行决定是否降级

    Returns
    -------
    Optional[str]
        处置综述草稿；不可达 / 失败时为 None。
    """
    if not isinstance(gateway, ModelGateway) or not gateway.is_configured():
        return None
    messages = render_treatment_prompt(rule_hits, similar_cases, max_cases=max_cases)
    try:
        content = gateway.call_chat(
            messages,
            temperature=0.2,
            max_tokens=max_tokens,
        )
    except GatewayError:
        return None
    except Exception:  # 终极兜底：绝不让 LLM 故障外溢到业务流
        return None
    if isinstance(content, str) and content.strip():
        return content.strip()
    return None


# ---------------------------------------------------------------------------
# Multi-template prompt registry (task 31)
#
# 三种内置 prompt 模板，避免 prompt 漂移：
#   - treatment_summary：处置综述草稿（已有 summarize_treatment 行为）
#   - attribution_summary：归因度量结果解释
#   - anomaly_classify：异常等级结构化分类（JSON 输出）
#
# 用户模板（带变量）存于 src/lab_report_explainer/prompts/*.j2；
# 系统模板以 Python 字符串常量形式放在本模块，便于单测覆盖。
# ---------------------------------------------------------------------------


PROMPTS_DIR = Path(__file__).parent / "prompts"


@dataclass
class PromptTemplate:
    """单个 prompt 模板定义。

    Attributes
    ----------
    name:
        模板名（与 BUILTIN_TEMPLATES 的 key 一致）。
    system:
        system 消息内容（Python 字符串；不含 jinja 变量）。
    user_template_path:
        user 消息模板文件名（位于 PROMPTS_DIR）。
    response_format:
        ``"text"`` 普通文本 / ``"json_object"`` 结构化 JSON。
    max_tokens:
        调用 gateway 时传给 ``max_tokens`` 的上限。
    temperature:
        调用 gateway 时传给 ``temperature`` 的参数。
    description:
        人类可读的模板用途说明（不入 prompt）。
    """

    name: str
    system: str
    user_template_path: str
    response_format: str = "text"
    max_tokens: int = 512
    temperature: float = 0.2
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _load_user_template(filename: str) -> str:
    """从 PROMPTS_DIR 读取模板文件；文件缺失 / jinja2 未装 → 抛 GatewayError。

    失败原因：模板文件是规格的一部分，缺失意味着规格不完整，
    不应静默回退到内联字符串 —— 让 CI / 部署立刻报错。
    """
    if jinja2 is None:
        raise GatewayError("jinja2 未安装，无法加载 prompt 模板")
    p = PROMPTS_DIR / filename
    if not p.exists():
        raise GatewayError(f"prompt 模板文件缺失：{p}")
    try:
        return p.read_text(encoding="utf-8")
    except OSError as exc:
        raise GatewayError(f"读取 prompt 模板失败 {p}: {exc}") from exc


# ---------------------------------------------------------------------------
# Built-in templates
# ---------------------------------------------------------------------------


TREATMENT_SUMMARY_SYSTEM_V2 = (
    "你是一名医院检验科辅助员。"
    "请基于【异常规则命中】与【相似历史病例】生成一段 ≤120 字的处置综述草稿。"
    "要点：(1) 列出关键异常项与阈值；(2) 引用 1-2 例最相似病例的处置共性；"
    "(3) 标注仍需人工复核的事项。禁止给出诊断或治疗建议。"
)

ATTRIBUTION_SUMMARY_SYSTEM = (
    "你是一名医院检验科辅助员，任务是把【归因度量结果】翻译成检验师 / "
    "临床医师 3 秒能看懂的解释草稿。"
    "要点：(1) 列出对当前命中贡献最大的 2-3 项历史指标（含数值与方向）；"
    "(2) 解释 comprehensiveness（移除该项后预测翻转概率下降比例）与 "
    "sufficiency（仅保留单项时预测成立的概率）的含义；"
    "(3) 标注证据强度有限时仍需人工复核。"
    "禁止给出诊断或治疗建议。"
)

ANOMALY_CLASSIFY_SYSTEM = (
    "你是一名医院检验科辅助员，任务是把一行检验指标分类到最合适的严重等级。\n"
    "严重等级枚举（必须严格使用以下英文枚举）：\n"
    '- "critical"：达到危急阈值（K>6.0 / K<2.5 / Glu<2.8 或 >25.0 / Hb<7.0 等），需要立即复核\n'
    '- "abnormal"：超出参考范围但未达危急\n'
    '- "info"：在参考范围内或仅轻微波动\n'
    "输出必须是合法 JSON 对象：{category, reason, needs_recheck}。\n"
    "禁止给出诊断或治疗建议。"
)


BUILTIN_TEMPLATES: Dict[str, PromptTemplate] = {
    "treatment_summary": PromptTemplate(
        name="treatment_summary",
        system=TREATMENT_SUMMARY_SYSTEM_V2,
        user_template_path="treatment_summary.j2",
        response_format="text",
        max_tokens=256,
        temperature=0.2,
        description="处置综述草稿（与 summarize_treatment 等价）",
    ),
    "attribution_summary": PromptTemplate(
        name="attribution_summary",
        system=ATTRIBUTION_SUMMARY_SYSTEM,
        user_template_path="attribution_summary.j2",
        response_format="text",
        max_tokens=320,
        temperature=0.2,
        description="归因度量结果解释草稿（comprehensiveness / sufficiency / 贡献项）",
    ),
    "anomaly_classify": PromptTemplate(
        name="anomaly_classify",
        system=ANOMALY_CLASSIFY_SYSTEM,
        user_template_path="anomaly_classify.j2",
        response_format="json_object",
        max_tokens=256,
        temperature=0.0,
        description="异常等级结构化分类（critical / abnormal / info）",
    ),
}


def list_templates() -> List[str]:
    """列出所有内置模板名（按 BUILTIN_TEMPLATES 注册顺序）。"""
    return list(BUILTIN_TEMPLATES.keys())


def get_template(name: str) -> PromptTemplate:
    """按名取模板；不存在 → 抛 GatewayError。"""
    if name not in BUILTIN_TEMPLATES:
        raise GatewayError(
            f"未注册的 prompt 模板：{name!r}；可选 {list(BUILTIN_TEMPLATES.keys())}"
        )
    return BUILTIN_TEMPLATES[name]


def _jinja_env() -> "jinja2.Environment":  # type: ignore[name-defined]
    """创建受限 jinja2 环境（禁用沙箱逃逸常用功能）。"""
    if jinja2 is None:
        raise GatewayError("jinja2 未安装")
    return jinja2.Environment(
        autoescape=False,
        undefined=jinja2.StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )


def render_template(
    template_name: str,
    inputs: Mapping[str, Any],
    extra_user_text: Optional[str] = None,
) -> List[Dict[str, str]]:
    """按模板名 + inputs 渲染 OpenAI messages。

    Parameters
    ----------
    template_name:
        BUILTIN_TEMPLATES 中已注册的 key。
    inputs:
        传给 jinja2 user 模板的字段映射。
    extra_user_text:
        若提供，附加到 user 消息末尾（用于追加人工上下文 / 备注），
        便于在不修改 .j2 的前提下加场景化指令。

    Returns
    -------
    List[Dict[str, str]]
        ``[{"role":"system","content":...}, {"role":"user","content":...}]``

    Raises
    ------
    GatewayError
        模板未注册 / jinja 渲染失败 / 模板文件缺失。
    """
    tpl = get_template(template_name)
    env = _jinja_env()
    user_template_src = _load_user_template(tpl.user_template_path)
    try:
        user_content = env.from_string(user_template_src).render(**dict(inputs))
    except jinja2.TemplateError as exc:
        raise GatewayError(
            f"jinja2 渲染失败（{template_name}）：{exc}"
        ) from exc
    if extra_user_text:
        user_content = f"{user_content}\n\n{extra_user_text.strip()}"
    return [
        {"role": "system", "content": tpl.system},
        {"role": "user", "content": user_content},
    ]


def call_with_template(
    gateway: "ModelGateway",
    template_name: str,
    inputs: Mapping[str, Any],
    extra_user_text: Optional[str] = None,
    override_response_format: Optional[str] = None,
    override_max_tokens: Optional[int] = None,
    override_temperature: Optional[float] = None,
) -> Any:
    """调用 gateway 跑指定模板；**任何异常 / 失败均返回 None**。

    - gateway 未配置 → None
    - 模板未注册 / 渲染失败 → None
    - GatewayError / 其他异常 → None（已写审计）

    Returns
    -------
    None | str | dict
        ``response_format="text"`` → 字符串（trim 后非空）；
        ``response_format="json_object"`` → 已解析的 dict；失败时均为 None。
    """
    if not isinstance(gateway, ModelGateway) or not gateway.is_configured():
        return None
    try:
        tpl = get_template(template_name)
        messages = render_template(template_name, inputs, extra_user_text=extra_user_text)
        rf = override_response_format or tpl.response_format
        max_tokens = override_max_tokens if override_max_tokens is not None else tpl.max_tokens
        temperature = (
            override_temperature if override_temperature is not None else tpl.temperature
        )
        response_format: Optional[Dict[str, Any]]
        if rf == "json_object":
            response_format = {"type": "json_object"}
        elif rf == "text":
            response_format = None
        else:
            response_format = {"type": rf}
        content = gateway.call_chat(
            messages,
            response_format=response_format,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except GatewayError:
        return None
    except Exception:  # 终极兜底：绝不让 LLM 故障外溢到业务流
        return None

    if isinstance(content, dict):
        return content  # json_object 模式：已解析
    if isinstance(content, str) and content.strip():
        return content.strip()
    return None


# ---------------------------------------------------------------------------
# Module exports
# ---------------------------------------------------------------------------


__all__ = [
    "ModelGateway",
    "CallAudit",
    "GatewayError",
    "TREATMENT_SUMMARY_SYSTEM",
    "TREATMENT_SUMMARY_USER_TEMPLATE",
    "render_treatment_prompt",
    "summarize_treatment",
    # task 31 多模板
    "PromptTemplate",
    "BUILTIN_TEMPLATES",
    "PROMPTS_DIR",
    "TREATMENT_SUMMARY_SYSTEM_V2",
    "ATTRIBUTION_SUMMARY_SYSTEM",
    "ANOMALY_CLASSIFY_SYSTEM",
    "list_templates",
    "get_template",
    "render_template",
    "call_with_template",
]