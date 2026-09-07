"""Audit log + audit package export for flight-check / internal review.

仿 PyHealth chat-assistant/main.py TimedRotatingFileHandler 字段定义风格：
每条审计行包含 run_id / timestamp / event / input_hash / rule_version /
model_provider / state_change，供飞检、内审、纠纷复盘追溯。

设计原则：
- 审计写入 logs/audit.jsonl（一行一条 JSON，便于 grep / awk / jq）。
- 审计内容含 input_hash（SHA-256）→ 同一份 LIS 输入多次重放结果稳定。
- export_audit_pkg() 把单次 run 的审计行打包为审计包，含 manifest.json
  （run_id / start / end / rule_version / input_hash / summary）；
  供飞检/内审现场读取 manifest 即可定位责任链。
- 审计包不在项目仓库发布（仅本地 export），由 Phase 7 清理时与 logs/*.log
  一同删除；保留 audit_pkg/.gitkeep 占位。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# 审计日志默认路径（相对项目根）；可被环境变量 LABREPORT_AUDIT_LOG 覆盖
_DEFAULT_AUDIT_LOG = Path("logs") / "audit.jsonl"

# 审计包默认导出根目录（相对项目根）
_DEFAULT_AUDIT_PKG_ROOT = Path("audit_pkg")


# ---------------------------------------------------------------------------
# 工具函数：输入哈希
# ---------------------------------------------------------------------------


def hash_input(payload: Union[str, bytes, Dict[str, Any], List[Any]]) -> str:
    """对输入 payload 计算 SHA-256 哈希（hex digest）。

    接受 str / bytes / 可序列化为 JSON 的 dict 或 list。
    dict / list 走 json.dumps(..., sort_keys=True) 保证稳定序列化。
    """
    if isinstance(payload, str):
        data = payload.encode("utf-8")
    elif isinstance(payload, (bytes, bytearray)):
        data = bytes(payload)
    else:
        # dict / list / 其它可序列化对象：sort_keys=True 保证字段顺序无关
        data = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, default=str
        ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class AuditRecord:
    """单条审计记录。

    字段（对应 JSONL 一行）：
        timestamp: ISO-8601 时间戳（秒级精度）
        run_id: 关联 run_pipeline() 的 run_id
        event: 事件类型（pipeline_start / rule_hit / state_change /
              model_call / pipeline_end / audit_pkg_exported 等）
        payload: 事件相关数据（dict / list / str / 数字）
        input_hash: 输入哈希（可空，仅在已知输入时填）
        rule_version: 规则版本（与 run_pipeline 同步）
        model_provider: 模型网关 provider（不可达时为 None）
        state_change: 状态迁移 {previous, next, action, reason}（可空）
    """

    timestamp: str
    run_id: str
    event: str
    payload: Any = None
    input_hash: Optional[str] = None
    rule_version: Optional[str] = None
    model_provider: Optional[str] = None
    state_change: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AuditManifest:
    """审计包 manifest（描述一次 run 的最小可审计信息）。"""

    run_id: str
    start_time: str
    end_time: str
    rule_version: Optional[str] = None
    input_hash: Optional[str] = None
    model_provider: Optional[str] = None
    record_count: int = 0
    summary: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 路径解析
# ---------------------------------------------------------------------------


def _resolve_audit_log_path(audit_log: Optional[Union[str, Path]] = None) -> Path:
    """解析审计日志路径：显式参数 > 环境变量 > 默认相对路径。

    返回 Path（不一定存在，调用方负责创建目录）。
    """
    if audit_log is not None:
        return Path(audit_log)
    env_path = os.environ.get("LABREPORT_AUDIT_LOG")
    if env_path:
        return Path(env_path)
    return _DEFAULT_AUDIT_LOG


# ---------------------------------------------------------------------------
# 写入审计
# ---------------------------------------------------------------------------


def write_audit(
    event: str,
    run_id: str,
    payload: Any = None,
    *,
    input_hash: Optional[str] = None,
    rule_version: Optional[str] = None,
    model_provider: Optional[str] = None,
    state_change: Optional[Dict[str, Any]] = None,
    audit_log: Optional[Union[str, Path]] = None,
    timestamp: Optional[str] = None,
) -> AuditRecord:
    """追加一条审计到 JSONL 文件。

    默认路径 logs/audit.jsonl（相对当前工作目录或项目根）。调用方可在
    audit_log 参数传绝对 / 相对路径覆盖；测试场景用 tmp_path 即可隔离。

    Returns:
        已写入的 AuditRecord。
    """
    record = AuditRecord(
        timestamp=timestamp or _iso_now(),
        run_id=run_id,
        event=event,
        payload=payload,
        input_hash=input_hash,
        rule_version=rule_version,
        model_provider=model_provider,
        state_change=state_change,
    )
    log_path = _resolve_audit_log_path(audit_log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record.to_dict(), ensure_ascii=False, default=str))
        f.write("\n")
    return record


# ---------------------------------------------------------------------------
# 读 / 校验
# ---------------------------------------------------------------------------


def read_audit_log(audit_log: Optional[Union[str, Path]] = None) -> List[AuditRecord]:
    """读取审计日志全部记录（按行 JSON 解析）。

    空文件或不存在文件返回空列表；行解析失败抛 ValueError。
    """
    log_path = _resolve_audit_log_path(audit_log)
    if not log_path.exists():
        return []
    records: List[AuditRecord] = []
    with log_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"audit log 第 {line_no} 行 JSON 解析失败: {e}"
                ) from e
            records.append(AuditRecord(**obj))
    return records


def filter_by_run_id(
    run_id: str, audit_log: Optional[Union[str, Path]] = None
) -> List[AuditRecord]:
    """按 run_id 过滤审计记录。"""
    return [r for r in read_audit_log(audit_log) if r.run_id == run_id]


# ---------------------------------------------------------------------------
# 审计包导出
# ---------------------------------------------------------------------------


def export_audit_pkg(
    out_path: Union[str, Path],
    run_id: str,
    audit_log: Optional[Union[str, Path]] = None,
    summary: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
    input_data: Optional[Union[str, bytes, Dict[str, Any], List[Any]]] = None,
    input_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """把指定 run 的审计打包为 audit_pkg/<run_id>/{audit.jsonl, manifest.json, input.json, rules_hash.txt}。

    Args:
        out_path: 审计包根目录（如 output/audit_pkg）；函数会在其下创建
                  run_id 子目录。
        run_id: 仅打包此 run_id 的审计行。
        audit_log: 审计日志路径（默认 logs/audit.jsonl）。
        summary: 可选的 summary 字符串（如 final report summary_status）。
        extra: 可选 manifest.extra 字段（如 source_path / rule_count）。
        input_data: 可选原始 LIS 输入（str / bytes / dict / list）；传入时
                    写入 input.json 的 ``original_input`` 字段，供飞检 / 内审
                    现场比对原始数据；hash 与 manifest.input_hash 校验一致。
                    不传则 input.json 仅含 ``run_id`` + ``input_hash`` 摘要。
        input_metadata: 可选 input.json 的元数据（如 ``source_path`` /
                    ``captured_at`` / ``vendor``），便于内审现场定位 LIS 文件。

    Returns:
        实际写入的审计包子目录路径（Path）。

    Raises:
        ValueError: 审计日志为空 / 不含指定 run_id 的记录；
                    input_data 传入时 hash 与 manifest.input_hash 不一致。
    """
    log_path = _resolve_audit_log_path(audit_log)
    if not log_path.exists():
        raise ValueError(f"审计日志不存在: {log_path}")
    records = filter_by_run_id(run_id, audit_log=log_path)
    if not records:
        raise ValueError(f"审计日志中无 run_id={run_id} 的记录")

    pkg_root = Path(out_path)
    pkg_dir = pkg_root / run_id
    pkg_dir.mkdir(parents=True, exist_ok=True)

    # 写 audit.jsonl（仅含指定 run_id 的记录）
    audit_jsonl = pkg_dir / "audit.jsonl"
    with audit_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False, default=str))
            f.write("\n")

    # 写 manifest.json
    timestamps = [r.timestamp for r in records]
    manifest = AuditManifest(
        run_id=run_id,
        start_time=timestamps[0],
        end_time=timestamps[-1],
        rule_version=next(
            (r.rule_version for r in records if r.rule_version), None
        ),
        input_hash=next(
            (r.input_hash for r in records if r.input_hash), None
        ),
        model_provider=next(
            (r.model_provider for r in records if r.model_provider), None
        ),
        record_count=len(records),
        summary=summary,
        extra=extra or {},
    )
    manifest_path = pkg_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, ensure_ascii=False, indent=2)

    # 写 input.json（飞检 / 内审携带的原始数据 + hash 自校）
    input_payload: Dict[str, Any] = {
        "run_id": run_id,
        "input_hash": manifest.input_hash,
    }
    if input_data is not None:
        computed_hash = hash_input(input_data)
        if (
            manifest.input_hash is not None
            and computed_hash != manifest.input_hash
        ):
            raise ValueError(
                f"input_data hash 与 manifest.input_hash 不一致："
                f"computed={computed_hash} manifest={manifest.input_hash}"
            )
        input_payload["original_input"] = input_data
        input_payload["original_input_hash"] = computed_hash
    if input_metadata:
        input_payload["metadata"] = input_metadata
    input_path = pkg_dir / "input.json"
    with input_path.open("w", encoding="utf-8") as f:
        json.dump(input_payload, f, ensure_ascii=False, default=str, indent=2)

    # 写 input 哈希摘要（方便内审现场比对；不复制原始 LIS 输入）
    rules_hash_path = pkg_dir / "rules_hash.txt"
    rule_versions = sorted({r.rule_version for r in records if r.rule_version})
    rules_hash_path.write_text(
        "rule_versions: " + ",".join(rule_versions) + "\n"
        + "input_hash: " + (manifest.input_hash or "") + "\n",
        encoding="utf-8",
    )

    return pkg_dir


# ---------------------------------------------------------------------------
# 审计包校验（飞检 / 内审携带后的完整性检查）
# ---------------------------------------------------------------------------


def verify_audit_pkg(
    pkg_path: Union[str, Path],
    *,
    expected_run_id: Optional[str] = None,
    expected_input_hash: Optional[str] = None,
) -> bool:
    """校验审计包完整性（hash 自洽 + run_id 一致）。

    检查项目（任一失败返回 False）：

    1. 审计包子目录存在
    2. ``manifest.json`` 可解析且字段齐全（含 run_id）
    3. ``audit.jsonl`` 存在 + 全部 JSON 解析成功 + 每条记录 ``run_id`` 与
       manifest.run_id 一致
    4. ``input.json`` 若存在：可解析 + ``input_hash`` 与 manifest 一致；
       若同时包含 ``original_input``，重算 hash 必须等于 ``original_input_hash``
    5. ``rules_hash.txt`` 若存在：可解析为 ``rule_versions:`` + ``input_hash:``
       两行键值对
    6. 调用方可显式传 ``expected_run_id`` / ``expected_input_hash`` 强校验：
       与 manifest 不一致 → False

    Args:
        pkg_path: 审计包子目录路径（…/audit_pkg/<run_id>/）。
        expected_run_id: 可选期望 run_id；与 manifest.run_id 不一致 → False。
        expected_input_hash: 可选期望 input_hash；与 manifest.input_hash
                            不一致 → False（None 时跳过该项校验）。

    Returns:
        True = 全部检查通过；False = 任意一项失败。
    """
    pkg_dir = Path(pkg_path)
    if not pkg_dir.exists() or not pkg_dir.is_dir():
        return False

    # 1. manifest.json
    manifest_path = pkg_dir / "manifest.json"
    if not manifest_path.exists():
        return False
    try:
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest_obj = json.load(f)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return False

    manifest_run_id = manifest_obj.get("run_id")
    if not manifest_run_id:
        return False
    if expected_run_id is not None and expected_run_id != manifest_run_id:
        return False

    manifest_input_hash = manifest_obj.get("input_hash")
    if (
        expected_input_hash is not None
        and manifest_input_hash is not None
        and expected_input_hash != manifest_input_hash
    ):
        return False

    # 2. audit.jsonl
    audit_path = pkg_dir / "audit.jsonl"
    if not audit_path.exists():
        return False
    try:
        with audit_path.open("r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        if not lines:
            return False
        for line_no, line in enumerate(lines, start=1):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                return False
            if rec.get("run_id") != manifest_run_id:
                return False
    except (OSError, UnicodeDecodeError):
        return False

    # 3. input.json（可选；若存在则校验 hash 一致）
    input_path = pkg_dir / "input.json"
    if input_path.exists():
        try:
            with input_path.open("r", encoding="utf-8") as f:
                input_obj = json.load(f)
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            return False
        if input_obj.get("run_id") not in (None, manifest_run_id):
            return False
        payload_input_hash = input_obj.get("input_hash")
        if (
            manifest_input_hash is not None
            and payload_input_hash is not None
            and manifest_input_hash != payload_input_hash
        ):
            return False
        # original_input 重算 hash
        original_input = input_obj.get("original_input")
        original_input_hash = input_obj.get("original_input_hash")
        if original_input is not None and original_input_hash is not None:
            try:
                recomputed = hash_input(original_input)
            except (TypeError, ValueError):
                return False
            if recomputed != original_input_hash:
                return False

    # 4. rules_hash.txt（可选；若存在则校验可解析）
    rules_hash_path = pkg_dir / "rules_hash.txt"
    if rules_hash_path.exists():
        try:
            text = rules_hash_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return False
        if not text.strip():
            return False
        # 必须含 rule_versions 与 input_hash 两行
        has_versions = any(line.startswith("rule_versions:") for line in text.splitlines())
        has_input_hash = any(line.startswith("input_hash:") for line in text.splitlines())
        if not (has_versions and has_input_hash):
            return False

    return True


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _iso_now() -> str:
    """ISO-8601 当前时间（秒级，UTC+0 便于跨机器比对）。"""
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z"


__all__ = [
    "AuditRecord",
    "AuditManifest",
    "hash_input",
    "write_audit",
    "read_audit_log",
    "filter_by_run_id",
    "export_audit_pkg",
    "verify_audit_pkg",
]
