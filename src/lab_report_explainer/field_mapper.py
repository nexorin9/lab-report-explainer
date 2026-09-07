"""LIS 字段映射配置层（spec §2 / §5 / §9）。

职责：
- 加载 ``data/lis_field_map.yaml``，按厂商 vendor 解析字段别名 + 值归一化；
- 把任意 LIS 导出（罗氏 / 贝克曼 / 雅培 / 国产 LIS 等）规范化为内部 6 字段
  （encounter_id / patient_id / specimen_id / collect_time / report_time / items_json）；
- 缺失必填字段时返回 ``None`` 并写 audit warning（spec §5 失败模式可观测）。

设计要点：
- **配置层 = 正式对接规范**：当前用 ``samples/fixtures/lis_export.csv`` 测试替身验证；
  真实 LIS 上线时由信息科按厂商导出样例追加 YAML 节点，**无需改代码**（spec §9）。
- **不耦合 io_utils**：本模块接受任意 dict 输入（CSV 行 / JSON 行 / DataFrame 行），
  解析与映射职责分离；``io_utils._normalize_row`` 仅保留最小兜底。
- **不静默推进**（spec §4）：缺失必填 → ``None`` + ``write_audit(field_missing)``；
  未知列 → ``unmapped_columns`` warning（best-effort，非阻塞）。
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import yaml


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class ValueNormalizer:
    """字段值归一化器声明。

    Attributes
    ----------
    parser
        - ``iso8601``：按 ``accept_formats`` 顺序尝试 ``strptime``，失败抛 ``ValueError``；
          匹配成功返回 ``"YYYY-MM-DDTHH:MM:SS"`` 形式的 ISO 字符串（spec §2 ISO8601）。
        - ``items_dict_or_json``：JSON 字符串 / 已解析 dict / list[dict] 三种形态归一。
    accept_formats
        时间格式列表，按顺序尝试；空时按 ISO8601 通用解析。
    """

    parser: str = "iso8601"
    accept_formats: List[str] = field(default_factory=list)


@dataclass
class FieldMapping:
    """一个厂商的字段映射声明。

    Attributes
    ----------
    vendor
        厂商标识（如 ``"LIS-A"`` / ``"LIS-B"`` / ``"default"``）。
    description
        人类可读描述（仅用于审计 / 调试）。
    required_fields
        内部标准字段列表（与 ``io_utils.REQUIRED_FIELDS`` 一致）。
    alias_index
        ``alias(lower) → internal_field`` 反查表（含 default + vendor 合并后）。
    normalizers
        ``internal_field → ValueNormalizer``。
    source_path
        配置文件绝对路径（审计留痕）。
    raw_config
        原始 YAML dict（仅调试用，序列化时不导出）。
    """

    vendor: str
    description: str
    required_fields: List[str]
    alias_index: Dict[str, str]
    normalizers: Dict[str, ValueNormalizer]
    source_path: str
    raw_config: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vendor": self.vendor,
            "description": self.description,
            "required_fields": list(self.required_fields),
            "n_aliases": len(self.alias_index),
            "n_normalizers": len(self.normalizers),
            "source_path": self.source_path,
        }


@dataclass
class ApplyResult:
    """``apply_mapping`` 一次调用的返回。

    Attributes
    ----------
    rows
        已映射行表（内部 6 字段）；缺失必填字段的行被替换为 ``None``。
    unmapped_columns
        输入行中出现但 **未** 匹配到任何 internal_field 的列名（去重保序）。
    missing_required
        每条缺失记录 ``(row_index, field)``；按行号排序。
    """

    rows: List[Optional[Dict[str, Any]]]
    unmapped_columns: List[str]
    missing_required: List[Tuple[int, str]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_rows": len(self.rows),
            "n_valid": sum(1 for r in self.rows if r is not None),
            "n_invalid": sum(1 for r in self.rows if r is None),
            "unmapped_columns": list(self.unmapped_columns),
            "missing_required": [
                {"row_index": ri, "field": f} for ri, f in self.missing_required
            ],
        }


# ---------------------------------------------------------------------------
# YAML 加载 + 厂商解析
# ---------------------------------------------------------------------------


def load_field_map(
    path: str,
    vendor: str = "default",
) -> FieldMapping:
    """加载 YAML 字段映射，按 vendor 名解析并合并 ``default_aliases``。

    Parameters
    ----------
    path
        YAML 配置绝对路径。
    vendor
        厂商名（如 ``"LIS-A"``）；缺省 ``"default"``（仅跨厂商通用别名）。

    Returns
    -------
    FieldMapping

    Notes
    -----
    - vendor 节点读自 YAML 的 ``vendors:`` 节；``alias_of`` 必须等于
      ``"default"``（本轮约束，不支持链式继承）。
    - vendor 的 ``field_aliases`` 与 default **取并集**（厂商别名追加，
      default 中英文别名仍生效）。
    - vendor 的 ``value_normalizers`` **覆盖** default 同名字段（各厂商时间
      格式差异大，需按厂商独立声明）。
    - 不抛异常：路径不存在 / YAML 非法 → 返回空 mapping（含 warning 信息可由调用方观测）。
    """
    raw: Dict[str, Any] = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raw = {}
    except (OSError, yaml.YAMLError):
        raw = {}

    required = list(raw.get("required_fields") or []) or _default_required_fields()
    default_aliases = raw.get("default_aliases") or {}
    default_normalizers = raw.get("default_value_normalizers") or {}

    if vendor == "default":
        vendor_cfg: Dict[str, Any] = {}
    else:
        vendor_cfg = (raw.get("vendors") or {}).get(vendor) or {}
        if vendor_cfg.get("alias_of") not in (None, "default"):
            # 显式 alias_of != default → 不支持链式继承（避免循环依赖）
            vendor_cfg = {}

    merged_aliases = _deep_merge_aliases(default_aliases, vendor_cfg.get("field_aliases") or {})
    merged_normalizers = _deep_merge_normalizers(
        default_normalizers, vendor_cfg.get("value_normalizers") or {}
    )

    # 构建 alias_index（小写 → internal_field）
    alias_index: Dict[str, str] = {}
    for internal_field, alias_list in merged_aliases.items():
        if not isinstance(internal_field, str):
            continue
        for alias in alias_list or []:
            if not isinstance(alias, str):
                continue
            alias_index[alias.strip().lower()] = internal_field

    return FieldMapping(
        vendor=vendor,
        description=str(vendor_cfg.get("description") or ""),
        required_fields=required,
        alias_index=alias_index,
        normalizers=merged_normalizers,
        source_path=str(Path(path).resolve()) if path else "",
        raw_config=raw,
    )


def _default_required_fields() -> List[str]:
    # 与 io_utils.REQUIRED_FIELDS 保持一致；延迟导入避免循环
    try:
        from . import io_utils

        return list(io_utils.REQUIRED_FIELDS)
    except Exception:
        return [
            "encounter_id",
            "patient_id",
            "specimen_id",
            "collect_time",
            "report_time",
            "items_json",
        ]


def _as_alias_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str):
        return [value]
    return []


def _deep_merge_aliases(
    base: Mapping[str, Any], override: Mapping[str, Any]
) -> Dict[str, List[str]]:
    """合并 default 与 vendor 的 field_aliases（**并集**，vendor 别名追加在后）。

    ``alias_of: default`` 的语义是「继承 default 再补厂商专属别名」，因此这里取
    **并集**而非覆盖：LIS-B 声明 ``patient_id: [pat_id, mrn]`` 后，default 的
    ``患者号`` / ``病案号`` 等中文别名**仍然生效**（同一份导出里中英文列名混用很常见）。
    保序去重，便于 ``GET /field-map`` 输出稳定、可人工核对。
    """
    out: Dict[str, List[str]] = {}
    for k, v in (base or {}).items():
        aliases = _as_alias_list(v)
        if aliases:
            out[str(k)] = aliases
    for k, v in (override or {}).items():
        key = str(k)
        existing = out.setdefault(key, [])
        seen = {a.strip().lower() for a in existing}
        for alias in _as_alias_list(v):
            if alias.strip().lower() not in seen:
                seen.add(alias.strip().lower())
                existing.append(alias)
    return out


def _deep_merge_normalizers(
    base: Mapping[str, Any], override: Mapping[str, Any]
) -> Dict[str, ValueNormalizer]:
    """合并 default 与 vendor 的 value_normalizers（vendor 覆盖 default）。"""
    out: Dict[str, ValueNormalizer] = {}
    for k, v in (base or {}).items():
        out[str(k)] = _parse_normalizer(v)
    for k, v in (override or {}).items():
        out[str(k)] = _parse_normalizer(v)
    return out


def _parse_normalizer(raw: Any) -> ValueNormalizer:
    if not isinstance(raw, dict):
        return ValueNormalizer()
    parser = str(raw.get("parser") or "iso8601")
    fmts = raw.get("accept_formats") or []
    if isinstance(fmts, str):
        fmts = [fmts]
    return ValueNormalizer(
        parser=parser,
        accept_formats=[str(x) for x in fmts if isinstance(x, (str, int))],
    )


# ---------------------------------------------------------------------------
# 映射应用
# ---------------------------------------------------------------------------


def apply_mapping(
    rows: List[Mapping[str, Any]],
    field_map: FieldMapping,
) -> ApplyResult:
    """把任意 LIS 行表规范化为内部 6 字段。

    Parameters
    ----------
    rows
        输入行表（dict-like；CSV 行 / JSON 行 / 测试 fixture）。
    field_map
        已加载的 ``FieldMapping``。

    Returns
    -------
    ApplyResult
        - 每行按 field_map.alias_index 重命名到内部字段；
        - 缺失必填字段 → 该行替换为 ``None``；
        - 未匹配的列名 → 写进 ``unmapped_columns``（去重保序）；
        - 调 ``handle_missing_required`` 时同步触发 audit warning。

    Notes
    -----
    - **不抛异常**：输入空 / 单行字段全缺 → 全部为 ``None`` + 完整 warning 列表；
      调用方可观测 ``ApplyResult.missing_required`` 与 ``unmapped_columns``。
    - **值归一化**：按 ``field_map.normalizers`` 应用 ``iso8601`` /
      ``items_dict_or_json``；失败时保留原值（不抛），便于上游 retry。
    """
    unmapped_columns: List[str] = []
    seen_unmapped: set = set()
    missing_required: List[Tuple[int, str]] = []

    mapped: List[Optional[Dict[str, Any]]] = []
    for idx, raw in enumerate(rows or []):
        row = _apply_one_row(raw, field_map, unmapped_columns, seen_unmapped)
        row_missing: List[str] = []
        for f in field_map.required_fields:
            if not row.get(f):
                row_missing.append(f)
        if row_missing:
            missing_required.extend((idx, f) for f in row_missing)
            row = None  # 必填缺失 → 整行置 None
            for f in row_missing:
                handle_missing_required(idx, f)
        mapped.append(row)
    return ApplyResult(
        rows=mapped, unmapped_columns=unmapped_columns, missing_required=missing_required
    )


def _apply_one_row(
    raw: Mapping[str, Any],
    field_map: FieldMapping,
    unmapped_columns: List[str],
    seen_unmapped: set,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {f: ("" if f == "items_json" else None) for f in field_map.required_fields}
    for k, v in (raw or {}).items():
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        kl = str(k).strip().lower()
        internal = field_map.alias_index.get(kl)
        if not internal:
            if kl not in seen_unmapped:
                seen_unmapped.add(kl)
                unmapped_columns.append(kl)
            continue
        row[internal] = _normalize_value(internal, v, field_map)
    return row


def _normalize_value(internal_field: str, value: Any, field_map: FieldMapping) -> Any:
    norm = field_map.normalizers.get(internal_field)
    if norm is None:
        return _coerce_str(value)
    try:
        if norm.parser == "iso8601":
            return _parse_iso8601(value, norm.accept_formats)
        if norm.parser == "items_dict_or_json":
            return _parse_items(value)
    except (ValueError, TypeError):
        return _coerce_str(value)
    return _coerce_str(value)


def _coerce_str(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() or None
    return value


def _parse_iso8601(value: Any, accept_formats: List[str]) -> str:
    """按 accept_formats 顺序尝试 strptime，成功返回 ISO8601 字符串；失败抛 ValueError。"""
    if not isinstance(value, str):
        value = str(value)
    s = value.strip()
    if not s:
        raise ValueError("empty time string")

    # 1) 优先按用户声明的 accept_formats
    for fmt in accept_formats or []:
        try:
            dt = _dt.datetime.strptime(s, fmt)
            return dt.strftime("%Y-%m-%dT%H:%M:%S")
        except ValueError:
            continue

    # 2) 兜底：常见 ISO8601 变体
    candidates = [
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
    ]
    for fmt in candidates:
        try:
            dt = _dt.datetime.strptime(s, fmt)
            return dt.strftime("%Y-%m-%dT%H:%M:%S")
        except ValueError:
            continue

    # 3) 含 Z / +08:00 等时区标记：截掉时区再试
    if s.endswith("Z"):
        return _parse_iso8601(s[:-1], accept_formats)
    if len(s) >= 25 and s[19] in ("+", "-"):
        return _parse_iso8601(s[:19], accept_formats)

    raise ValueError(f"unrecognized time format: {s!r}")


def _parse_items(value: Any) -> str:
    """items 字段归一为 JSON 字符串。

    兼容：
    - JSON 字符串（'{"K": 4.2}' 或 '[{"code":...}]'）
    - 已解析 dict → 序列化为 JSON
    - list[dict] → 序列化为 JSON
    - 其他：原样转 str（让上游规则引擎尝试解析）
    """
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return ""
        # 已是合法 JSON
        try:
            json.loads(s)
            return s
        except ValueError:
            # 不是 JSON → 当成 dict-string 提示；保留原值
            return s
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


# ---------------------------------------------------------------------------
# 缺失必填字段处理（audit 联动）
# ---------------------------------------------------------------------------


def handle_missing_required(row_index: int, field_name: str) -> None:
    """缺失必填字段时写 audit warning（best-effort，不抛异常）。

    Parameters
    ----------
    row_index
        缺失行在原始 rows 列表中的下标（0-based）。
    field_name
        缺失的内部字段名（``"specimen_id"`` / ``"patient_id"`` …）。

    Notes
    -----
    - 走 ``audit.write_audit(event="field_missing", ...)``；
    - audit 模块不可用 / 路径不可写 → **静默忽略**（best-effort，避免污染主流程）；
    - 上层 ``apply_mapping`` 已把该行置 ``None``，调用方通过
      ``ApplyResult.missing_required`` 可观测，无需依赖本函数返回值。
    """
    try:
        from . import audit  # 延迟导入：避免循环 + 测试替身友好

        audit.write_audit(
            event="field_missing",
            run_id=os.environ.get("LABREPORT_RUN_ID", ""),
            payload={
                "row_index": int(row_index),
                "field": str(field_name),
                "module": "field_mapper",
            },
        )
    except Exception:
        # audit 不可用 / 路径不可写 → best-effort
        return


__all__ = [
    "FieldMapping",
    "ValueNormalizer",
    "ApplyResult",
    "load_field_map",
    "apply_mapping",
    "handle_missing_required",
]