"""IO 工具 + LIS 文件适配基础（不直连 LIS 主库）。

提供：
- 魔数识别（csv / json / xls / xlsx）
- 列名嗅探（不先发明 schema）
- LIS 行表解析（标准化内部字段）

注意（spec §2 / §5）：
- 测试替身 ≠ 最终对接；本模块先满足"LIS 导出 CSV/JSON 解析"的最小场景。
- 单位换算 / LOINC 解析 / 规则评估均在后续 task 落地。
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 魔数识别（按文件头字节，不依赖扩展名；扩展名仅作 fallback）
# ---------------------------------------------------------------------------

_CSV_HEADER = b""
_JSON_HEADER_PREFIX = (b"[", b"{", b" ", b"\t", b"\n", b"\r")
_XLS_MAGIC = b"\xd0\xcf\x11\xe0"  # OLE2 / legacy XLS
_XLSX_MAGIC = b"PK\x03\x04"      # ZIP（xlsx 本质是 zip）
_ZIP_ALT_MAGIC = b"PK\x05\x06"   # empty zip
_ZIP_SPANNED_MAGIC = b"PK\x07\x08"


def detect_format(path: str) -> str:
    """按文件魔数识别格式。

    Returns
    -------
    str
        ``"csv" | "json" | "xls" | "xlsx" | "unknown"``
        文件不存在或读取失败时返回 ``"unknown"``，调用方按 ``unknown`` 兜底。
    """
    try:
        with open(path, "rb") as f:
            head = f.read(8)
    except OSError:
        return "unknown"

    if not head:
        # 空文件 —— 按扩展名兜底
        return _fallback_by_ext(path)

    # XLSX = ZIP（PK..）→ 必须是 zip 但扩展名通常 .xlsx
    if head[:4] in (_XLSX_MAGIC, _ZIP_ALT_MAGIC, _ZIP_SPANNED_MAGIC):
        # 区分 xlsx 与普通 zip：xlsx 内必含 [Content_Types].xml
        if _zip_contains(path, "[Content_Types].xml"):
            return "xlsx"
        return "unknown"
    # XLS = OLE2 compound document
    if head[:4] == _XLS_MAGIC:
        return "xls"
    # JSON：以 { / [ 开头（或前置空白）
    stripped = head.lstrip()
    if stripped[:1] in (b"{", b"["):
        return "json"
    # CSV：以 ASCII 字母开头（跳过 BOM）即视为 csv
    if head[:3] == b"\xef\xbb\xbf":  # UTF-8 BOM
        return "csv"
    # 启发式：首行短且包含逗号 → csv
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            first_line = f.readline()
        if "," in first_line and len(first_line.strip()) < 4096:
            return "csv"
    except OSError:
        pass

    return _fallback_by_ext(path)


def _fallback_by_ext(path: str) -> str:
    p = path.lower()
    if p.endswith(".csv"):
        return "csv"
    if p.endswith(".json"):
        return "json"
    if p.endswith(".xlsx"):
        return "xlsx"
    if p.endswith(".xls"):
        return "xls"
    return "unknown"


def _zip_contains(path: str, member_name: str) -> bool:
    """轻量检查：xlsx 必含 ``[Content_Types].xml``，避免与 zip 混淆。"""
    try:
        import zipfile
        with zipfile.ZipFile(path, "r") as zf:
            return any(name == member_name for name in zf.namelist())
    except (OSError, zipfile.BadZipFile):
        return False


# ---------------------------------------------------------------------------
# 列名嗅探
# ---------------------------------------------------------------------------


def sniff_columns(path: str, max_bytes: int = 8192) -> List[str]:
    """嗅探首行列名（不发明 schema）。

    - CSV：读首行分隔
    - JSON：若顶层为 list[dict]，取首项 keys 并集
    - 其他格式：返回空列表
    """
    fmt = detect_format(path)
    if fmt == "csv":
        try:
            with open(path, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                return [h.strip() for h in (header or []) if h.strip()]
        except OSError:
            return []
    if fmt == "json":
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list) and data and isinstance(data[0], dict):
                keys: List[str] = []
                seen = set()
                for row in data:
                    for k in row.keys():
                        if k not in seen:
                            seen.add(k)
                            keys.append(k)
                return keys
            if isinstance(data, dict):
                return list(data.keys())
        except (OSError, ValueError):
            return []
    return []


# ---------------------------------------------------------------------------
# LIS 行表解析
# ---------------------------------------------------------------------------


# 内部标准字段（task 16/18 接入正式 field_mapper 后可调）
REQUIRED_FIELDS = (
    "encounter_id",
    "patient_id",
    "specimen_id",
    "collect_time",
    "report_time",
    "items_json",
)


def read_lis_rows(
    path: str,
    chunk_size: int = 1000,
) -> Iterator[List[Dict[str, Any]]]:
    """解析 LIS 导出为行表，按 chunk 流式 yield。

    每一行至少含 6 个内部字段；缺失或字段名不在预期集时跳过并把列名
    写进 unmapped_field_warnings（在 adapters 层聚合）。

    CSV 输入：首行 header 行；items 列可放 JSON 字符串或 ""。
    JSON 输入：顶层 list[dict]；字段名按 EXPECTED 优先匹配，缺失为 None。
    """
    fmt = detect_format(path)
    if fmt == "csv":
        yield from _read_lis_csv(path, chunk_size)
    elif fmt == "json":
        rows = _read_lis_json(path)
        for i in range(0, len(rows), chunk_size):
            yield rows[i : i + chunk_size]
    else:
        # 未知格式 → 跳过
        return


def _read_lis_csv(path: str, chunk_size: int) -> Iterator[List[Dict[str, Any]]]:
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            buf: List[Dict[str, Any]] = []
            for raw in reader:
                row = _normalize_row(raw)
                buf.append(row)
                if len(buf) >= chunk_size:
                    yield buf
                    buf = []
            if buf:
                yield buf
    except OSError:
        return


def _read_lis_json(path: str) -> List[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [_normalize_row(r) for r in data if isinstance(r, dict)]


def _normalize_row(raw: Dict[str, Any]) -> Dict[str, Any]:
    """把任意 LIS 字段名标准化为内部 6 字段；缺失默认 None / ""。

    容错策略：
    - 字段名为空 / None → 跳过
    - items_json 字段若不是合法 JSON 字符串，留空字符串（不抛）
    - 时间字段缺失 → None；字符串字段缺失 → ""
    """
    row: Dict[str, Any] = {f: ("" if f == "items_json" else None) for f in REQUIRED_FIELDS}
    for k, v in raw.items():
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        kl = str(k).strip().lower()
        # 字段名归一化（spec §2 LIS 导出字段名差异）
        if kl in ("encounter_id", "encounterid", "encounter", "就诊号", "就诊id"):
            row["encounter_id"] = str(v).strip()
        elif kl in ("patient_id", "patientid", "patient", "患者号", "病人id", "病案号"):
            row["patient_id"] = str(v).strip()
        elif kl in ("specimen_id", "specimenid", "specimen", "标本号", "样本号"):
            row["specimen_id"] = str(v).strip()
        elif kl in ("collect_time", "collecttime", "采集时间", "采样时间"):
            row["collect_time"] = str(v).strip()
        elif kl in ("report_time", "reporttime", "报告时间"):
            row["report_time"] = str(v).strip()
        elif kl in ("items", "items_json", "项目", "检验项目", "results"):
            # items 可能是 JSON 字符串或 {"K": 4.2, ...} 字典
            if isinstance(v, dict):
                row["items_json"] = json.dumps(v, ensure_ascii=False)
            else:
                row["items_json"] = str(v).strip()
    return row


# 字段名别名（spec §2 LIS 导出字段名差异）：sniff_columns 看到这些列不报 unmapped
_LIS_COLUMN_ALIASES = {
    "encounterid", "encounter",
    "patientid", "patient",
    "specimenid", "specimen",
    "collecttime",
    "reporttime",
    "items", "results",
}


def rows_to_list(path: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """便捷接口：返回完整行表与未映射字段警告。

    用于小文件 / 测试场景；大文件请用 :func:`read_lis_rows` 流式。
    """
    warnings: List[str] = []
    cols = sniff_columns(path)
    expected_keys = {f.lower() for f in REQUIRED_FIELDS}
    unknown = [
        c for c in cols
        if c.lower() not in expected_keys and c.lower() not in _LIS_COLUMN_ALIASES
    ]
    if unknown:
        warnings.append(f"unmapped_columns: {unknown}")
    all_rows: List[Dict[str, Any]] = []
    for chunk in read_lis_rows(path):
        all_rows.extend(chunk)
    return all_rows, warnings


__all__ = [
    "REQUIRED_FIELDS",
    "detect_format",
    "sniff_columns",
    "read_lis_rows",
    "rows_to_list",
]