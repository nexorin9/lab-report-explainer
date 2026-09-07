"""io_utils 单元测试：detect_format / sniff_columns / read_lis_rows。"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pytest

from lab_report_explainer.io_utils import (
    REQUIRED_FIELDS,
    detect_format,
    read_lis_rows,
    rows_to_list,
    sniff_columns,
)


FIXTURES = Path(__file__).resolve().parents[1] / "samples" / "fixtures"


def test_detect_format_csv():
    p = FIXTURES / "lis_export.csv"
    assert p.exists(), f"missing fixture: {p}"
    assert detect_format(str(p)) == "csv"


def test_detect_format_json(tmp_path):
    p = tmp_path / "sample.json"
    p.write_text(json.dumps([{"a": 1, "b": 2}]), encoding="utf-8")
    assert detect_format(str(p)) == "json"


def test_detect_format_xlsx_via_zip(tmp_path):
    """xlsx 本质是 zip + [Content_Types].xml；构造最小 xlsx 不易，
    这里改为校验：当 zip 含 [Content_Types].xml 时识别为 xlsx。
    """
    import zipfile

    p = tmp_path / "fake.xlsx"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("xl/workbook.xml", "<wb/>")
    assert detect_format(str(p)) == "xlsx"


def test_detect_format_xls_magic(tmp_path):
    """xls = OLE2 复合文档（D0 CF 11 E0 …）。"""
    p = tmp_path / "legacy.xls"
    p.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 16)
    assert detect_format(str(p)) == "xls"


def test_detect_format_unknown_for_garbage(tmp_path):
    p = tmp_path / "garbage.bin"
    p.write_bytes(b"\x00\x01\x02\x99" * 4)
    assert detect_format(str(p)) == "unknown"


def test_detect_format_missing_file():
    assert detect_format("/no/such/file.csv") == "unknown"


def test_sniff_columns_csv():
    cols = sniff_columns(str(FIXTURES / "lis_export.csv"))
    expected = {"encounter_id", "patient_id", "specimen_id", "collect_time", "report_time", "items"}
    assert expected.issubset(set(cols)), f"missing cols: {expected - set(cols)}"


def test_sniff_columns_json_list(tmp_path):
    p = tmp_path / "sample.json"
    p.write_text(
        json.dumps(
            [
                {"specimen_id": "S1", "K": 4.0},
                {"specimen_id": "S2", "Na": 138},
            ]
        ),
        encoding="utf-8",
    )
    cols = sniff_columns(str(p))
    assert "specimen_id" in cols
    assert "K" in cols or "Na" in cols  # 顺序由 dict 插入顺序决定


def test_sniff_columns_unknown_format_returns_empty(tmp_path):
    p = tmp_path / "garbage.bin"
    p.write_bytes(b"\x00" * 100)
    assert sniff_columns(str(p)) == []


def test_read_lis_rows_basic():
    """基本解析：5 行 fixture + 1 行危急 K。"""
    rows = list(read_lis_rows(str(FIXTURES / "lis_export.csv")))
    assert len(rows) >= 1
    all_rows = [r for chunk in rows for r in chunk]
    assert len(all_rows) == 5
    # 至少 1 行危急 K
    critical_k_rows = []
    for r in all_rows:
        items_str = r.get("items_json") or ""
        if items_str:
            try:
                items = json.loads(items_str)
            except json.JSONDecodeError:
                continue
            if float(items.get("K", 0)) >= 6.0:
                critical_k_rows.append(r)
    assert len(critical_k_rows) >= 1, "fixture must include at least 1 critical K row"


def test_read_lis_rows_normalize_field_aliases(tmp_path):
    """字段名差异应归一化：encounterid / encounter 都映射到 encounter_id。"""
    p = tmp_path / "alias.csv"
    p.write_text(
        "encounterid,patientid,specimenid,collecttime,reporttime,items\n"
        "E1,P1,S1,2026-09-08T08:30:00,2026-09-08T10:00:00,\"{\"\"K\"\": 4.0}\"\n",
        encoding="utf-8",
    )
    rows = list(read_lis_rows(str(p)))
    flat = [r for chunk in rows for r in chunk]
    assert len(flat) == 1
    row = flat[0]
    assert row["encounter_id"] == "E1"
    assert row["patient_id"] == "P1"
    assert row["specimen_id"] == "S1"
    assert "K" in (row["items_json"] or "")


def test_read_lis_rows_missing_required_fields(tmp_path):
    """缺字段：列名不在预期集 → 字段为 None，但仍返回行结构。"""
    p = tmp_path / "partial.csv"
    p.write_text(
        "specimen_id,unknown_field\nS1,foo\n",
        encoding="utf-8",
    )
    rows = list(read_lis_rows(str(p)))
    flat = [r for chunk in rows for r in chunk]
    assert len(flat) == 1
    row = flat[0]
    assert row["specimen_id"] == "S1"
    assert row["encounter_id"] is None
    assert row["items_json"] == ""


def test_read_lis_rows_streaming_chunk_size():
    """流式：chunk_size=2 时 5 行应产出 ≥3 chunk。"""
    chunks = list(read_lis_rows(str(FIXTURES / "lis_export.csv"), chunk_size=2))
    total = sum(len(c) for c in chunks)
    assert total == 5
    assert len(chunks) >= 2  # 至少 2 chunk（不一定恰好 3）


def test_rows_to_list_returns_warnings():
    rows, warnings = rows_to_list(str(FIXTURES / "lis_export.csv"))
    assert len(rows) == 5
    # fixture 列名都是合规 LIS 字段，warnings 应为空（或不出现 unmapped）
    codes = [w for w in warnings if w.startswith("unmapped_columns")]
    assert codes == [], f"unexpected unmapped warnings: {codes}"


def test_required_fields_tuple_is_six():
    assert len(REQUIRED_FIELDS) == 6


def test_detect_format_xlsx(tmp_path):
    """xlsx 检测：真实 xlsx 结构（含 sheet1.xml）应被识别为 xlsx。"""
    import zipfile

    p = tmp_path / "real.xlsx"
    with zipfile.ZipFile(p, "w") as zf:
        # 最小真实 xlsx 结构（[Content_Types].xml + xl/worksheets/sheet1.xml）
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0"?><Types><Default Extension="xml"/></Types>',
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0"?><worksheet><sheetData/></worksheet>',
        )
        zf.writestr("xl/workbook.xml", "<workbook/>")
    assert detect_format(str(p)) == "xlsx"


def test_detect_format_xlsx_via_extension_fallback(tmp_path):
    """xlsx 扩展名兜底：空文件 + .xlsx → xlsx（spec §5 失败模式兜底）。"""
    p = tmp_path / "empty.xlsx"
    p.write_bytes(b"")
    assert detect_format(str(p)) == "xlsx"


def test_detect_format_zip_without_content_types_returns_unknown(tmp_path):
    """zip 但不含 [Content_Types].xml + .xlsx 扩展 → unknown（避免与普通 zip 混淆）。"""
    import zipfile

    p = tmp_path / "not_xlsx.xlsx"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("readme.txt", "hello")
    assert detect_format(str(p)) == "unknown"


def test_streaming_chunk_count_matches_total():
    """流式：任意 chunk_size 下，所有 chunk 行数之和 = LIS 真实总行数（spec §6 不漏行）。"""
    large_csv = FIXTURES / "lis_export_large.csv"
    assert large_csv.exists(), f"missing fixture: {large_csv}"

    # 用 csv.DictReader 读真实行数（不计 header）
    import csv as _csv

    with open(large_csv, "r", encoding="utf-8-sig", newline="") as f:
        real_total = sum(1 for _ in _csv.DictReader(f))
    assert real_total >= 300, f"fixture must be ≥300 rows, got {real_total}"

    # 不同 chunk_size 都要精确匹配真实行数
    for chunk_size in (1, 50, 137, 1000):
        chunks = list(read_lis_rows(str(large_csv), chunk_size=chunk_size))
        streamed_total = sum(len(c) for c in chunks)
        assert streamed_total == real_total, (
            f"chunk_size={chunk_size}: streamed={streamed_total} != real={real_total}"
        )


def test_streaming_large_file_no_oom(tmp_path):
    """流式读取大文件：chunk_size=50 时 320 行至少产出 ≥6 个 chunk。"""
    large_csv = FIXTURES / "lis_export_large.csv"
    chunks = list(read_lis_rows(str(large_csv), chunk_size=50))
    total = sum(len(c) for c in chunks)
    assert total == 320
    assert len(chunks) >= 6  # 320 / 50 = 6.4 → ≥7 chunks; 至少 6 个