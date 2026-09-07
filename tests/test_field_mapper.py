"""tests/test_field_mapper.py — LIS 字段映射配置层测试。

覆盖（spec §2 / §5 / §9）：
- 默认 vendor 跨厂商通用别名 + 中文别名 + 时间归一
- LIS-A 厂商：中文为主字段名（与 default 一致）
- LIS-B 厂商：英文短缩写 + 紧凑时间格式 %Y%m%d%H%M%S
- 缺失必填字段：返回 None + audit warning + ApplyResult.missing_required 记录

注意：
- 测试用 ``tmp_path`` 隔离 audit JSONL（避免污染项目根 ``logs/audit.jsonl``）；
- 调 ``handle_missing_required`` 前先 ``monkeypatch.setenv("LABREPORT_AUDIT_LOG", str(...))``
  + ``monkeypatch.setenv("LABREPORT_RUN_ID", "test-...")`` 让 audit.write_audit 落到隔离文件。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from lab_report_explainer import audit
from lab_report_explainer.field_mapper import (
    ApplyResult,
    FieldMapping,
    ValueNormalizer,
    apply_mapping,
    handle_missing_required,
    load_field_map,
)


# ---------------------------------------------------------------------------
# 路径 fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def field_map_path() -> str:
    return str(
        Path(__file__).resolve().parents[1]
        / "data"
        / "lis_field_map.yaml"
    )


@pytest.fixture
def isolated_audit(tmp_path, monkeypatch):
    """让 audit 写到 tmp_path/logs/audit.jsonl，避免污染项目根。"""
    audit_path = tmp_path / "logs" / "audit.jsonl"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LABREPORT_AUDIT_LOG", str(audit_path))
    monkeypatch.setenv("LABREPORT_RUN_ID", "test-field-mapper")
    # 清理 audit 模块可能缓存的 path
    if hasattr(audit, "_DEFAULT_LOG_PATH"):
        audit._DEFAULT_LOG_PATH = str(audit_path)  # type: ignore[attr-defined]
    return audit_path


# ---------------------------------------------------------------------------
# test_load_default_mapping
# ---------------------------------------------------------------------------


class TestLoadDefaultMapping:
    def test_load_default_returns_field_mapping(self, field_map_path):
        fm = load_field_map(field_map_path, vendor="default")
        assert isinstance(fm, FieldMapping)
        assert fm.vendor == "default"
        assert fm.source_path.endswith("lis_field_map.yaml")
        # 6 个内部标准字段
        assert set(fm.required_fields) == {
            "encounter_id",
            "patient_id",
            "specimen_id",
            "collect_time",
            "report_time",
            "items_json",
        }
        # alias_index 含中英文常见别名
        assert fm.alias_index["encounter_id"] == "encounter_id"
        assert fm.alias_index["encounterid"] == "encounter_id"
        assert fm.alias_index["就诊号"] == "encounter_id"
        assert fm.alias_index["patientid"] == "patient_id"
        assert fm.alias_index["患者号"] == "patient_id"
        assert fm.alias_index["标本号"] == "specimen_id"
        assert fm.alias_index["采集时间"] == "collect_time"
        assert fm.alias_index["报告时间"] == "report_time"
        assert fm.alias_index["items"] == "items_json"
        assert fm.alias_index["results"] == "items_json"
        # normalizers 含 collect_time + report_time + items_json
        assert "collect_time" in fm.normalizers
        assert "report_time" in fm.normalizers
        assert "items_json" in fm.normalizers
        assert fm.normalizers["collect_time"].parser == "iso8601"

    def test_load_default_to_dict_shape(self, field_map_path):
        fm = load_field_map(field_map_path, vendor="default")
        d = fm.to_dict()
        assert d["vendor"] == "default"
        assert d["n_aliases"] >= 30  # 跨厂商通用别名 ≥ 30
        assert d["n_normalizers"] >= 3
        assert d["source_path"].endswith("lis_field_map.yaml")

    def test_load_missing_file_returns_empty_mapping(self, tmp_path):
        fm = load_field_map(str(tmp_path / "nope.yaml"), vendor="default")
        # 缺失文件 → 仍返回 FieldMapping，required_fields 用内置兜底
        assert isinstance(fm, FieldMapping)
        assert fm.vendor == "default"
        assert len(fm.alias_index) == 0
        assert fm.source_path  # 路径仍记录（best-effort）

    def test_load_vendor_default_alias(self, field_map_path):
        # 不传 vendor → 默认 "default"
        fm = load_field_map(field_map_path)
        assert fm.vendor == "default"


# ---------------------------------------------------------------------------
# test_lis_a_aliases_applied
# ---------------------------------------------------------------------------


class TestLISAMapping:
    def test_lis_a_chinese_aliases_applied(self, field_map_path):
        fm = load_field_map(field_map_path, vendor="LIS-A")
        rows = [
            {
                "就诊号": "EN-2025-0001",
                "患者号": "P-10001",
                "标本号": "SP-2025-0001",
                "采集时间": "2025-08-12 09:30:00",
                "报告时间": "2025-08-12 11:15:00",
                "项目": json.dumps(
                    [{"code": "K", "value": 6.4, "unit": "mmol/L"}],
                    ensure_ascii=False,
                ),
            }
        ]
        result = apply_mapping(rows, fm)
        assert isinstance(result, ApplyResult)
        assert result.rows[0] is not None
        r = result.rows[0]
        assert r["encounter_id"] == "EN-2025-0001"
        assert r["patient_id"] == "P-10001"
        assert r["specimen_id"] == "SP-2025-0001"
        # 时间归一为 ISO8601
        assert r["collect_time"] == "2025-08-12T09:30:00"
        assert r["report_time"] == "2025-08-12T11:15:00"
        # items_json：json 字符串原样保留
        assert "K" in r["items_json"]
        assert result.unmapped_columns == []
        assert result.missing_required == []

    def test_lis_a_short_time_format(self, field_map_path):
        """LIS-A 接受 %Y-%m-%d %H:%M 短时间格式。"""
        fm = load_field_map(field_map_path, vendor="LIS-A")
        rows = [
            {
                "encounter_id": "E1",
                "patient_id": "P1",
                "specimen_id": "S1",
                "collect_time": "2025-08-12 09:30",
                "report_time": "2025-08-12 11:15",
                "items_json": '{"K": 4.0}',
            }
        ]
        result = apply_mapping(rows, fm)
        assert result.rows[0]["collect_time"] == "2025-08-12T09:30:00"
        assert result.rows[0]["report_time"] == "2025-08-12T11:15:00"

    def test_lis_a_items_dict_normalized_to_json(self, field_map_path):
        """items_json 接受已解析 dict → 序列化为 JSON 字符串。"""
        fm = load_field_map(field_map_path, vendor="LIS-A")
        rows = [
            {
                "encounter_id": "E1",
                "patient_id": "P1",
                "specimen_id": "S1",
                "collect_time": "2025-08-12 09:30:00",
                "report_time": "2025-08-12 11:15:00",
                "items_json": {"K": 6.4, "Na": 140},
            }
        ]
        result = apply_mapping(rows, fm)
        r = result.rows[0]
        assert isinstance(r["items_json"], str)
        parsed = json.loads(r["items_json"])
        assert parsed["K"] == 6.4
        assert parsed["Na"] == 140


# ---------------------------------------------------------------------------
# test_lis_b_aliases_applied
# ---------------------------------------------------------------------------


class TestLISBMapping:
    def test_lis_b_short_aliases_applied(self, field_map_path):
        """LIS-B 用英文短缩写 + 紧凑时间。"""
        fm = load_field_map(field_map_path, vendor="LIS-B")
        rows = [
            {
                "enc_id": "EN-2025-0002",
                "pat_id": "P-20002",
                "spec_id": "SP-2025-0002",
                "draw_time": "20250812093000",
                "verify_time": "20250812111500",
                "results": '{"K": 6.4}',
            }
        ]
        result = apply_mapping(rows, fm)
        assert result.rows[0] is not None
        r = result.rows[0]
        assert r["encounter_id"] == "EN-2025-0002"
        assert r["patient_id"] == "P-20002"
        assert r["specimen_id"] == "SP-2025-0002"
        assert r["collect_time"] == "2025-08-12T09:30:00"
        assert r["report_time"] == "2025-08-12T11:15:00"
        assert "K" in r["items_json"]

    def test_lis_b_chinese_alias_still_works_via_default(self, field_map_path):
        """LIS-B alias_of=default，default 中中文别名仍生效（跨厂商兼容）。"""
        fm = load_field_map(field_map_path, vendor="LIS-B")
        rows = [
            {
                "就诊号": "E1",
                "患者号": "P1",
                "标本号": "S1",
                "采集时间": "20250812093000",
                "报告时间": "20250812111500",
                "项目": '{"K": 4.0}',
            }
        ]
        result = apply_mapping(rows, fm)
        # 中文别名来自 default，应能匹配
        assert result.rows[0] is not None
        assert result.rows[0]["encounter_id"] == "E1"
        assert result.rows[0]["specimen_id"] == "S1"

    def test_lis_b_unknown_column_recorded(self, field_map_path):
        """未在 alias_index 的列 → unmapped_columns 记录，不抛异常。"""
        fm = load_field_map(field_map_path, vendor="LIS-B")
        rows = [
            {
                "enc_id": "E1",
                "pat_id": "P1",
                "spec_id": "S1",
                "draw_time": "20250812093000",
                "verify_time": "20250812111500",
                "results": "{}",
                "doctor_comment": "疑似电解质紊乱",
                "extra_flag": "Y",
            }
        ]
        result = apply_mapping(rows, fm)
        # 必填均满足 → 行非 None
        assert result.rows[0] is not None
        # 未匹配列去重保序
        assert "doctor_comment" in result.unmapped_columns
        assert "extra_flag" in result.unmapped_columns


# ---------------------------------------------------------------------------
# test_missing_required_returns_none_with_audit
# ---------------------------------------------------------------------------


class TestMissingRequired:
    def test_missing_specimen_id_returns_none(self, field_map_path, isolated_audit):
        fm = load_field_map(field_map_path, vendor="default")
        rows = [
            {
                "encounter_id": "E1",
                "patient_id": "P1",
                # 故意缺 specimen_id
                "collect_time": "2025-08-12 09:30:00",
                "report_time": "2025-08-12 11:15:00",
                "items_json": "{}",
            }
        ]
        result = apply_mapping(rows, fm)
        assert result.rows[0] is None
        assert any(
            field == "specimen_id" for _, field in result.missing_required
        )
        # audit JSONL 写入
        assert isolated_audit.exists()
        records = audit.read_audit_log(str(isolated_audit))
        missing_events = [
            r for r in records if r.event == "field_missing"
        ]
        assert len(missing_events) >= 1
        # 验证 event 内容
        ev = missing_events[0]
        assert ev.payload["field"] == "specimen_id"
        assert ev.payload["row_index"] == 0
        assert ev.payload["module"] == "field_mapper"
        assert ev.run_id == "test-field-mapper"

    def test_missing_multiple_required_fields(self, field_map_path, isolated_audit):
        """一行缺多个必填 → missing_required 记录每条；audit 也对应多条。"""
        fm = load_field_map(field_map_path, vendor="default")
        rows = [
            {
                # 故意缺 specimen_id, patient_id
                "encounter_id": "E1",
                "collect_time": "2025-08-12 09:30:00",
                "report_time": "2025-08-12 11:15:00",
                "items_json": "{}",
            }
        ]
        result = apply_mapping(rows, fm)
        assert result.rows[0] is None
        missing_fields = {f for _, f in result.missing_required}
        assert "specimen_id" in missing_fields
        assert "patient_id" in missing_fields

    def test_missing_required_does_not_crash_on_audit_failure(
        self, field_map_path, monkeypatch, tmp_path
    ):
        """audit 路径不可写时 handle_missing_required 不抛异常。"""
        # 让 audit 写到不可写路径
        bad_path = "/nonexistent_root_xyz/audit.jsonl"
        monkeypatch.setenv("LABREPORT_AUDIT_LOG", bad_path)
        monkeypatch.setenv("LABREPORT_RUN_ID", "test-audit-fail")
        fm = load_field_map(field_map_path, vendor="default")
        rows = [
            {
                "encounter_id": "E1",
                "patient_id": "P1",
                # 故意缺 specimen_id
                "collect_time": "2025-08-12 09:30:00",
                "report_time": "2025-08-12 11:15:00",
                "items_json": "{}",
            }
        ]
        # apply_mapping 不抛异常
        result = apply_mapping(rows, fm)
        assert result.rows[0] is None
        # 直接调用 handle_missing_required 也不抛
        handle_missing_required(99, "specimen_id")  # 不抛


# ---------------------------------------------------------------------------
# ApplyResult 数据契约
# ---------------------------------------------------------------------------


class TestApplyResult:
    def test_apply_result_to_dict_shape(self, field_map_path):
        fm = load_field_map(field_map_path, vendor="default")
        rows = [
            {
                "encounter_id": "E1",
                "patient_id": "P1",
                "specimen_id": "S1",
                "collect_time": "2025-08-12 09:30:00",
                "report_time": "2025-08-12 11:15:00",
                "items_json": "{}",
            },
            {
                # 第二行缺 specimen_id
                "encounter_id": "E2",
                "patient_id": "P2",
                "collect_time": "2025-08-12 09:30:00",
                "report_time": "2025-08-12 11:15:00",
                "items_json": "{}",
            },
        ]
        result = apply_mapping(rows, fm)
        d = result.to_dict()
        assert d["n_rows"] == 2
        assert d["n_valid"] == 1
        assert d["n_invalid"] == 1
        assert len(d["missing_required"]) == 1

    def test_empty_rows_returns_empty_result(self, field_map_path):
        fm = load_field_map(field_map_path, vendor="default")
        result = apply_mapping([], fm)
        assert result.rows == []
        assert result.unmapped_columns == []
        assert result.missing_required == []


# ---------------------------------------------------------------------------
# 端到端：与真实 LIS 导出 CSV 适配
# ---------------------------------------------------------------------------


class TestEndToEndWithLisCsv:
    def test_apply_to_lis_a_csv_export(self, field_map_path):
        """模拟 LIS-A 导出：中文列名。"""
        fm = load_field_map(field_map_path, vendor="LIS-A")
        rows = [
            {
                "就诊号": "EN-001",
                "患者号": "P-001",
                "标本号": "SP-2025-0001",
                "采集时间": "2025-08-12 09:30:00",
                "报告时间": "2025-08-12 11:15:00",
                "项目": '[{"code":"K","value":6.4,"unit":"mmol/L","name":"钾"}]',
            },
            {
                "encounter_id": "EN-002",
                "patient_id": "P-002",
                "specimen_id": "SP-2025-0002",
                "collect_time": "2025-08-12 10:00:00",
                "report_time": "2025-08-12 11:30:00",
                "items": '[{"code":"Glu","value":2.4,"unit":"mmol/L","name":"葡萄糖"}]',
            },
        ]
        result = apply_mapping(rows, fm)
        assert all(r is not None for r in result.rows)
        # 第一行：中文 → 标准字段
        assert result.rows[0]["specimen_id"] == "SP-2025-0001"
        # 第二行：英文别名同样被 default 兜底
        assert result.rows[1]["specimen_id"] == "SP-2025-0002"
        # items 解析为合法 JSON
        parsed = json.loads(result.rows[0]["items_json"])
        assert parsed[0]["code"] == "K"
        assert parsed[0]["value"] == 6.4