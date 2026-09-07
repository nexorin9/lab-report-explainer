"""LIS 适配器单元测试：实体绑定优先级 + 歧义 warning。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lab_report_explainer.adapters.lis_file import (
    BindingWarning,
    bind_entities,
    bind_entity,
)
from lab_report_explainer.io_utils import read_lis_rows


FIXTURES = Path(__file__).resolve().parents[1] / "samples" / "fixtures"


def _row(specimen="S1", encounter="E1", patient="P1", items='{"K":4.0}'):
    return {
        "encounter_id": encounter,
        "patient_id": patient,
        "specimen_id": specimen,
        "collect_time": "2026-09-08T08:30:00",
        "report_time": "2026-09-08T10:00:00",
        "items_json": items,
    }


def test_entity_binding_priority_specimen_wins():
    """specimen_id 存在时 → binding_level=specimen。"""
    row = _row()
    bound, warns = bind_entity(row)
    assert bound is not None
    assert bound.binding_level == "specimen"
    assert bound.entity_key == "specimen:S1"
    assert bound.specimen_id == "S1"
    # 无歧义 → 无 warning
    codes = [w.code for w in warns]
    assert "AMBIGUOUS_SPECIMEN" not in codes


def test_entity_binding_falls_back_to_encounter_when_specimen_missing():
    """specimen 缺失 → 回退 encounter，记 MISSING_SPECIMEN warning。"""
    row = _row(specimen="")
    bound, warns = bind_entity(row)
    assert bound is not None
    assert bound.binding_level == "encounter"
    assert bound.entity_key == "encounter:E1"
    codes = [w.code for w in warns]
    assert "MISSING_SPECIMEN" in codes


def test_entity_binding_falls_back_to_patient_when_only_patient_present():
    """仅 patient → 回退 patient，粗粒度。"""
    row = _row(specimen="", encounter="")
    bound, warns = bind_entity(row)
    assert bound is not None
    assert bound.binding_level == "patient"
    assert bound.entity_key == "patient:P1"
    codes = [w.code for w in warns]
    assert "MISSING_SPECIMEN" in codes


def test_entity_binding_skips_when_all_keys_missing():
    """三类主键均缺 → 跳过 + warning。"""
    row = _row(specimen="", encounter="", patient="")
    bound, warns = bind_entity(row)
    assert bound is None
    codes = [w.code for w in warns]
    assert "MISSING_SPECIMEN" in codes


def test_ambiguous_match_logs_warning():
    """同 batch 内 specimen_id 重复 → 记 AMBIGUOUS_SPECIMEN，保留首条。"""
    r1 = _row(specimen="S1", items='{"K":4.0}')
    r2 = _row(specimen="S1", items='{"K":6.4}')  # 同 specimen 但内容不同
    bound, warns = bind_entities([r1, r2])
    assert len(bound) == 1
    codes = [w.code for w in warns]
    assert "AMBIGUOUS_SPECIMEN" in codes
    # 保留首条（K=4.0）
    items = json.loads(bound[0].items_json)
    assert items["K"] == 4.0


def test_ambiguous_match_with_external_seen_dict():
    """外部 seen 缓存同样能去重 + 报 warning。"""
    r1 = _row(specimen="S1")
    r2 = _row(specimen="S1", encounter="E2")
    seen: dict = {}
    b1, w1 = bind_entity(r1, seen)
    b2, w2 = bind_entity(r2, seen)
    assert b1 is b2  # 同实例
    assert any(w.code == "AMBIGUOUS_SPECIMEN" for w in w1 + w2)


def test_bind_entities_from_real_fixture():
    """端到端：从 fixture 读 → 绑定 → 5 行全部绑定成功 + specimen 优先级。"""
    rows = []
    for chunk in read_lis_rows(str(FIXTURES / "lis_export.csv")):
        rows.extend(chunk)
    bound, warns = bind_entities(rows)
    assert len(bound) == 5
    # fixture 中 5 行均有 specimen_id → 全部 specimen 优先级
    levels = [b.binding_level for b in bound]
    assert all(lv == "specimen" for lv in levels)
    # fixture 第 4、5 行同 patient / encounter 但 specimen 不同
    sp_ids = [b.specimen_id for b in bound]
    assert "SP-2025-0001" in sp_ids
    assert "SP-2025-0005" in sp_ids


def test_binding_warning_to_dict_shape():
    w = BindingWarning(
        code="AMBIGUOUS_SPECIMEN",
        message="dup",
        specimen_id="S1",
        encounter_id="E1",
        patient_id="P1",
    )
    d = w.to_dict()
    assert d["code"] == "AMBIGUOUS_SPECIMEN"
    assert d["specimen_id"] == "S1"
    assert d["encounter_id"] == "E1"
    assert d["patient_id"] == "P1"


def test_bound_specimen_to_dict_includes_entity_key():
    bound, _ = bind_entity(_row())
    d = bound.to_dict()
    assert "entity_key" in d
    assert d["entity_key"] == "specimen:S1"
    assert d["binding_level"] == "specimen"