"""Tests for rules_engine.py (规则引擎基础：YAML DSL + 命中 + 证据行号)。

覆盖：
- YAML 加载（critical.yaml / abnormal.yaml / units.yaml）
- 安全求值（白名单 AST + 字段名校验）
- 命中：K 危急值 → evidence_line_no + 证据文本
- 命中：多条规则同时命中
- 不命中：所有正常值 → 空 hits + no_match 列表
- 异常输入：JSON 解析失败、缺字段、单位缺失
- 证据模板渲染
- 多个数据文件同时加载
- 单位换算（task 6）：load_unit_conversions / normalize_value
- evaluate 单位归一化（task 6）：target_units + 转换 warning
- evaluate 字段缺失降级（task 6）：unit 缺失但要求换算 → warning + 跳过
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lab_report_explainer.code_map import CodeMap  # noqa: E402
from lab_report_explainer.rules_engine import (  # noqa: E402
    Rule,
    RuleConditionError,
    RuleHit,
    RuleRegistry,
    DiffReport,
    RuleIssue,
    diff_rule_versions,
    evaluate,
    evaluate_rule,
    evaluate_with_files,
    find_matching_item,
    lint_rules,
    lint_rules_with_files,
    load_rules,
    load_unit_conversions,
    normalize_value,
    parse_condition,
    parse_items,
    render_evidence,
    safe_eval_condition,
    validate_condition_syntax,
)


CRITICAL_YAML = ROOT / "data" / "rules" / "critical.yaml"
ABNORMAL_YAML = ROOT / "data" / "rules" / "abnormal.yaml"
UNITS_YAML = ROOT / "data" / "rules" / "units.yaml"
CRITICAL_V3_YAML = ROOT / "data" / "rules" / "critical_v3.yaml"
CRITICAL_V4_YAML = ROOT / "data" / "rules" / "critical_v4.yaml"
LOINC_CSV = ROOT / "data" / "code_maps" / "loinc_zh.csv"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def critical_rules() -> list:
    """加载内置 critical.yaml。"""
    assert CRITICAL_YAML.exists(), f"missing fixture: {CRITICAL_YAML}"
    rules = load_rules([CRITICAL_YAML])
    assert len(rules) >= 5
    return rules


@pytest.fixture
def all_rules() -> list:
    """critical + abnormal 一起加载。"""
    return load_rules([CRITICAL_YAML, ABNORMAL_YAML])


@pytest.fixture
def code_map() -> CodeMap:
    cm = CodeMap()
    cm.load(LOINC_CSV)
    return cm


def _row(specimen="S-TEST", items=None, line_no=None):
    """便捷构造一条 LIS 行（items 默认全部正常）。"""
    if items is None:
        items = {"K": 4.2, "Na": 140, "Cl": 102, "Glu": 92}
    return {
        "encounter_id": "E-1",
        "patient_id": "P-1",
        "specimen_id": specimen,
        "collect_time": "2026-09-08T08:30:00",
        "report_time": "2026-09-08T10:00:00",
        "items_json": json.dumps(items, ensure_ascii=False),
        **({"_line_no": line_no} if line_no is not None else {}),
    }


# ---------------------------------------------------------------------------
# safe_eval_condition：白名单与字段名
# ---------------------------------------------------------------------------


def test_safe_eval_condition_basic_compare():
    """基础比较：value > 6.0 → True。"""
    assert safe_eval_condition("value > 6.0", {"value": 6.4}) is True
    assert safe_eval_condition("value > 6.0", {"value": 4.2}) is False


def test_safe_eval_condition_or_and():
    """OR / AND 复合：K 高 OR 低 → 危急（Python 小写关键字）。"""
    assert safe_eval_condition("value > 6.0 or value < 2.5", {"value": 6.4}) is True
    assert safe_eval_condition("value > 6.0 or value < 2.5", {"value": 2.0}) is True
    assert safe_eval_condition("value > 6.0 or value < 2.5", {"value": 4.2}) is False


def test_safe_eval_condition_and_range():
    """AND 区间：(value >= 70 and value < 120)。"""
    cond = "value >= 70 and value < 120"
    assert safe_eval_condition(cond, {"value": 100}) is True
    assert safe_eval_condition(cond, {"value": 70}) is True
    assert safe_eval_condition(cond, {"value": 120}) is False
    assert safe_eval_condition(cond, {"value": 60}) is False


def test_safe_eval_condition_missing_field_returns_false():
    """缺字段（value=None）→ False，不抛异常。"""
    assert safe_eval_condition("value > 6.0", {"value": None}) is False


def test_safe_eval_condition_empty_raises():
    """空条件 → RuleConditionError（让加载期发现）。"""
    with pytest.raises(RuleConditionError):
        safe_eval_condition("", {"value": 1})


def test_safe_eval_condition_disallowed_name_raises():
    """引用未授权字段名 → RuleConditionError。"""
    with pytest.raises(RuleConditionError):
        safe_eval_condition("import_this > 0", {})
    with pytest.raises(RuleConditionError):
        safe_eval_condition("__import__('os')", {})


def test_safe_eval_condition_disallowed_node_raises():
    """Function call / attribute access 等高危节点 → RuleConditionError。"""
    # 函数调用被禁止
    with pytest.raises(RuleConditionError):
        safe_eval_condition("abs(value) > 0", {"value": -1})


def test_safe_eval_condition_no_exec_eval_arbitrary():
    """禁止执行任意代码：含 `;` / 赋值 解析失败 → 异常。"""
    # 赋值是 Syntax 错误（mode='eval' 不允许）
    with pytest.raises(RuleConditionError):
        safe_eval_condition("value = 6.4", {"value": 6.4})


# ---------------------------------------------------------------------------
# load_rules
# ---------------------------------------------------------------------------


def test_load_critical_yaml(critical_rules):
    """critical.yaml 加载 ≥5 条规则 + rule_id 非空 + severity=critical。"""
    assert len(critical_rules) >= 5
    for r in critical_rules:
        assert r.rule_id, f"missing rule_id: {r}"
        assert r.condition, f"missing condition: {r}"
        assert r.severity == "critical"
        assert r.items, f"missing items: {r}"
        assert r.evidence_template, f"missing template: {r}"


def test_load_abnormal_yaml():
    """abnormal.yaml 加载 ≥5 条 + severity=abnormal。"""
    rules = load_rules([ABNORMAL_YAML])
    assert len(rules) >= 5
    assert all(r.severity == "abnormal" for r in rules)


def test_load_multiple_files(all_rules):
    """critical + abnormal 一起加载 → 总数 ≥10。"""
    assert len(all_rules) >= 10


def test_load_missing_file_does_not_raise(tmp_path):
    """不存在的路径 → 跳过，不抛异常。"""
    rules = load_rules([tmp_path / "no_such.yaml"])
    assert rules == []


def test_load_invalid_yaml_returns_empty(tmp_path):
    """YAML 解析失败 → 跳过，不抛异常。"""
    bad = tmp_path / "bad.yaml"
    bad.write_text(":\n-- broken: : :", encoding="utf-8")
    rules = load_rules([bad])
    assert rules == []


def test_load_skips_entries_without_rule_id(tmp_path):
    """缺 rule_id 的条目直接跳过。"""
    f = tmp_path / "r.yaml"
    f.write_text("- condition: 'value > 0'\n- rule_id: 'X'\n  condition: 'value > 0'\n",
                 encoding="utf-8")
    rules = load_rules([f])
    assert len(rules) == 1
    assert rules[0].rule_id == "X"


def test_load_invalid_severity_falls_back_to_info(tmp_path):
    """severity 不在白名单 → info 兜底。"""
    f = tmp_path / "r.yaml"
    f.write_text("- rule_id: 'X'\n  severity: 'super-critical'\n  condition: 'value > 0'\n",
                 encoding="utf-8")
    rules = load_rules([f])
    assert rules[0].severity == "info"


# ---------------------------------------------------------------------------
# parse_items
# ---------------------------------------------------------------------------


def test_parse_items_flat_dict():
    """扁平 dict 解析 → list[dict] 含 code/name/value。"""
    parsed = parse_items('{"K": 6.4, "Na": 138}')
    assert len(parsed) == 2
    by_code = {it["code"]: it for it in parsed}
    assert by_code["K"]["value"] == 6.4
    assert by_code["K"]["name"] == "K"


def test_parse_items_nested_dict():
    """嵌套 dict 解析：value/unit/ref_low/ref_high 全字段。"""
    parsed = parse_items('{"K": {"value": 6.4, "unit": "mmol/L", "ref_low": 3.5, "ref_high": 5.5}}')
    assert len(parsed) == 1
    it = parsed[0]
    assert it["code"] == "K"
    assert it["value"] == 6.4
    assert it["unit"] == "mmol/L"
    assert it["ref_low"] == 3.5


def test_parse_items_list_of_dict():
    """list-of-dict 解析。"""
    parsed = parse_items(
        '[{"code": "K", "value": 6.4, "unit": "mmol/L"}, {"code": "Na", "value": 140}]'
    )
    assert len(parsed) == 2
    assert parsed[0]["code"] == "K"


def test_parse_items_invalid_returns_empty():
    """非法 JSON → 空列表。"""
    assert parse_items("not json") == []
    assert parse_items("") == []


# ---------------------------------------------------------------------------
# find_matching_item
# ---------------------------------------------------------------------------


def test_find_matching_item_by_code():
    """rule items ["K"] 命中 items_json 中 code="K"。"""
    parsed = parse_items('{"K": 6.4, "Na": 138}')
    item = find_matching_item(["K"], parsed)
    assert item is not None
    assert item["code"] == "K"


def test_find_matching_item_by_chinese_name_via_code_map(code_map):
    """rule items ["钾"] 通过 code_map.find_by_name_zh 命中。"""
    parsed = parse_items('{"K": 6.4, "Na": 138}')
    item = find_matching_item(["钾"], parsed, code_map=code_map)
    assert item is not None
    assert item["code"] == "K"


def test_find_matching_item_no_match_returns_none():
    """rule items 与 parsed 无交集 → None。"""
    parsed = parse_items('{"K": 6.4}')
    item = find_matching_item(["Z"], parsed)
    assert item is None


def test_find_matching_item_empty_inputs():
    """空 items 或空 parsed → None，不抛异常。"""
    assert find_matching_item([], parse_items('{"K":1}')) is None
    assert find_matching_item(["K"], []) is None


# ---------------------------------------------------------------------------
# render_evidence
# ---------------------------------------------------------------------------


def test_render_evidence_basic():
    """模板占位 → 实际值。"""
    out = render_evidence(
        "K 值 {value} {unit}，参考 {ref_low}-{ref_high}",
        {"value": 6.4, "unit": "mmol/L", "ref_low": 3.5, "ref_high": 5.5},
    )
    assert out == "K 值 6.4 mmol/L，参考 3.5-5.5"


def test_render_evidence_missing_value_renders_question_mark():
    """缺 ref_low/ref_high → "?"。"""
    out = render_evidence(
        "K 值 {value} 参考 {ref_low}-{ref_high}",
        {"value": 6.4, "unit": "mmol/L", "ref_low": None, "ref_high": None},
    )
    assert "?" in out
    assert "6.4" in out


def test_render_evidence_empty_template_returns_empty():
    """空模板 → 空字符串。"""
    assert render_evidence("", {"value": 1}) == ""


# ---------------------------------------------------------------------------
# evaluate：核心入口
# ---------------------------------------------------------------------------


def test_evaluate_k_critical_hit(critical_rules):
    """K=6.4 命中 R-CRIT-K-001 + evidence_line_no + specimen_id。"""
    rows = [_row(specimen="SP-K-CRIT", items={"K": 6.4, "Na": 138})]
    hits, no_match = evaluate(rows, critical_rules)

    assert no_match == []  # 该行至少有一条命中 → 不进 no_match
    assert len(hits) == 1
    hit = hits[0]
    assert isinstance(hit, RuleHit)
    assert hit.rule_id == "R-CRIT-K-001"
    assert hit.specimen_id == "SP-K-CRIT"
    assert hit.severity == "critical"
    assert "6.4" in hit.evidence_text
    assert hit.matched_item_code == "K"
    assert hit.matched_item_value == 6.4


def test_evidence_line_no(critical_rules):
    """evidence_line_no：默认 offset=2（CSV header=1, 数据行从 2 开始）。"""
    rows = [
        _row(specimen="S1", items={"K": 6.4}),                    # line_no=2
        _row(specimen="S2", items={"K": 4.2}),                    # line_no=3
        _row(specimen="S3", items={"K": 7.0}),                    # line_no=4
    ]
    hits, _ = evaluate(rows, critical_rules)
    assert len(hits) == 2  # S2 正常 → 无命中
    line_nos = sorted(h["evidence_line_no"] if isinstance(h, dict) else h.evidence_line_no
                      for h in hits)
    assert line_nos == [2, 4]


def test_evidence_line_no_override(critical_rules):
    """行内 _line_no 字段覆盖默认 offset。"""
    rows = [
        _row(specimen="S1", items={"K": 6.4}, line_no=42),
    ]
    hits, _ = evaluate(rows, critical_rules)
    assert hits[0].evidence_line_no == 42


def test_no_match_returns_empty(critical_rules):
    """所有值正常 → hits 空 + no_match 含该 specimen。"""
    rows = [
        _row(specimen="S-NORM-1", items={"K": 4.2, "Na": 140, "Glu": 92}),
        _row(specimen="S-NORM-2", items={"K": 4.0, "Na": 138, "Glu": 95}),
    ]
    hits, no_match = evaluate(rows, critical_rules)
    assert hits == []
    assert sorted(no_match) == ["S-NORM-1", "S-NORM-2"]


def test_evaluate_multiple_hits_one_specimen(all_rules):
    """同一行多条规则命中（critical + abnormal 都覆盖）。"""
    # K=5.8 → R-CRIT-K-001 不命中（>6.0）但 R-ABN-K-HIGH 命中（>5.5 且 ≤6.0）
    rows = [_row(specimen="S-MULTI", items={"K": 5.8, "Na": 150})]
    hits, _ = evaluate(rows, all_rules)
    rule_ids = {h.rule_id for h in hits}
    assert "R-ABN-K-HIGH" in rule_ids
    assert "R-ABN-NA-HIGH" in rule_ids
    # critical 不应命中
    assert not any(h.severity == "critical" for h in hits)


def test_evaluate_no_match_vs_hit_split(critical_rules):
    """混合数据：部分命中 + 部分未命中 → no_match 仅含未命中者。"""
    rows = [
        _row(specimen="S-HIT", items={"K": 6.4}),       # 命中
        _row(specimen="S-MISS", items={"K": 4.2}),      # 未命中
        _row(specimen="S-AGAIN-HIT", items={"K": 7.0}),  # 命中
    ]
    hits, no_match = evaluate(rows, critical_rules)
    hit_specimens = {h.specimen_id for h in hits}
    assert hit_specimens == {"S-HIT", "S-AGAIN-HIT"}
    assert no_match == ["S-MISS"]


def test_evaluate_chinese_name_with_code_map(critical_rules, code_map):
    """rule items 含 LOINC code：items=LP14786-8 → 匹配 items_json 的 K。"""
    # 临时构造一条用 LP14786-8 的规则（避免污染 fixture YAML）
    rule = Rule(
        rule_id="R-CRIT-K-LOINC",
        items=["LP14786-8"],
        condition="value > 6.0",
        severity="critical",
        evidence_template="K 危急（用 LOINC code 引用）",
    )
    rows = [_row(specimen="S-LOINC", items={"K": 6.4})]
    hits, _ = evaluate(rows, [rule], code_map=code_map)
    assert len(hits) == 1
    assert hits[0].rule_id == "R-CRIT-K-LOINC"


def test_evaluate_with_invalid_items_json_returns_no_match(critical_rules):
    """items_json 解析失败 → 该行视为未命中（不抛异常）。"""
    rows = [
        _row(specimen="S-BAD", items="this is not json"),  # type: ignore[arg-type]
    ]
    hits, no_match = evaluate(rows, critical_rules)
    assert hits == []
    assert no_match == ["S-BAD"]


def test_evaluate_with_missing_specimen_skipped(critical_rules):
    """缺 specimen_id 的行直接跳过（不进 no_match）。"""
    rows = [
        {**_row(specimen="S-OK", items={"K": 6.4}), "specimen_id": ""},
    ]
    hits, no_match = evaluate(rows, critical_rules)
    assert hits == []
    assert no_match == []


def test_evaluate_rulehit_to_dict_roundtrip(critical_rules):
    """RuleHit.to_dict() 字段完整（供 audit / report 序列化）。"""
    rows = [_row(specimen="S-DICT", items={"K": 6.4})]
    hits, _ = evaluate(rows, critical_rules)
    d = hits[0].to_dict()
    expected_keys = {
        "rule_id", "specimen_id", "severity", "evidence_text",
        "evidence_line_no", "matched_item_name", "matched_item_value",
        "matched_item_unit", "matched_item_code", "rule_version",
        "evidence_template",
    }
    assert expected_keys.issubset(set(d.keys()))
    assert d["rule_id"] == "R-CRIT-K-001"
    assert d["severity"] == "critical"


def test_evaluate_pipeline_rule_hits_compatible(critical_rules):
    """hits 可直接喂给 pipeline.TaskResult.rule_hits（List[Dict]）。"""
    rows = [_row(specimen="S-PIPE", items={"K": 6.4})]
    hits, _ = evaluate(rows, critical_rules)
    serialized = [h.to_dict() for h in hits]
    # TaskResult 期望 List[Dict[str, Any]]，这里已是 list of dict
    assert isinstance(serialized, list)
    assert isinstance(serialized[0], dict)
    assert serialized[0]["rule_id"] == "R-CRIT-K-001"


def test_evaluate_with_chinese_rule_items_no_codemap(critical_rules):
    """无 code_map 时中文规则 items 不命中（不抛异常）。"""
    rows = [_row(specimen="S-ZH", items={"K": 6.4})]
    rule = Rule(
        rule_id="R-ZH-NO-CM",
        items=["钾"],
        condition="value > 6.0",
        severity="critical",
        evidence_template="K 危急",
    )
    hits, _ = evaluate(rows, [rule], code_map=None)
    assert hits == []


def test_evaluate_combined_critical_and_abnormal_no_overlap(all_rules):
    """K=5.8 应只命中 R-ABN-K-HIGH；K=6.5 应只命中 R-CRIT-K-001。"""
    rows = [
        _row(specimen="S-ABN", items={"K": 5.8}),     # 5.5 < K ≤ 6.0 → ABN
        _row(specimen="S-CRIT", items={"K": 6.5}),    # K > 6.0 → CRIT
    ]
    hits, _ = evaluate(rows, all_rules)
    by_spec = {h.specimen_id: h.severity for h in hits}
    assert by_spec["S-ABN"] == "abnormal"
    assert by_spec["S-CRIT"] == "critical"
    # S-ABN 不能既在 ABN 又在 CRIT（防止阈值边界重复）
    abn_hits = [h for h in hits if h.specimen_id == "S-ABN"]
    assert len(abn_hits) == 1
    crit_hits = [h for h in hits if h.specimen_id == "S-CRIT"]
    assert len(crit_hits) == 1


# ---------------------------------------------------------------------------
# 单位换算 / 字段缺失降级（task 6）
# ---------------------------------------------------------------------------


@pytest.fixture
def unit_conversions() -> list:
    """加载内置 units.yaml。"""
    assert UNITS_YAML.exists(), f"missing fixture: {UNITS_YAML}"
    convs = load_unit_conversions(UNITS_YAML)
    assert len(convs) >= 5, f"units.yaml 应至少 5 条换算，实际 {len(convs)}"
    return convs


def test_load_units_yaml(unit_conversions):
    """units.yaml 加载 ≥5 条 + 必备字段 (item_code/src_unit/dst_unit/factor)。"""
    for c in unit_conversions:
        assert c.item_code, f"missing item_code: {c}"
        assert c.src_unit, f"missing src_unit: {c}"
        assert c.dst_unit, f"missing dst_unit: {c}"
        assert isinstance(c.factor, float)
    # 至少覆盖 Glu/Cr/K 三类常见换算
    item_codes = {c.item_code for c in unit_conversions}
    assert {"K", "Glu", "Cr"}.issubset(item_codes)


def test_load_units_missing_file_does_not_raise(tmp_path):
    """不存在的路径 → 空列表，不抛异常。"""
    assert load_unit_conversions(tmp_path / "no_such.yaml") == []


def test_load_units_invalid_yaml_returns_empty(tmp_path):
    """YAML 解析失败 → 空列表。"""
    bad = tmp_path / "bad.yaml"
    bad.write_text(":\n-- broken: : :", encoding="utf-8")
    assert load_unit_conversions(bad) == []


def test_load_units_skips_entries_missing_required_fields(tmp_path):
    """缺 item_code/src_unit/dst_unit 的条目跳过。"""
    f = tmp_path / "r.yaml"
    f.write_text(
        "conversions:\n"
        "  - item_code: K\n"
        "    src_unit: mmol/L\n"
        "    dst_unit: mEq/L\n"
        "  - item_code: ''\n"
        "    src_unit: mmol/L\n"
        "    dst_unit: mEq/L\n"
        "  - item_code: Na\n"
        "    src_unit: ''\n"
        "    dst_unit: mEq/L\n",
        encoding="utf-8",
    )
    convs = load_unit_conversions(f)
    # 仅第一条合法
    assert len(convs) == 1
    assert convs[0].item_code == "K"


# ---------------------------------------------------------------------------
# normalize_value
# ---------------------------------------------------------------------------


def test_normalize_value_same_unit_returns_value():
    """src_unit == dst_unit → 原值 float。"""
    assert normalize_value(6.4, "mmol/L", "mmol/L") == 6.4
    assert normalize_value("5.5", "mg/dL", "mg/dL") == 5.5  # 字符串数字


def test_normalize_value_none_returns_none():
    """value=None / unit=None → None，不抛异常（task 6 边界）。"""
    assert normalize_value(None, "mmol/L", "mEq/L") is None
    assert normalize_value(6.4, None, "mEq/L") is None
    assert normalize_value(None, None, "mEq/L") is None
    assert normalize_value(6.4, "", "mEq/L") is None


def test_normalize_value_unconvertible_string_returns_none():
    """value 是字符串且不可转 float → None。"""
    assert normalize_value("not a number", "mmol/L", "mEq/L") is None


def test_normalize_value_no_matching_conversion_returns_none():
    """单位未在换算表中 → None。"""
    out = normalize_value(1.0, "unknown_unit", "mmol/L", conversions=[])
    assert out is None


def test_normalize_value_global_match_when_item_code_absent():
    """无 item_code 时按 (src_unit, dst_unit) 全局匹配。"""
    convs = [
        __import__("lab_report_explainer.rules_engine", fromlist=["UnitConversion"])
        .UnitConversion(item_code="K", src_unit="mmol/L", dst_unit="mEq/L", factor=1.0)
    ]
    out = normalize_value(5.0, "mmol/L", "mEq/L", conversions=convs, item_code=None)
    assert out == 5.0


def test_normalize_value_item_code_preferred_over_global():
    """item_code 精确匹配优先于全局匹配。"""
    # 两条换算：全局 mmol/L→mEq/L factor=1.0；K specific mmol/L→mEq/L factor=2.0
    UnitConversion = __import__(
        "lab_report_explainer.rules_engine", fromlist=["UnitConversion"]
    ).UnitConversion
    convs = [
        UnitConversion(item_code="K", src_unit="mmol/L", dst_unit="mEq/L", factor=2.0),
        UnitConversion(item_code="Na", src_unit="mmol/L", dst_unit="mEq/L", factor=1.0),
    ]
    out_k = normalize_value(5.0, "mmol/L", "mEq/L", conversions=convs, item_code="K")
    out_na = normalize_value(5.0, "mmol/L", "mEq/L", conversions=convs, item_code="Na")
    assert out_k == 10.0  # K 用 factor=2.0
    assert out_na == 5.0  # Na 用 factor=1.0


def test_unit_conversion_glucose(unit_conversions):
    """Glu mg/dL → mmol/L 换算（180 mg/dL ≈ 9.99 mmol/L）。"""
    out = normalize_value(
        180.0, "mg/dL", "mmol/L",
        conversions=unit_conversions, item_code="Glu",
    )
    assert out is not None
    assert abs(out - 9.99) < 0.05


def test_unit_conversion_creatinine(unit_conversions):
    """Cr mg/dL → μmol/L（1.2 mg/dL ≈ 106.08 μmol/L）。"""
    out = normalize_value(
        1.2, "mg/dL", "μmol/L",
        conversions=unit_conversions, item_code="Cr",
    )
    assert out is not None
    assert abs(out - 106.08) < 0.5


def test_unit_conversion_hemoglobin(unit_conversions):
    """Hb g/dL → g/L（13.5 g/dL = 135 g/L）。"""
    out = normalize_value(
        13.5, "g/dL", "g/L",
        conversions=unit_conversions, item_code="Hb",
    )
    assert out == 135.0


# ---------------------------------------------------------------------------
# evaluate 单位归一化（task 6 端到端）
# ---------------------------------------------------------------------------


def test_evaluate_no_target_units_means_no_conversion(critical_rules, unit_conversions):
    """target_units 不传 → 旧行为：unit 缺失不阻止规则评估。"""
    rows = [_row(specimen="S-NO-TARGET", items={"K": 6.4})]
    hits, _ = evaluate(
        rows, critical_rules,
        unit_conversions=unit_conversions,
        # target_units 不传
    )
    assert len(hits) == 1
    assert hits[0].rule_id == "R-CRIT-K-001"


def test_evaluate_unit_conversion_triggers_critical_after_conversion(
    critical_rules, unit_conversions
):
    """LIS 给出 K=6.4 mEq/L，target_units=mmol/L → 转换后命中 R-CRIT-K-001。"""
    rows = [_row(specimen="S-K-MEQL", items={
        "K": {"value": 6.4, "unit": "mEq/L"},
        "Na": 140,
    })]
    warnings: list = []
    hits, _ = evaluate(
        rows, critical_rules,
        unit_conversions=unit_conversions,
        target_units={"K": "mmol/L"},
        warnings=warnings,
    )
    # K=6.4 mEq/L → 6.4 mmol/L（factor=1.0）→ 仍 >6.0 → R-CRIT-K-001 命中
    assert len(hits) == 1
    assert hits[0].rule_id == "R-CRIT-K-001"
    # 转换 warning 应被记录
    assert any(w.field == "unit_convert" for w in warnings)


def test_evaluate_unit_conversion_skips_when_failed(critical_rules, unit_conversions):
    """LIS 给出 K=6.4 mg/dL 但 units.yaml 无此换算 → 跳过 + warning。"""
    rows = [_row(specimen="S-K-NO-CONV", items={
        "K": {"value": 6.4, "unit": "mg/dL"},
        "Na": 140,
    })]
    warnings: list = []
    hits, _ = evaluate(
        rows, critical_rules,
        unit_conversions=unit_conversions,
        target_units={"K": "mmol/L"},
        warnings=warnings,
    )
    assert hits == []
    assert any(w.field == "unit_convert_failed" for w in warnings)


def test_evaluate_missing_value_skipped_with_warning(critical_rules, unit_conversions):
    """缺 value + target_units 配置 → 转换失败 → warning + rule skipped。"""
    rows = [_row(specimen="S-MISS-VAL", items={"K": None, "Na": 140})]
    warnings: list = []
    hits, no_match = evaluate(
        rows, critical_rules,
        unit_conversions=unit_conversions,
        target_units={"K": "mmol/L"},
        warnings=warnings,
    )
    assert hits == []
    # 该行进入 no_match（任何规则都没命中）
    assert no_match == ["S-MISS-VAL"]
    # 至少一条 unit_convert_failed warning
    assert any(w.field == "unit_convert_failed" for w in warnings)
    # warning 字段应包含 specimen_id / rule_id / code
    w = next(w for w in warnings if w.field == "unit_convert_failed")
    assert w.specimen_id == "S-MISS-VAL"
    assert w.rule_id == "R-CRIT-K-001"
    assert w.code == "K"


def test_evaluate_missing_unit_skipped_with_warning(critical_rules, unit_conversions):
    """缺 unit（None）+ target_units 配置 → 转换失败 → warning + rule skipped。"""
    rows = [_row(specimen="S-MISS-UNIT", items={"K": 6.4, "Na": 140})]
    warnings: list = []
    hits, no_match = evaluate(
        rows, critical_rules,
        unit_conversions=unit_conversions,
        target_units={"K": "mmol/L"},  # 要求换算但 unit 缺
        warnings=warnings,
    )
    assert hits == []
    assert no_match == ["S-MISS-UNIT"]
    assert any(w.field == "unit_convert_failed" for w in warnings)


def test_evaluate_no_warning_when_no_target_units_and_missing_value(critical_rules):
    """未配置 target_units 时缺 value 不产生 unit_convert_failed warning（不打扰旧调用）。"""
    rows = [_row(specimen="S-LEGACY", items={"K": None, "Na": 140})]
    warnings: list = []
    hits, no_match = evaluate(rows, critical_rules, warnings=warnings)
    # 缺 value + 不要求换算 → 走 safe_eval_condition 自然返回 False
    assert hits == []
    assert no_match == ["S-LEGACY"]
    # 不应有 unit_convert_failed warning（仅当 target_units 配置时触发）
    assert not any(w.field == "unit_convert_failed" for w in warnings)


# ---------------------------------------------------------------------------
# no_match_specimen_ids 兜底（task 6 step 3）
# ---------------------------------------------------------------------------


def test_no_match_returns_fallback_list(critical_rules):
    """所有行未命中 → 全部进 no_match 列表（供相似检索兜底）。"""
    rows = [
        _row(specimen="S-FALL-1", items={"K": 4.2, "Na": 140, "Glu": 92}),
        _row(specimen="S-FALL-2", items={"K": 4.5, "Na": 138, "Glu": 95}),
        _row(specimen="S-FALL-3", items={"K": 5.0, "Na": 142, "Glu": 90}),
    ]
    hits, no_match = evaluate(rows, critical_rules)
    assert hits == []
    assert sorted(no_match) == ["S-FALL-1", "S-FALL-2", "S-FALL-3"]
    # no_match 列表应为 List[str]（spec §2 兜底路径）
    assert all(isinstance(s, str) for s in no_match)
    # 应按字典序排序（去重 + 排序）
    assert no_match == sorted(set(no_match))


def test_mixed_hit_and_no_match_returns_split(critical_rules):
    """混合：部分命中 + 部分未命中 → no_match 仅含未命中者。"""
    rows = [
        _row(specimen="S-OK", items={"K": 6.4}),       # 命中
        _row(specimen="S-MISS", items={"K": 4.2}),      # 未命中
        _row(specimen="S-MISS-2", items={"Na": 140}),  # 未命中
    ]
    hits, no_match = evaluate(rows, critical_rules)
    hit_specimens = {h.specimen_id for h in hits}
    assert hit_specimens == {"S-OK"}
    assert sorted(no_match) == ["S-MISS", "S-MISS-2"]


def test_evaluate_with_files_passes_through_unit_args(tmp_path, unit_conversions):
    """evaluate_with_files 透传 unit_conversions / target_units / warnings。"""
    # 临时建一份 rules.yaml 含一条需要换算的规则
    rules_yaml = tmp_path / "rules.yaml"
    rules_yaml.write_text(
        "- rule_id: R-TEST-K\n"
        "  items: ['K']\n"
        "  condition: 'value > 6.0'\n"
        "  severity: 'critical'\n"
        "  evidence_template: 'K {value} {unit}'\n",
        encoding="utf-8",
    )
    rows = [_row(specimen="S-FILE", items={"K": {"value": 6.4, "unit": "mEq/L"}})]
    warnings: list = []
    hits, no_match = evaluate_with_files(
        rows, [rules_yaml],
        unit_conversions=unit_conversions,
        target_units={"K": "mmol/L"},
        warnings=warnings,
    )
    assert len(hits) == 1
    assert hits[0].rule_id == "R-TEST-K"
    assert any(w.field == "unit_convert" for w in warnings)


# ---------------------------------------------------------------------------
# 规则版本管理 + diff 工具（task 19）
# ---------------------------------------------------------------------------


@pytest.fixture
def v3_rules() -> list:
    """加载 data/rules/critical_v3.yaml。"""
    assert CRITICAL_V3_YAML.exists(), f"missing fixture: {CRITICAL_V3_YAML}"
    rules = load_rules([CRITICAL_V3_YAML])
    assert len(rules) >= 7, f"critical_v3.yaml 应至少 7 条规则，实际 {len(rules)}"
    return rules


@pytest.fixture
def v4_rules() -> list:
    """加载 data/rules/critical_v4.yaml（含新增 R-CRIT-CRP-001）。"""
    assert CRITICAL_V4_YAML.exists(), f"missing fixture: {CRITICAL_V4_YAML}"
    rules = load_rules([CRITICAL_V4_YAML])
    assert len(rules) >= 8, f"critical_v4.yaml 应至少 8 条规则，实际 {len(rules)}"
    return rules


def test_load_v3_yaml_attaches_version_and_metadata(v3_rules):
    """critical_v3.yaml 加载后每条规则带 version / updated_at / updated_by。"""
    for r in v3_rules:
        assert r.version == "v3", f"rule.version 应为 v3，实际 {r.version}"
        assert r.updated_at, f"missing updated_at: {r.rule_id}"
        assert r.updated_by, f"missing updated_by: {r.rule_id}"


def test_load_v4_yaml_attaches_version_and_metadata(v4_rules):
    """critical_v4.yaml 加载后每条规则带 version / updated_at / updated_by。"""
    for r in v4_rules:
        assert r.version == "v4"
        assert r.updated_at
        assert r.updated_by


def test_rule_signature_ignores_metadata():
    """signature() 不被 version / updated_at / updated_by / source 影响。"""
    base = Rule(
        rule_id="R-X",
        items=["K"],
        condition="value > 6.0",
        severity="critical",
        evidence_template="K {value}",
    )
    same = Rule(
        rule_id="R-X",
        items=["K"],
        condition="value > 6.0",
        severity="critical",
        evidence_template="K {value}",
        version="v4",
        updated_at="2026-09-01",
        updated_by="li.wei",
        source="/tmp/some.yaml",
    )
    diff = Rule(
        rule_id="R-X",
        items=["K"],
        condition="value > 5.8",  # 阈值变了
        severity="critical",
        evidence_template="K {value}",
    )
    assert base.signature() == same.signature()
    assert base.signature() != diff.signature()


def test_rule_registry_add_and_get_version(v3_rules, v4_rules):
    """RuleRegistry.add_version() / get_version() 基本语义。"""
    reg = RuleRegistry()
    reg.add_version(v3_rules, version="v3")
    reg.add_version(v4_rules, version="v4")

    assert reg.has_version("v3")
    assert reg.has_version("v4")
    assert not reg.has_version("v5")

    assert len(reg.get_version("v3")) == len(v3_rules)
    assert len(reg.get_version("v4")) == len(v4_rules)
    # 取出来的不能是内部 list 引用（修改外部不影响 registry）
    v3_copy = reg.get_version("v3")
    v3_copy.clear()
    assert len(reg.get_version("v3")) == len(v3_rules), (
        "get_version 必须返回内部列表拷贝，不能让外部直接修改"
    )


def test_rule_registry_keeps_multiple_versions(v3_rules, v4_rules):
    """RuleRegistry 同时持有多个版本；latest_version 为最后注册。"""
    reg = RuleRegistry()
    assert len(reg) == 0
    assert reg.latest_version() is None
    assert reg.versions() == []

    reg.add_version(v3_rules, version="v3")
    assert len(reg) == 1
    assert reg.versions() == ["v3"]
    assert reg.latest_version() == "v3"

    reg.add_version(v4_rules, version="v4")
    assert len(reg) == 2
    assert reg.versions() == ["v3", "v4"]
    assert reg.latest_version() == "v4"

    # 重排 / 多次注册同一版本（overwrite=True）→ version 集合不变
    reg.add_version(v3_rules, version="v3", overwrite=True)
    assert reg.versions() == ["v3", "v4"]
    assert len(reg.get_version("v3")) == len(v3_rules)


def test_rule_registry_infer_version_from_rules():
    """add_version 不传 version 参数时从 rules[].version 推断。"""
    rules_v5 = [
        Rule(rule_id="R1", items=["K"], condition="value > 6", severity="critical",
             evidence_template="x", version="v5"),
    ]
    reg = RuleRegistry()
    actual = reg.add_version(rules_v5)  # 不显式传 version
    assert actual == "v5"
    assert reg.has_version("v5")


def test_rule_registry_infer_version_raises_when_inconsistent():
    """规则 version 不一致时 add_version 必须抛错（避免沉默错配）。"""
    mixed = [
        Rule(rule_id="R1", items=["K"], condition="value > 6", severity="critical",
             evidence_template="x", version="v3"),
        Rule(rule_id="R2", items=["Na"], condition="value > 160", severity="critical",
             evidence_template="x", version="v4"),
    ]
    reg = RuleRegistry()
    with pytest.raises(ValueError):
        reg.add_version(mixed)


def test_rule_registry_overwrite_false_keeps_existing(v3_rules):
    """overwrite=False 时同名版本不覆盖；返回已有版本号。"""
    reg = RuleRegistry()
    reg.add_version(v3_rules, version="v3")
    sentinel = [Rule(rule_id="R-SENTINEL", items=["Z"], condition="value > 0",
                      severity="info", evidence_template="sentinel")]
    actual = reg.add_version(sentinel, version="v3", overwrite=False)
    assert actual == "v3"
    # 注册表仍是原 v3 rules（7 条），不是 sentinel
    v3_now = reg.get_version("v3")
    assert any(r.rule_id == "R-CRIT-K-001" for r in v3_now)
    assert not any(r.rule_id == "R-SENTINEL" for r in v3_now)


def test_rule_registry_all_rules_aggregates(v3_rules, v4_rules):
    """all_rules() 把所有版本的规则聚合返回。"""
    reg = RuleRegistry()
    reg.add_version(v3_rules, version="v3")
    reg.add_version(v4_rules, version="v4")
    all_ = reg.all_rules()
    assert len(all_) == len(v3_rules) + len(v4_rules)


def test_diff_versions_detects_added_removed_changed(v3_rules, v4_rules):
    """v3→v4 的 DiffReport 应正确分类 added / removed / changed / unchanged。

    数据契约（critical_v4.yaml 注释）：
    - changed: R-CRIT-K-001（6.0 → 5.8）、R-CRIT-NA-001（160 → 158）
    - added:   R-CRIT-CRP-001
    - removed: 无
    - unchanged: R-CRIT-GLU-LOW / GLU-HIGH / HB-001 / WBC-001 / PLT-001（5 条）
    """
    report = diff_rule_versions(v3_rules, v4_rules)
    assert isinstance(report, DiffReport)
    assert report.version_old == "v3"
    assert report.version_new == "v4"

    # added: R-CRIT-CRP-001
    added_ids = {r.rule_id for r in report.added}
    assert added_ids == {"R-CRIT-CRP-001"}
    assert report.n_added == 1

    # removed: 无
    assert report.n_removed == 0
    assert report.removed == []

    # changed: K 阈值 / Na 阈值
    changed_ids = {pair[0].rule_id for pair in report.changed}
    assert changed_ids == {"R-CRIT-K-001", "R-CRIT-NA-001"}
    assert report.n_changed == 2
    # 校验 changed 元组里 (old, new) 阈值确实不同
    for old, new in report.changed:
        assert old.condition != new.condition, (
            f"{old.rule_id} condition 未变化，不应进 changed"
        )

    # unchanged: 5 条
    assert sorted(report.unchanged_rule_ids) == [
        "R-CRIT-GLU-HIGH",
        "R-CRIT-GLU-LOW",
        "R-CRIT-HB-001",
        "R-CRIT-PLT-001",
        "R-CRIT-WBC-001",
    ]

    assert report.has_diff is True


def test_diff_versions_no_change_returns_empty_diff():
    """相同版本对比 → added/removed/changed 全空，has_diff=False。"""
    rules = [
        Rule(rule_id="R1", items=["K"], condition="value > 6",
             severity="critical", evidence_template="K", version="v4"),
        Rule(rule_id="R2", items=["Na"], condition="value > 160",
             severity="critical", evidence_template="Na", version="v4"),
    ]
    report = diff_rule_versions(rules, list(rules))
    assert report.n_added == 0
    assert report.n_removed == 0
    assert report.n_changed == 0
    assert report.has_diff is False


def test_diff_versions_removal_detected():
    """v_old 含某 rule_id、v_new 不含 → 进 removed。"""
    old = [
        Rule(rule_id="R1", items=["K"], condition="value > 6",
             severity="critical", evidence_template="K", version="v3"),
        Rule(rule_id="R-DEPRECATED", items=["Mg"], condition="value > 4",
             severity="critical", evidence_template="Mg", version="v3"),
    ]
    new = [
        Rule(rule_id="R1", items=["K"], condition="value > 6",
             severity="critical", evidence_template="K", version="v4"),
    ]
    report = diff_rule_versions(old, new)
    removed_ids = {r.rule_id for r in report.removed}
    assert removed_ids == {"R-DEPRECATED"}
    assert report.n_added == 0
    assert report.n_changed == 0


def test_diff_versions_aggregates_hit_diff_with_rows(v3_rules, v4_rules):
    """提供 rows 时 DiffReport 跑两次 evaluate 计算命中数差异聚合。

    K=5.9 的边界 case：
    - v3（>6.0）：不命中 R-CRIT-K-001
    - v4（>5.8）：命中 R-CRIT-K-001
    所以同一样本集应出现 hit_delta > 0。
    """
    rows = [
        _row(specimen="S-K-BOUNDARY", items={"K": 5.9}),  # v3 不命中 / v4 命中
        _row(specimen="S-K-CRIT", items={"K": 6.4}),       # v3/v4 都命中
        _row(specimen="S-CRP-NEW", items={"CRP": 250}),    # v4 新增 CRP 危急
        _row(specimen="S-NORM", items={"K": 4.2}),         # 都未命中
    ]
    report = diff_rule_versions(v3_rules, v4_rules, rows=rows)
    # v3: S-K-CRIT (1) + （S-K-BOUNDARY 不命中，S-CRP-NEW 无 CRP 规则，S-NORM 不命中）= 1
    # v4: S-K-BOUNDARY + S-K-CRIT + S-CRP-NEW = 3
    assert report.hit_diff_old == 1
    assert report.hit_diff_new == 3
    assert report.hit_delta == 2

    # per_specimen_diff: {S-K-BOUNDARY: (0,1), S-K-CRIT: (1,1), S-CRP-NEW: (0,1), S-NORM: (0,0)}
    pd = report.per_specimen_diff
    assert pd["S-K-BOUNDARY"] == (0, 1)
    assert pd["S-K-CRIT"] == (1, 1)
    assert pd["S-CRP-NEW"] == (0, 1)
    assert pd["S-NORM"] == (0, 0)


def test_diff_versions_no_rows_skips_hit_aggregation(v3_rules, v4_rules):
    """不传 rows → hit_diff_* 全部为 0（不报错）。"""
    report = diff_rule_versions(v3_rules, v4_rules)
    assert report.hit_diff_old == 0
    assert report.hit_diff_new == 0
    assert report.hit_delta == 0
    assert report.per_specimen_diff == {}


def test_diff_versions_to_dict_roundtrip(v3_rules, v4_rules):
    """DiffReport.to_dict() 输出可 JSON 序列化（含 version/added/removed/changed）。"""
    report = diff_rule_versions(v3_rules, v4_rules)
    d = report.to_dict()
    # 顶层字段
    assert d["version_old"] == "v3"
    assert d["version_new"] == "v4"
    # added 是 list[dict]，每条含 rule_id / condition
    assert isinstance(d["added"], list)
    assert d["added"][0]["rule_id"] == "R-CRIT-CRP-001"
    # changed 是 list[{old, new}]
    assert isinstance(d["changed"], list)
    assert set(d["changed"][0].keys()) == {"old", "new"}
    # JSON 可序列化
    json.dumps(d)


def test_diff_versions_infers_version_when_unset():
    """未传 version_old/new 时从 rules[].version 全集推断。"""
    old = [
        Rule(rule_id="R1", items=["K"], condition="value > 6",
             severity="critical", evidence_template="x", version="v1"),
    ]
    new = [
        Rule(rule_id="R1", items=["K"], condition="value > 6",
             severity="critical", evidence_template="x", version="v2"),
    ]
    report = diff_rule_versions(old, new)
    assert report.version_old == "v1"
    assert report.version_new == "v2"


def test_diff_versions_changed_includes_full_rule_pair(v3_rules, v4_rules):
    """changed 列表里 (old, new) 都是完整 Rule 对象（不只 rule_id）。"""
    report = diff_rule_versions(v3_rules, v4_rules)
    k_pair = next(p for p in report.changed if p[0].rule_id == "R-CRIT-K-001")
    old, new = k_pair
    # 旧版阈值 6.0 / 新版 5.8
    assert "6.0" in old.condition
    assert "5.8" in new.condition
    # updated_at / updated_by 不同
    assert old.updated_at != new.updated_at
    assert old.updated_by != new.updated_by


def test_registry_get_nonexistent_version_returns_empty():
    """get_version() 对未注册版本返回空列表（不抛异常）。"""
    reg = RuleRegistry()
    assert reg.get_version("v0") == []
    assert reg.get_version("v999") == []


# ---------------------------------------------------------------------------
# Task 20: lint_rules 静态校验
# ---------------------------------------------------------------------------

# broken_examples YAML 路径（任务 spec：3 类典型错误：item 不在 code_map /
# condition 语法错误 / severity 非法 + items 空 + duplicate rule_id）
BROKEN_DIR = ROOT / "data" / "rules" / "broken_examples"
BROKEN_ITEM_YAML = BROKEN_DIR / "01_item_not_in_codemap.yaml"
BROKEN_CONDITION_YAML = BROKEN_DIR / "02_bad_condition_syntax.yaml"
BROKEN_SEVERITY_YAML = BROKEN_DIR / "03_severity_missing_and_more.yaml"


@pytest.fixture
def code_map() -> CodeMap:
    """共享 LOINC code_map（task 4 已实现）。"""
    cm = CodeMap()
    cm.load(LOINC_CSV)  # 原地修改 cm，不取返回值（load 返回 entries 数）
    return cm


@pytest.fixture
def clean_rules() -> list:
    """一组干净规则（应当通过 lint）。"""
    return [
        Rule(
            rule_id="R-CLEAN-K-001",
            items=["K"],
            condition="value > 6.0 or value < 2.5",
            severity="critical",
            evidence_template="K 值 {value} {unit} 触发危急",
            description="钾 > 6.0 或 < 2.5 为危急值",
            version="v4",
        ),
        Rule(
            rule_id="R-CLEAN-GLU-001",
            items=["Glu"],
            condition="value < 50",
            severity="critical",
            evidence_template="Glu 值 {value} {unit} 严重低血糖",
            description="血糖 < 50 mg/dL 为低血糖危急",
            version="v4",
        ),
    ]


# ---- validate_condition_syntax 单元测试 ----


def test_validate_condition_syntax_accepts_basic_comparison():
    """基本数值比较（> / < / ==）应通过。"""
    assert validate_condition_syntax("value > 6.0") is None
    assert validate_condition_syntax("value < 2.5") is None
    assert validate_condition_syntax("value == 5.0") is None
    assert validate_condition_syntax("value >= 6.0 or value <= 2.5") is None


def test_validate_condition_syntax_accepts_boolean_operators():
    """and / or / not 应通过。"""
    assert validate_condition_syntax("value > 6.0 or value < 2.5") is None
    assert validate_condition_syntax("value > 6.0 and value < 10.0") is None
    assert validate_condition_syntax("not (value > 100)") is None


def test_validate_condition_syntax_accepts_arithmetic_operators():
    """+ / - / * / / / % / // 应通过（task 21 才真正实现评估，但 lint 接受语法）。"""
    assert validate_condition_syntax("value + 1 > 6.0") is None
    assert validate_condition_syntax("value * 2 > 100") is None
    assert validate_condition_syntax("value % 2 == 0") is None


def test_validate_condition_syntax_rejects_empty():
    """空 condition 应拒绝。"""
    assert validate_condition_syntax("") is not None
    assert validate_condition_syntax(None) is not None
    assert validate_condition_syntax("   ") is not None


def test_validate_condition_syntax_rejects_bad_syntax():
    """语法错误应拒绝并返回错误描述。"""
    err = validate_condition_syntax("value >>>> 6.0")
    assert err is not None
    assert "syntax" in err.lower() or "invalid" in err.lower()


def test_validate_condition_syntax_rejects_disallowed_field():
    """未授权字段名应拒绝。"""
    err = validate_condition_syntax("patient_age > 65")
    assert err is not None
    assert "patient_age" in err
    assert "allowed" in err.lower() or "field" in err.lower()


def test_validate_condition_syntax_rejects_function_call():
    """函数调用应拒绝（白名单外）。"""
    err = validate_condition_syntax("abs(value) > 6")
    assert err is not None


def test_validate_condition_syntax_accepts_allowed_field_names():
    """value / unit / ref_low / ref_high 四个字段名都应通过。"""
    assert validate_condition_syntax("value > 6") is None
    assert validate_condition_syntax("unit == 'mmol/L'") is None
    assert validate_condition_syntax("ref_low > 0") is None
    assert validate_condition_syntax("ref_high < 100") is None


# ---- lint_rules 单元测试 ----


def test_lint_clean_rules_returns_empty(clean_rules, code_map):
    """干净规则集 + 完整 code_map → 0 个问题（task 20 spec 要求）。"""
    issues = lint_rules(clean_rules, code_map=code_map)
    # 过滤掉纯建议性 info（description 也填了，所以 info 也是 0）
    assert len(issues) == 0, f"expected no issues, got: {[i.to_dict() for i in issues]}"


def test_lint_clean_rules_returns_empty_without_codemap(clean_rules):
    """不传 code_map 时仅校验结构，干净规则 → 0 个问题。"""
    issues = lint_rules(clean_rules, code_map=None)
    assert len(issues) == 0


def test_lint_detects_missing_rule_id(code_map):
    """rule_id 缺失 → error / RULE_ID_MISSING。"""
    rules = [
        Rule(rule_id="", items=["K"], condition="value > 6.0",
             severity="critical", evidence_template="x", description="x"),
    ]
    issues = lint_rules(rules, code_map=code_map)
    codes = [i.code for i in issues]
    assert "RULE_ID_MISSING" in codes
    miss = next(i for i in issues if i.code == "RULE_ID_MISSING")
    assert miss.severity == "error"
    assert miss.rule_id == ""


def test_lint_detects_duplicate_rule_id(code_map):
    """重复 rule_id → error / RULE_ID_DUPLICATE。"""
    rules = [
        Rule(rule_id="R-DUP", items=["K"], condition="value > 6",
             severity="critical", evidence_template="a", description="a"),
        Rule(rule_id="R-DUP", items=["Na"], condition="value > 160",
             severity="critical", evidence_template="b", description="b"),
    ]
    issues = lint_rules(rules, code_map=code_map)
    dups = [i for i in issues if i.code == "RULE_ID_DUPLICATE"]
    assert len(dups) == 1
    assert dups[0].rule_id == "R-DUP"
    assert dups[0].severity == "error"


def test_lint_detects_empty_items(code_map):
    """items 为空 → error / ITEMS_EMPTY。"""
    rules = [
        Rule(rule_id="R-EMPTY", items=[], condition="value > 5",
             severity="abnormal", evidence_template="x", description="x"),
    ]
    issues = lint_rules(rules, code_map=code_map)
    codes = [i for i in issues]
    assert any(i.code == "ITEMS_EMPTY" and i.severity == "error" for i in issues)


def test_lint_detects_missing_item_in_codemap(code_map):
    """item 不在 code_map → warning / ITEM_NOT_IN_CODE_MAP（task 20 spec 要求）。"""
    rules = [
        Rule(rule_id="R-NOITEM", items=["ZZZ_DoesNotExist"],
             condition="value > 6.0",
             severity="critical", evidence_template="x", description="x"),
    ]
    issues = lint_rules(rules, code_map=code_map)
    no_item = [i for i in issues if i.code == "ITEM_NOT_IN_CODE_MAP"]
    assert len(no_item) == 1
    assert no_item[0].severity == "warning"
    assert no_item[0].rule_id == "R-NOITEM"
    assert "ZZZ_DoesNotExist" in no_item[0].message


def test_lint_skips_item_check_when_no_codemap():
    """未传 code_map → 不校验 item。"""
    rules = [
        Rule(rule_id="R-NOITEM", items=["ZZZ_DoesNotExist"],
             condition="value > 6.0",
             severity="critical", evidence_template="x", description="x"),
    ]
    issues = lint_rules(rules, code_map=None)
    assert not any(i.code == "ITEM_NOT_IN_CODE_MAP" for i in issues)


def test_lint_detects_empty_condition(code_map):
    """condition 为空 → error / CONDITION_EMPTY。"""
    rules = [
        Rule(rule_id="R-NOCOND", items=["K"], condition="",
             severity="critical", evidence_template="x", description="x"),
    ]
    issues = lint_rules(rules, code_map=code_map)
    empties = [i for i in issues if i.code == "CONDITION_EMPTY"]
    assert len(empties) == 1
    assert empties[0].severity == "error"


def test_lint_detects_bad_condition_syntax(code_map):
    """condition 语法错误 → error / CONDITION_SYNTAX（task 20 spec 要求）。"""
    rules = [
        Rule(rule_id="R-BADSYNTAX", items=["K"], condition="value >>>> 6.0",
             severity="critical", evidence_template="x", description="x"),
    ]
    issues = lint_rules(rules, code_map=code_map)
    syn = [i for i in issues if i.code == "CONDITION_SYNTAX"]
    assert len(syn) == 1
    assert syn[0].severity == "error"
    assert syn[0].rule_id == "R-BADSYNTAX"


def test_lint_detects_disallowed_field_in_condition(code_map):
    """condition 中未授权字段名 → error / CONDITION_DISALLOWED_NAME。"""
    rules = [
        Rule(rule_id="R-BADFIELD", items=["K"], condition="patient_age > 65",
             severity="critical", evidence_template="x", description="x"),
    ]
    issues = lint_rules(rules, code_map=code_map)
    bad = [i for i in issues if i.code == "CONDITION_DISALLOWED_NAME"]
    assert len(bad) == 1
    assert bad[0].severity == "error"
    assert "patient_age" in bad[0].message


def test_lint_detects_invalid_severity(code_map):
    """severity 不在白名单 → warning / SEVERITY_INVALID。"""
    rules = [
        Rule(rule_id="R-BADSEV", items=["K"], condition="value > 6.0",
             severity="urgent", evidence_template="x", description="x"),
    ]
    issues = lint_rules(rules, code_map=code_map)
    sev = [i for i in issues if i.code == "SEVERITY_INVALID"]
    assert len(sev) == 1
    assert sev[0].severity == "warning"
    assert "urgent" in sev[0].message


def test_lint_detects_empty_evidence_template(code_map):
    """evidence_template 为空 → warning / EVIDENCE_TEMPLATE_EMPTY。"""
    rules = [
        Rule(rule_id="R-NOEV", items=["K"], condition="value > 6.0",
             severity="critical", evidence_template="", description="x"),
    ]
    issues = lint_rules(rules, code_map=code_map)
    ev = [i for i in issues if i.code == "EVIDENCE_TEMPLATE_EMPTY"]
    assert len(ev) == 1
    assert ev[0].severity == "warning"


def test_lint_detects_empty_description(code_map):
    """description 为空 → info / DESCRIPTION_EMPTY。"""
    rules = [
        Rule(rule_id="R-NODESC", items=["K"], condition="value > 6.0",
             severity="critical", evidence_template="x", description=""),
    ]
    issues = lint_rules(rules, code_map=code_map)
    desc = [i for i in issues if i.code == "DESCRIPTION_EMPTY"]
    assert len(desc) == 1
    assert desc[0].severity == "info"


def test_lint_returns_issue_to_dict_shape(code_map):
    """RuleIssue.to_dict() 输出可 JSON 序列化（spec §4 可审计）。"""
    rules = [
        Rule(rule_id="R-SHAPE", items=["K"], condition="value > 6",
             severity="critical", evidence_template="x", description="x",
             source="data/rules/test.yaml"),
    ]
    issues = lint_rules(rules, code_map=code_map)
    assert len(issues) == 0  # 干净
    # 手动构造一个 issue 验 to_dict
    from lab_report_explainer.rules_engine import _issue
    iss = _issue("warning", "TEST_CODE", rule_id="R-X",
                 message="m", fix_hint="h", source="s")
    d = iss.to_dict()
    assert d["severity"] == "warning"
    assert d["code"] == "TEST_CODE"
    assert d["rule_id"] == "R-X"
    assert d["message"] == "m"
    assert d["fix_hint"] == "h"
    assert d["source"] == "s"
    json.dumps(d)


# ---- lint_rules 与 broken_examples YAML 端到端 ----


def test_lint_broken_examples_detect_item_not_in_codemap(code_map):
    """01_item_not_in_codemap.yaml → ITEM_NOT_IN_CODE_MAP。"""
    rules = load_rules([BROKEN_ITEM_YAML])
    issues = lint_rules(rules, code_map=code_map)
    no_item = [i for i in issues if i.code == "ITEM_NOT_IN_CODE_MAP"]
    assert len(no_item) >= 1
    assert any("ZZZ_DoesNotExist" in i.message for i in no_item)


def test_lint_broken_examples_detect_bad_condition(code_map):
    """02_bad_condition_syntax.yaml → CONDITION_SYNTAX + CONDITION_DISALLOWED_NAME。"""
    rules = load_rules([BROKEN_CONDITION_YAML])
    issues = lint_rules(rules, code_map=code_map)
    codes = {i.code for i in issues}
    assert "CONDITION_SYNTAX" in codes
    assert "CONDITION_DISALLOWED_NAME" in codes


def test_lint_broken_examples_detect_severity_and_empty_items(code_map):
    """03_severity_missing_and_more.yaml → SEVERITY_INVALID + ITEMS_EMPTY +
    RULE_ID_DUPLICATE + EVIDENCE_TEMPLATE_EMPTY + DESCRIPTION_EMPTY。"""
    rules = load_rules([BROKEN_SEVERITY_YAML])
    issues = lint_rules(rules, code_map=code_map)
    codes = {i.code for i in issues}
    assert "SEVERITY_INVALID" in codes
    assert "ITEMS_EMPTY" in codes
    assert "RULE_ID_DUPLICATE" in codes
    assert "EVIDENCE_TEMPLATE_EMPTY" in codes
    assert "DESCRIPTION_EMPTY" in codes


def test_lint_broken_examples_all_pass_syntax_via_validate():
    """broken_examples 中故意写错的 condition 都能被 validate_condition_syntax 识别。"""
    # 注：02_bad_condition_syntax.yaml 第一条 condition "value >>>> 6.0 AND value 2.5"
    # ">>>" 不是合法 Python 算子，ast.parse 直接 SyntaxError
    err = validate_condition_syntax("value >>>> 6.0 AND value 2.5")
    assert err is not None
    # 第二条 patient_age 是未授权字段名
    err2 = validate_condition_syntax("patient_age > 65")
    assert err2 is not None
    assert "patient_age" in err2


def test_lint_with_files_loads_and_lints(code_map):
    """lint_rules_with_files()：CLI / 一站式入口（task 33 rule-lint 用）。"""
    issues = lint_rules_with_files(
        [BROKEN_ITEM_YAML, BROKEN_CONDITION_YAML, BROKEN_SEVERITY_YAML],
        code_map=code_map,
    )
    codes = {i.code for i in issues}
    # 三份 broken YAML 共有的最少预期问题
    assert "ITEM_NOT_IN_CODE_MAP" in codes
    assert "CONDITION_SYNTAX" in codes
    assert "SEVERITY_INVALID" in codes
    assert "RULE_ID_DUPLICATE" in codes


def test_lint_does_not_raise_on_empty_rules(code_map):
    """空规则列表 → 0 个问题，不抛异常。"""
    assert lint_rules([], code_map=code_map) == []
    assert lint_rules([], code_map=None) == []


def test_lint_groups_issues_by_severity(clean_rules, code_map):
    """综合测试：同时构造多类问题，按 severity 聚合。"""
    rules = [
        Rule(rule_id="R-OK", items=["K"], condition="value > 6.0",
             severity="critical", evidence_template="ok", description="ok"),
        Rule(rule_id="", items=["ZZZ"], condition="patient_age > 65",
             severity="urgent", evidence_template="", description=""),
    ]
    issues = lint_rules(rules, code_map=code_map)
    by_sev: dict = {}
    for i in issues:
        by_sev.setdefault(i.severity, []).append(i.code)

    # error 类: RULE_ID_MISSING / CONDITION_DISALLOWED_NAME
    assert "error" in by_sev
    assert "RULE_ID_MISSING" in by_sev["error"]
    assert "CONDITION_DISALLOWED_NAME" in by_sev["error"]

    # warning 类: ITEM_NOT_IN_CODE_MAP / SEVERITY_INVALID / EVIDENCE_TEMPLATE_EMPTY
    assert "warning" in by_sev
    assert "ITEM_NOT_IN_CODE_MAP" in by_sev["warning"]
    assert "SEVERITY_INVALID" in by_sev["warning"]
    assert "EVIDENCE_TEMPLATE_EMPTY" in by_sev["warning"]

    # info 类: DESCRIPTION_EMPTY
    assert "info" in by_sev
    assert "DESCRIPTION_EMPTY" in by_sev["info"]


def test_lint_returns_list_of_rule_issue_instances(code_map):
    """所有 issue 都是 RuleIssue 实例（programmatic consumption 友好）。"""
    rules = [
        Rule(rule_id="", items=[], condition="value >>>> 6",
             severity="x", evidence_template="", description=""),
    ]
    issues = lint_rules(rules, code_map=code_map)
    assert len(issues) > 0
    for i in issues:
        assert isinstance(i, RuleIssue)
        assert i.severity in {"error", "warning", "info"}


def test_lint_production_rules_clean(code_map):
    """生产规则 critical.yaml + abnormal.yaml 通过 lint（应当 0 issues 或仅 info）。"""
    rules = load_rules([CRITICAL_YAML, ABNORMAL_YAML])
    issues = lint_rules(rules, code_map=code_map)
    # 过滤掉纯建议性的 info（部分规则 description 缺失属可接受范围）
    hard_issues = [i for i in issues if i.severity in {"error", "warning"}]
    assert len(hard_issues) == 0, (
        f"production rules must lint clean: "
        f"{[i.to_dict() for i in hard_issues]}"
    )


# ---------------------------------------------------------------------------
# Task 21: 多条件 AND/OR/NOT + 组合项 + delta
# ---------------------------------------------------------------------------


def test_parse_condition_basic_returns_ast():
    """parse_condition 把合法字符串解析为 ast.Expression 节点。"""
    import ast as _ast

    tree = parse_condition("value > 6.0")
    assert isinstance(tree, _ast.Expression)
    assert isinstance(tree.body, _ast.Compare)


def test_parse_condition_and_or_not_chain():
    """AND / OR / NOT 复合：成功解析为 BoolOp + UnaryOp 链。"""
    import ast as _ast

    tree = parse_condition("(value > 6.0 and value < 10.0) or not value < 0")
    assert isinstance(tree, _ast.Expression)
    body = tree.body
    assert isinstance(body, _ast.BoolOp)
    assert isinstance(body.op, _ast.Or)
    # 第一个值是 AND 复合，第二个是 NOT 比较
    assert isinstance(body.values[0], _ast.BoolOp)
    assert isinstance(body.values[0].op, _ast.And)
    assert isinstance(body.values[1], _ast.UnaryOp)
    assert isinstance(body.values[1].op, _ast.Not)


def test_parse_condition_arithmetic_operators():
    """算术运算：BinOp 节点全部在白名单内。"""
    import ast as _ast

    for expr in ["value + 1 > 6", "value * 2 >= 10", "(value - 1) % 2 == 0", "-value > 0"]:
        tree = parse_condition(expr)
        assert isinstance(tree, _ast.Expression)


def test_parse_condition_rejects_empty():
    """空 condition 抛 RuleConditionError。"""
    with pytest.raises(RuleConditionError):
        parse_condition("")
    with pytest.raises(RuleConditionError):
        parse_condition(None)
    with pytest.raises(RuleConditionError):
        parse_condition("   ")


def test_parse_condition_rejects_bad_syntax():
    """语法错误抛 RuleConditionError。"""
    with pytest.raises(RuleConditionError):
        parse_condition("value >>>> 6.0")


def test_parse_condition_rejects_disallowed_field():
    """未授权字段名抛 RuleConditionError。"""
    with pytest.raises(RuleConditionError, match="patient_age"):
        parse_condition("patient_age > 65")
    with pytest.raises(RuleConditionError, match="secret_key"):
        parse_condition("secret_key == 'abc'")


def test_parse_condition_rejects_function_call():
    """函数调用（白名单外）抛 RuleConditionError。"""
    with pytest.raises(RuleConditionError):
        parse_condition("abs(value) > 0")
    with pytest.raises(RuleConditionError):
        parse_condition("max(value, 10) > 5")


def test_parse_condition_accepts_delta_field():
    """delta 字段名在白名单内（task 21 扩展）。"""
    # 不抛异常 = 通过
    tree = parse_condition("delta < -2.0")
    assert tree is not None
    tree2 = parse_condition("value > 5.0 and delta < -1.0")
    assert tree2 is not None


# ---- evaluate_rule 单元测试（task 21）----


def test_evaluate_rule_single_item_basic():
    """单 item + 简单 condition：行为与 safe_eval_condition 等价。"""
    rule = Rule(
        rule_id="R-SINGLE",
        items=["K"],
        condition="value > 6.0",
        severity="critical",
        evidence_template="K {value}",
    )
    parsed = [{"code": "K", "name": "K", "value": 6.4, "unit": "mmol/L",
               "ref_low": 3.5, "ref_high": 5.5}]
    hit, matched = evaluate_rule(rule, parsed)
    assert hit is True
    assert isinstance(matched, dict)
    assert matched["code"] == "K"


def test_evaluate_rule_single_item_no_hit():
    """单 item + 不满足 → hit=False, matched=None。"""
    rule = Rule(
        rule_id="R-NO-HIT",
        items=["K"],
        condition="value > 6.0",
        severity="critical",
        evidence_template="K",
    )
    parsed = [{"code": "K", "name": "K", "value": 4.2, "unit": "mmol/L"}]
    hit, matched = evaluate_rule(rule, parsed)
    assert hit is False
    assert matched is None


def test_evaluate_rule_combo_both_pass_returns_list():
    """组合项 items=[K, Cr]，两个 item 都满足 → hit=True, matched=list[2]。"""
    rule = Rule(
        rule_id="R-COMBO-PASS",
        items=["K", "Cr"],
        condition="value > 5.5",
        severity="abnormal",
        evidence_template="K 与 Cr 同时升高（K={K_value}, Cr={Cr_value}）",
    )
    parsed = [
        {"code": "K", "name": "K", "value": 6.0, "unit": "mmol/L"},
        {"code": "Cr", "name": "Cr", "value": 200.0, "unit": "umol/L"},
    ]
    hit, matched = evaluate_rule(rule, parsed)
    assert hit is True
    assert isinstance(matched, list)
    assert len(matched) == 2
    assert matched[0]["code"] == "K"
    assert matched[1]["code"] == "Cr"


def test_evaluate_rule_combo_one_fails_returns_none():
    """组合项：任一 item 不满足 → hit=False（task 21 spec 要求「全部满足」）。"""
    rule = Rule(
        rule_id="R-COMBO-FAIL",
        items=["K", "Cr"],
        condition="value > 5.5",
        severity="abnormal",
        evidence_template="combo",
    )
    # K 满足 (6.0 > 5.5)，Cr 不满足 (1.0 < 5.5)
    parsed = [
        {"code": "K", "name": "K", "value": 6.0, "unit": "mmol/L"},
        {"code": "Cr", "name": "Cr", "value": 1.0, "unit": "umol/L"},
    ]
    hit, matched = evaluate_rule(rule, parsed)
    assert hit is False
    assert matched is None


def test_evaluate_rule_combo_missing_item_returns_none():
    """组合项：某 item 在 parsed_items 中找不到 → hit=False（不抛异常）。"""
    rule = Rule(
        rule_id="R-COMBO-MISS",
        items=["K", "Cr"],
        condition="value > 5.5",
        severity="abnormal",
        evidence_template="combo",
    )
    # 只含 K
    parsed = [{"code": "K", "name": "K", "value": 6.0, "unit": "mmol/L"}]
    hit, matched = evaluate_rule(rule, parsed)
    assert hit is False
    assert matched is None


def test_evaluate_rule_combo_with_or_logic():
    """组合项 + 复合 condition：item 内可用 AND/OR/NOT。"""
    rule = Rule(
        rule_id="R-COMBO-COMPLEX",
        items=["Glu"],
        condition="value > 200 or value < 50",
        severity="abnormal",
        evidence_template="Glu {value}",
    )
    # Glu 极低
    parsed = [{"code": "Glu", "name": "Glu", "value": 45.0, "unit": "mg/dL"}]
    hit, matched = evaluate_rule(rule, parsed)
    assert hit is True
    # Glu 正常
    parsed2 = [{"code": "Glu", "name": "Glu", "value": 92.0, "unit": "mg/dL"}]
    hit2, matched2 = evaluate_rule(rule, parsed2)
    assert hit2 is False


def test_evaluate_rule_delta_basic():
    """delta condition：当前 Hb 较上次下降 > 2 → 命中。"""
    rule = Rule(
        rule_id="R-DELTA-HB",
        items=["Hb"],
        condition="delta < -2.0",
        severity="abnormal",
        evidence_template="Hb 下降 {abs_delta}",
    )
    parsed = [{"code": "Hb", "name": "Hb", "value": 8.0, "unit": "g/dL"}]
    history = [
        {"items_json": json.dumps(
            {"Hb": {"value": 12.0, "unit": "g/dL"}}, ensure_ascii=False
        )},
    ]
    hit, matched = evaluate_rule(rule, parsed, history=history)
    assert hit is True
    assert matched["code"] == "Hb"


def test_evaluate_rule_delta_no_history_returns_no_hit():
    """delta condition 但 history 为空 → delta=None → 不命中（不抛异常）。"""
    rule = Rule(
        rule_id="R-DELTA-NO-HIST",
        items=["Hb"],
        condition="delta < -2.0",
        severity="abnormal",
        evidence_template="Hb drop",
    )
    parsed = [{"code": "Hb", "name": "Hb", "value": 8.0, "unit": "g/dL"}]
    hit, matched = evaluate_rule(rule, parsed, history=None)
    assert hit is False
    assert matched is None


def test_evaluate_rule_delta_no_previous_value_returns_no_hit():
    """delta condition 但 history 中没有该 item → 不命中。"""
    rule = Rule(
        rule_id="R-DELTA-NO-PREV",
        items=["Hb"],
        condition="delta < -2.0",
        severity="abnormal",
        evidence_template="Hb drop",
    )
    parsed = [{"code": "Hb", "name": "Hb", "value": 8.0, "unit": "g/dL"}]
    # history 含 K 但不含 Hb
    history = [
        {"items_json": json.dumps({"K": {"value": 4.5, "unit": "mmol/L"}}, ensure_ascii=False)},
    ]
    hit, matched = evaluate_rule(rule, parsed, history=history)
    assert hit is False


def test_evaluate_rule_delta_rises_no_hit():
    """delta 上升而非下降 → condition 不满足 → 不命中。"""
    rule = Rule(
        rule_id="R-DELTA-RISE",
        items=["Hb"],
        condition="delta < -2.0",
        severity="abnormal",
        evidence_template="Hb drop",
    )
    parsed = [{"code": "Hb", "name": "Hb", "value": 12.0, "unit": "g/dL"}]
    history = [
        {"items_json": json.dumps({"Hb": {"value": 10.0, "unit": "g/dL"}}, ensure_ascii=False)},
    ]
    hit, matched = evaluate_rule(rule, parsed, history=history)
    assert hit is False


def test_evaluate_rule_delta_with_list_items_format():
    """history 用 list[dict] 形态传 items（与 io_utils.parse_items 等价）。"""
    rule = Rule(
        rule_id="R-DELTA-LIST",
        items=["Hb"],
        condition="delta < -2.0",
        severity="abnormal",
        evidence_template="Hb drop",
    )
    parsed = [{"code": "Hb", "name": "Hb", "value": 8.0, "unit": "g/dL"}]
    history = [
        {"items": [{"code": "Hb", "value": 12.0, "unit": "g/dL"}]},
    ]
    hit, matched = evaluate_rule(rule, parsed, history=history)
    assert hit is True


def test_evaluate_rule_empty_inputs():
    """空 parsed / 空 rule.items → hit=False, matched=None，不抛异常。"""
    rule = Rule(
        rule_id="R-EMPTY",
        items=["K"],
        condition="value > 0",
        severity="info",
        evidence_template="x",
    )
    hit, matched = evaluate_rule(rule, [])
    assert hit is False
    assert matched is None

    rule2 = Rule(rule_id="R-NO-ITEMS", items=[], condition="value > 0",
                 severity="info", evidence_template="x")
    hit2, matched2 = evaluate_rule(rule2, [{"code": "K", "value": 1}])
    assert hit2 is False


# ---- evaluate() 集成测试：combo / delta 在端到端管道里 ----


def test_evaluate_with_combo_rule_hits():
    """evaluate() 跑组合项规则：K 与 Cr 同时超阈值 → 命中。"""
    rules = load_rules([ABNORMAL_YAML])
    combo_rule = next(r for r in rules if r.rule_id == "R-ABN-K-CR-COMBO")
    rows = [_row(
        specimen="S-COMBO-OK",
        items={
            "K": {"value": 6.0, "unit": "mmol/L"},
            "Cr": {"value": 200.0, "unit": "umol/L"},
        },
    )]
    hits, _ = evaluate(rows, [combo_rule])
    assert len(hits) == 1
    hit = hits[0]
    assert hit.rule_id == "R-ABN-K-CR-COMBO"
    assert "K" in hit.evidence_text or "Cr" in hit.evidence_text


def test_evaluate_with_combo_rule_no_hit_when_one_below():
    """evaluate() 跑组合项规则：Cr 不超阈值 → 不命中。"""
    rules = load_rules([ABNORMAL_YAML])
    combo_rule = next(r for r in rules if r.rule_id == "R-ABN-K-CR-COMBO")
    rows = [_row(
        specimen="S-COMBO-FAIL",
        items={
            "K": {"value": 6.0, "unit": "mmol/L"},
            "Cr": {"value": 1.0, "unit": "umol/L"},
        },
    )]
    hits, _ = evaluate(rows, [combo_rule])
    assert hits == []


def test_evaluate_with_delta_rule_hits(critical_rules):
    """evaluate() 跑 delta 规则：Hb 较上次下降 > 2 → 命中（带 history）。"""
    rules = load_rules([ABNORMAL_YAML])
    delta_rule = next(r for r in rules if r.rule_id == "R-ABN-HB-DELTA-DROP")
    rows = [_row(
        specimen="S-DELTA-OK",
        items={"Hb": {"value": 8.0, "unit": "g/dL"}},
    )]
    history = [[{
        "items_json": json.dumps({"Hb": {"value": 12.0, "unit": "g/dL"}}, ensure_ascii=False),
    }]]
    hits, _ = evaluate(rows, [delta_rule], history=history)
    assert len(hits) == 1
    hit = hits[0]
    assert hit.rule_id == "R-ABN-HB-DELTA-DROP"
    assert "Hb" in hit.evidence_text


def test_evaluate_with_delta_rule_no_hit_without_history():
    """evaluate() 跑 delta 规则：history 为空 → 不命中。"""
    rules = load_rules([ABNORMAL_YAML])
    delta_rule = next(r for r in rules if r.rule_id == "R-ABN-HB-DELTA-DROP")
    rows = [_row(
        specimen="S-DELTA-NO-HIST",
        items={"Hb": {"value": 8.0, "unit": "g/dL"}},
    )]
    hits, _ = evaluate(rows, [delta_rule])  # 不传 history
    assert hits == []


def test_evaluate_combo_routes_to_combo_path_not_old_path(critical_rules):
    """组合项规则不污染单 item 旧路径：单独 K 高但不满足 combo 时不命中。"""
    rules = load_rules([ABNORMAL_YAML])
    combo_rule = next(r for r in rules if r.rule_id == "R-ABN-K-CR-COMBO")
    # 只含 K，Cr 缺失 → combo 不命中
    rows = [_row(
        specimen="S-K-ONLY",
        items={"K": {"value": 6.0, "unit": "mmol/L"}},
    )]
    hits, _ = evaluate(rows, [combo_rule])
    assert hits == []

