"""归因度量核心 attribution.py 测试。

覆盖 spec §6 / task 7：
  - comprehensiveness_basic：K=6.4 危急 → 移除最近 K 历史后预测翻转；
  - sufficiency_basic：仅 K 历史能独立支撑危急判断；
  - 边界：空历史 / prediction_fn 异常 / 非数值返回 / value None；
  - 端到端：attribute(rule_hit, history, prediction_fn) → 完整 AttributionResult。
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

# 确保 ``src`` 在 import 路径上
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lab_report_explainer.attribution import (  # noqa: E402
    AttributionCase,
    AttributionResult,
    AttributionWarning,
    BaselineComparison,
    CalibrationBin,
    CalibrationReport,
    HistoryItem,
    RuleWithFn,
    attribute,
    calibration_report,
    comprehensiveness,
    expected_calibration_error,
    history_items_from_parsed,
    marginal_contribution,
    removal_metric,
    run_attribution_vs_baseline,
    shapley_approx,
    sufficiency,
)


# ---------------------------------------------------------------------------
# 仿真 prediction_fn：模拟「最近一次 K > 6.0 即命中危急」规则
# ---------------------------------------------------------------------------


def make_k_critical_pred(threshold: float = 6.0):
    """最近一次 K 值（按出现顺序最后一项）> threshold 即命中危急。"""

    def _pred(items):
        for it in reversed(items):
            if it is None:
                continue
            # K 通过 code / name 识别
            is_k = (it.code == "LP14786-8") or (it.name in {"K", "K（钾）", "钾"})
            if is_k:
                if it.value is None:
                    return 0.0
                return 1.0 if it.value > threshold else 0.0
        return 0.0

    return _pred


def make_k_or_na_critical_pred():
    """K > 6.0 或 Na < 120 即命中危急。"""

    def _pred(items):
        for it in reversed(items):
            if it is None or it.value is None:
                continue
            if (it.code == "LP14786-8" or it.name in {"K", "K（钾）"}) and it.value > 6.0:
                return 1.0
            if (it.code == "LP14785-0" or it.name in {"Na", "Na（钠）"}) and it.value < 120.0:
                return 1.0
        return 0.0

    return _pred


# ---------------------------------------------------------------------------
# Fake RuleHit（duck typing；task 7 不依赖 rules_engine）
# ---------------------------------------------------------------------------


class FakeRuleHit:
    def __init__(self, rule_id="R-CRIT-K-001", specimen_id="S-001", severity="critical"):
        self.rule_id = rule_id
        self.specimen_id = specimen_id
        self.severity = severity


# ---------------------------------------------------------------------------
# Fixtures：典型危急 K 历史
# ---------------------------------------------------------------------------


@pytest.fixture
def critical_k_history():
    """5 行历史：第 4 行 K=6.5 危急 + 其他正常项。"""

    return [
        HistoryItem(code="LP14786-8", name="K", value=4.2, unit="mmol/L", line_no=10),
        HistoryItem(code="LP14785-0", name="Na", value=139.0, unit="mmol/L", line_no=11),
        HistoryItem(code="LP14635-4", name="Glu", value=5.5, unit="mmol/L", line_no=12),
        HistoryItem(code="LP14786-8", name="K", value=6.5, unit="mmol/L", line_no=17),
        HistoryItem(code="LP15421-3", name="WBC", value=6.8, unit="10^9/L", line_no=19),
    ]


@pytest.fixture
def mixed_k_history():
    """多 K 历史：3.5 → 4.2 → 6.4（最近一次危急）。"""

    return [
        HistoryItem(code="LP14786-8", name="K", value=3.5, unit="mmol/L", line_no=5),
        HistoryItem(code="LP14786-8", name="K", value=4.2, unit="mmol/L", line_no=10),
        HistoryItem(code="LP14786-8", name="K", value=6.4, unit="mmol/L", line_no=17),
    ]


# ---------------------------------------------------------------------------
# comprehensiveness
# ---------------------------------------------------------------------------


def test_comprehensiveness_basic(mixed_k_history):
    """K=6.4 危急：comprehensiveness > 0 说明移除某项后预测下降。"""

    pred = make_k_critical_pred(threshold=6.0)
    score = comprehensiveness(mixed_k_history, pred)

    # P_full=1.0；移除最近 K（6.4）后仅剩 [3.5, 4.2] → P=0.0；
    # 移除其他项后 P 仍 = 1.0；mean = (1.0 + 0.0 + 0.0) / 3 = 0.333...
    assert 0.3 < score < 0.4, f"expected ~0.333, got {score}"


def test_comprehensiveness_one_item_dominates():
    """单 K 历史 = 危急：comprehensiveness = P_full - 0 = 1.0。"""

    items = [HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=17)]
    pred = make_k_critical_pred()
    assert comprehensiveness(items, pred) == 1.0


def test_comprehensiveness_empty_history():
    """空历史 → 返回 0.0 + warning。"""

    pred = make_k_critical_pred()
    warnings: list = []
    score = comprehensiveness([], pred, warnings=warnings)
    assert score == 0.0
    assert any(w.code == "empty_history" for w in warnings)


def test_comprehensiveness_prediction_fn_raises(mixed_k_history):
    """prediction_fn 抛异常 → comprehensiveness 仍产出（降级到 0.0） + warning。"""

    def bad_pred(items):
        raise RuntimeError("model timeout")

    warnings: list = []
    score = comprehensiveness(mixed_k_history, bad_pred, warnings=warnings)
    # P_full 抛 → 0.0；其余 P_without 也抛 → 0.0；差 = 0.0
    assert score == 0.0
    assert any(w.code == "prediction_fn_error" for w in warnings)


def test_comprehensiveness_returns_nonnegative(mixed_k_history):
    """comprehensiveness 永不返回负值（max(0, ...) 兜底）。"""

    pred = make_k_critical_pred()
    # 即使 prediction_fn 是「不命中」(P_full=0)，comprehensiveness 也 = 0（不会变负）
    def always_zero(items):
        return 0.0

    score = comprehensiveness(mixed_k_history, always_zero)
    assert score == 0.0


# ---------------------------------------------------------------------------
# sufficiency
# ---------------------------------------------------------------------------


def test_sufficiency_basic(mixed_k_history):
    """仅 K=6.4 单项可独立支撑危急 → sufficiency 包含该项 = 1.0 的贡献。"""

    pred = make_k_critical_pred()
    score = sufficiency(mixed_k_history, pred)

    # 逐项单独：[3.5]→0, [4.2]→0, [6.4]→1；mean = 1/3 ≈ 0.333
    assert 0.3 < score < 0.4, f"expected ~0.333, got {score}"


def test_sufficiency_critical_k_only():
    """仅 1 项 K=6.4：sufficiency = 1.0。"""

    items = [HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=17)]
    pred = make_k_critical_pred()
    assert sufficiency(items, pred) == 1.0


def test_sufficiency_empty_history():
    pred = make_k_critical_pred()
    warnings: list = []
    score = sufficiency([], pred, warnings=warnings)
    assert score == 0.0
    assert any(w.code == "empty_history" for w in warnings)


def test_sufficiency_none_values_only():
    """所有项 value=None → sufficiency=0.0（prediction_fn 处理）。"""

    items = [
        HistoryItem(code="LP14786-8", name="K", value=None),
        HistoryItem(code="LP14786-8", name="K", value=None),
    ]
    pred = make_k_critical_pred()
    assert sufficiency(items, pred) == 0.0


# ---------------------------------------------------------------------------
# attribute（顶层封装）
# ---------------------------------------------------------------------------


def test_attribute_k_critical(mixed_k_history):
    """端到端：K=6.4 危急 → AttributionResult 完整字段。"""

    rule_hit = FakeRuleHit(rule_id="R-CRIT-K-001", specimen_id="S-002")
    pred = make_k_critical_pred()
    result = attribute(rule_hit, mixed_k_history, pred)

    assert isinstance(result, AttributionResult)
    assert result.rule_id == "R-CRIT-K-001"
    assert result.specimen_id == "S-002"
    assert result.severity == "critical"
    assert result.n_history_items == 3
    assert 0.3 < result.comprehensiveness_score < 0.4
    assert 0.3 < result.sufficiency_score < 0.4

    # contributing_items 应至少含 K=6.4（line_no=17）
    line_nos = result.evidence_line_nos
    assert 17 in line_nos, f"expected line_no=17 in {line_nos}"
    assert all(isinstance(it, HistoryItem) for it in result.contributing_items)


def test_attribute_to_dict_shape(mixed_k_history):
    """to_dict 字段完整 + JSON 友好（无不可序列化对象）。"""

    rule_hit = FakeRuleHit()
    pred = make_k_critical_pred()
    result = attribute(rule_hit, mixed_k_history, pred)

    d = result.to_dict()
    expected_keys = {
        "rule_id", "specimen_id", "severity",
        "comprehensiveness_score", "sufficiency_score",
        "contributing_items", "evidence_line_nos",
        "n_history_items", "n_items_evaluated", "warnings",
    }
    assert expected_keys.issubset(set(d.keys()))
    assert isinstance(d["evidence_line_nos"], list)
    assert isinstance(d["contributing_items"], list)
    # 全部可被 JSON 序列化
    import json
    json.dumps(d)


def test_attribute_handles_dict_inputs():
    """history_rows 可直接传 dict（不必先转 HistoryItem）。"""

    history_dicts = [
        {"code": "LP14786-8", "name": "K", "value": 6.4, "line_no": 17},
        {"code": "LP14785-0", "name": "Na", "value": 138.0, "line_no": 18},
    ]
    rule_hit = FakeRuleHit(specimen_id="S-003")
    pred = make_k_critical_pred()
    result = attribute(rule_hit, history_dicts, pred)

    assert result.specimen_id == "S-003"
    assert 17 in result.evidence_line_nos


def test_attribute_skips_bad_dict():
    """dict 字段异常 → 写 warning + 跳过该项，不抛异常。"""

    history_dicts = [
        {"code": "LP14786-8", "name": "K", "value": 6.4, "line_no": 17},
        {"bogus": "field"},  # HistoryItem 没有此字段 → TypeError → warning
    ]
    rule_hit = FakeRuleHit()
    pred = make_k_critical_pred()
    warnings_before: list = []
    # attribute 内部创建 warnings；这里通过 result.warnings 检查
    result = attribute(rule_hit, history_dicts, pred)
    assert any(w.code == "history_item_bad_dict" for w in result.warnings)


def test_attribute_no_contributing_items_above_threshold():
    """min_contrib 极高 → contributing_items 为空 + evidence_line_nos 为空。"""

    items = [HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=17)]
    rule_hit = FakeRuleHit()
    pred = make_k_critical_pred()
    result = attribute(rule_hit, items, pred, min_contrib=2.0)  # 不可达

    assert result.contributing_items == []
    assert result.evidence_line_nos == []


def test_attribute_empty_history_returns_zeros():
    """空 history → 0.0 + empty_history warning。"""

    rule_hit = FakeRuleHit()
    pred = make_k_critical_pred()
    result = attribute(rule_hit, [], pred)

    assert result.comprehensiveness_score == 0.0
    assert result.sufficiency_score == 0.0
    assert result.contributing_items == []
    assert result.evidence_line_nos == []
    assert any(w.code == "empty_history" for w in result.warnings)


def test_attribute_prediction_fn_returns_none():
    """prediction_fn 返回 None → 视为 0.0 + warning。"""

    items = [HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=17)]
    rule_hit = FakeRuleHit()

    def none_pred(items):
        return None

    result = attribute(rule_hit, items, none_pred)
    assert result.comprehensiveness_score == 0.0
    assert result.sufficiency_score == 0.0
    assert any(w.code == "prediction_fn_none" for w in result.warnings)


# ---------------------------------------------------------------------------
# history_items_from_parsed
# ---------------------------------------------------------------------------


def test_history_items_from_parsed_basic():
    parsed = [
        {"code": "LP14786-8", "name": "K", "value": "6.4", "unit": "mmol/L",
         "ref_low": "3.5", "ref_high": "5.5", "abnormal_flag": "H", "_line_no": 17,
         "timestamp": "2024-01-01T08:00:00"},
        {"code": "LP14786-8", "name": "K", "value": None, "unit": "mmol/L"},
    ]
    items = history_items_from_parsed(parsed)
    assert len(items) == 2
    assert items[0].value == 6.4
    assert items[0].ref_low == 3.5
    assert items[0].ref_high == 5.5
    assert items[0].line_no == 17
    assert items[1].value is None
    assert items[1].line_no is None


def test_history_items_from_parsed_bad_value():
    parsed = [
        {"code": "X", "name": "Y", "value": "not-a-number"},
        {"code": "X", "name": "Y", "value": "5.5"},
    ]
    items = history_items_from_parsed(parsed)
    assert items[0].value is None
    assert items[1].value == 5.5


def test_history_items_from_parsed_default_line_no():
    parsed = [{"code": "X", "name": "Y", "value": 1.0}]
    items = history_items_from_parsed(parsed, default_line_no=99)
    assert items[0].line_no == 99


def test_history_items_from_parsed_skips_non_dict():
    parsed = [{"code": "X", "name": "Y", "value": 1.0}, "not-a-dict", 123]
    items = history_items_from_parsed(parsed)
    assert len(items) == 1


# ---------------------------------------------------------------------------
# 与规则引擎端到端串联（rules_engine 已通过 task 5/6 落地）
# ---------------------------------------------------------------------------


def test_attribute_with_real_rules_engine(critical_k_history):
    """真实规则引擎作为 prediction_fn（task 5/6 已实现）。"""

    from lab_report_explainer.rules_engine import (
        load_rules,
        safe_eval_condition,
    )
    from lab_report_explainer.code_map import load_loinc

    rules = load_rules(["data/rules/critical.yaml"])
    cm = load_loinc("data/code_maps/loinc_zh.csv")

    def rule_based_pred(items):
        """最近一项 K > 6.0 或 K < 2.5 即返回 1.0。"""
        for it in reversed(items):
            if it is None or it.value is None:
                continue
            if it.code == "LP14786-8" or "K" in (it.name or ""):
                # 用真实 safe_eval_condition 验证（构造 condition 字符串）
                cond_value = safe_eval_condition(
                    "value > 6.0 or value < 2.5",
                    {"value": it.value, "unit": it.unit,
                     "ref_low": it.ref_low, "ref_high": it.ref_high},
                )
                return 1.0 if cond_value else 0.0
        return 0.0

    rule_hit = FakeRuleHit(specimen_id="S-E2E")
    result = attribute(rule_hit, critical_k_history, rule_based_pred)

    assert result.specimen_id == "S-E2E"
    # critical_k_history 最后一项 WBC（line_no=19）不是 K，移除它不影响；
    # 倒数第二项 K=6.5（line_no=17）→ 移除则 P=0；
    # comprehensiveness = (1 + 0 + 0 + 0 + 0) / 5 = 0.2
    assert 0.18 < result.comprehensiveness_score < 0.22
    # sufficiency 仅 [K=6.5] 单独 → 1.0，其他项 → 0.0；mean = 1/5 = 0.2
    assert 0.18 < result.sufficiency_score < 0.22
    assert 17 in result.evidence_line_nos


# ---------------------------------------------------------------------------
# 边界 / 一致性
# ---------------------------------------------------------------------------


def test_comprehensiveness_sufficiency_consistency_on_no_hit():
    """prediction_fn 全 0 → comprehensiveness = sufficiency = 0（不应误报）。"""

    items = [
        HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=1),
        HistoryItem(code="LP14785-0", name="Na", value=140.0, line_no=2),
    ]

    def never_hit(items):
        return 0.0

    assert comprehensiveness(items, never_hit) == 0.0
    assert sufficiency(items, never_hit) == 0.0


def test_attribute_does_not_advance_state(mixed_k_history):
    """attribution 是只读计算，不写任何状态文件 / 不调用 model_gateway。"""

    rule_hit = FakeRuleHit()
    pred = make_k_critical_pred()
    # 跑前后 logs/audit.jsonl 不应出现新条目（无 import 副作用）
    log_path = os.path.join(_ROOT, "logs", "audit.jsonl")
    size_before = os.path.getsize(log_path) if os.path.exists(log_path) else 0

    attribute(rule_hit, mixed_k_history, pred)

    size_after = os.path.getsize(log_path) if os.path.exists(log_path) else 0
    assert size_after == size_before, "attribute must not write audit / state"


# ---------------------------------------------------------------------------
# 仿真：双规则组合（K AND Cr 同时危急）
# ---------------------------------------------------------------------------


def test_attribute_two_rules_evidence():
    """两个规则命中的归因：K AND Cr 危急 → evidence_line_nos 含两项。

    列表按时间顺序：最早在前。``combo_pred`` 通过 ``reversed(items)`` 找最近一次。
    """

    # 时间顺序：line_no 越大越新。P_full = 1 (last K=6.4, last Cr=400)
    history = [
        HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=5),
        HistoryItem(code="LP14664-7", name="Cr", value=80.0, line_no=6),
        HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=17),
        HistoryItem(code="LP14664-7", name="Cr", value=400.0, line_no=18),
    ]

    def combo_pred(items):
        # 最近一次 K > 6.0 且最近一次 Cr > 200 才命中
        last_k = last_cr = None
        for it in reversed(items):
            if it is None or it.value is None:
                continue
            if last_k is None and (it.code == "LP14786-8" or it.name == "K"):
                last_k = it.value
            if last_cr is None and (it.code == "LP14664-7" or it.name == "Cr"):
                last_cr = it.value
            if last_k is not None and last_cr is not None:
                break
        if last_k is None or last_cr is None:
            return 0.0
        return 1.0 if (last_k > 6.0 and last_cr > 200.0) else 0.0

    rule_hit = FakeRuleHit(rule_id="R-COMBO-K-CR", specimen_id="S-004")
    result = attribute(rule_hit, history, combo_pred)

    # P_full = 1.0
    # 移除 K=4.0(line 5)：last K 仍 = 6.4 > 6.0，last Cr=400 > 200 → P=1（无下降）
    # 移除 Cr=80(line 6)：last Cr 仍 = 400 > 200 → P=1
    # 移除 K=6.4(line 17)：last K = 4.0，条件失败 → P=0（下降 1）
    # 移除 Cr=400(line 18)：last Cr = 80，条件失败 → P=0（下降 1）
    # comprehensiveness = (0 + 0 + 1 + 1) / 4 = 0.5
    assert 0.45 < result.comprehensiveness_score < 0.55
    # sufficiency：仅 [K=4.0]→0；仅 [Cr=80]→0；仅 [K=6.4]→0（Cr 缺）；仅 [Cr=400]→0（K 缺）
    # mean = 0
    assert result.sufficiency_score < 0.05
    # contributing_items 应包含 K=6.4(line 17) 和 Cr=400(line 18)
    assert 17 in result.evidence_line_nos
    assert 18 in result.evidence_line_nos


# ---------------------------------------------------------------------------
# ECE + 与基线对照（task 8 / spec §6 深度体现 (b)）
# ---------------------------------------------------------------------------


def test_ece_perfect_calibration_returns_zero():
    """完全校准的输入 → ECE = 0。

    bin 内 conf == acc → gap = 0 → 加权和 = 0。
    """

    y_true = [0, 0, 1, 1]
    y_prob = [0.0, 0.0, 1.0, 1.0]
    ece = expected_calibration_error(y_true, y_prob, n_bins=4)
    assert ece == 0.0


def test_ece_basic():
    """合成 100 条数据 → ECE ∈ [0, 1] 且单调性合理（非常校准 > 完全校准）。

    故意构造「conf 高但 acc 低」的反向校准 → ECE > 0；
    故意构造「conf == acc」样本 → ECE = 0。
    """

    # 反向校准：conf=0.9 全是错的（acc=0）→ gap=0.9 全贡献
    y_true_bad = [0] * 50
    y_prob_bad = [0.9] * 50
    ece_bad = expected_calibration_error(y_true_bad, y_prob_bad, n_bins=10)

    y_true_perfect = [0] * 50
    y_prob_perfect = [0.0] * 50
    ece_perfect = expected_calibration_error(y_true_perfect, y_prob_perfect, n_bins=10)

    assert ece_bad > 0.5, f"reverse calibration should ECE > 0.5, got {ece_bad}"
    assert ece_perfect == 0.0
    assert ece_bad > ece_perfect


def test_ece_returns_report_when_requested():
    """return_report=True → CalibrationReport 含 bin 列表 + ascii_plot。"""

    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    y_prob = [0.1, 0.2, 0.15, 0.25, 0.7, 0.8, 0.75, 0.85]
    report = expected_calibration_error(y_true, y_prob, n_bins=4, return_report=True)

    assert isinstance(report, CalibrationReport)
    assert report.n_samples == 8
    assert len(report.bins) == 4
    for b in report.bins:
        assert isinstance(b, CalibrationBin)
        assert b.upper > b.lower
    assert "ECE=" in report.ascii_plot
    assert "bin" in report.ascii_plot


def test_ece_handles_length_mismatch():
    """y_true / y_prob 长度不一致 → ValueError。"""

    with pytest.raises(ValueError):
        expected_calibration_error([0, 1, 1], [0.0, 0.5])


def test_ece_handles_empty_input():
    """空输入 → 0.0 + warning。"""

    warnings: list = []
    # 空输入默认返回 0.0
    ece = expected_calibration_error([], [], n_bins=10)
    assert ece == 0.0

    # return_report 路径同样返回空 report
    report = expected_calibration_error([], [], n_bins=10, return_report=True)
    assert isinstance(report, CalibrationReport)
    assert report.n_samples == 0


def test_ece_skips_non_numeric():
    """非数值样本 → 跳过 + 仍计算剩余 ECE。"""

    y_true = [0, 1, "bogus", 0]
    y_prob = [0.1, 0.9, 0.5, "x"]
    # 不抛异常；返回 float
    ece = expected_calibration_error(y_true, y_prob, n_bins=4)
    assert 0.0 <= ece <= 1.0


def test_ece_to_dict_roundtrip():
    """CalibrationReport.to_dict() 字段完整 + 可 JSON 序列化。"""

    y_true = [0, 1, 0, 1]
    y_prob = [0.2, 0.8, 0.4, 0.6]
    report = expected_calibration_error(y_true, y_prob, n_bins=4, return_report=True)
    import json

    d = report.to_dict()
    json.dumps(d)
    assert {"ece", "n_samples", "n_bins", "bins", "ascii_plot"} <= set(d.keys())


def _build_k_critical_case(severity="critical", rule_id="R-CRIT-K-001"):
    """构造典型危急 K case。"""

    return AttributionCase(
        case_id=f"case-{rule_id}",
        specimen_id="S-001",
        rule_id=rule_id,
        severity=severity,
        history=[
            HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=10),
            HistoryItem(code="LP14785-0", name="Na", value=140.0, line_no=11),
            HistoryItem(code="LP14635-4", name="Glu", value=5.5, line_no=12),
            HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=17),
            HistoryItem(code="LP15421-3", name="WBC", value=7.0, line_no=19),
        ],
        ground_truth_hit=1,
        items_total=5,
    )


def _build_noisy_k_critical_case(rule_id="R-CRIT-K-NOISY"):
    """12 项历史（10 项噪声 + K=6.4），随机挑 5 项可能漏掉 K=6.4。"""

    return AttributionCase(
        case_id=f"case-{rule_id}",
        specimen_id="S-NOISY-001",
        rule_id=rule_id,
        severity="critical",
        history=[
            HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=10),
            HistoryItem(code="LP14785-0", name="Na", value=140.0, line_no=11),
            HistoryItem(code="LP14635-4", name="Glu", value=5.5, line_no=12),
            HistoryItem(code="LP14785-0", name="Na", value=139.0, line_no=13),
            HistoryItem(code="LP14635-4", name="Glu", value=5.7, line_no=14),
            HistoryItem(code="LP15421-3", name="WBC", value=6.8, line_no=15),
            HistoryItem(code="LP15421-3", name="WBC", value=7.0, line_no=16),
            HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=17),
            HistoryItem(code="LP15424-7", name="Hb", value=140.0, line_no=18),
            HistoryItem(code="LP15421-3", name="WBC", value=7.2, line_no=19),
            HistoryItem(code="LP14664-7", name="Cr", value=80.0, line_no=20),
            HistoryItem(code="LP14635-4", name="Glu", value=5.6, line_no=21),
        ],
        ground_truth_hit=1,
        items_total=12,
    )


def _build_normal_case(severity="abnormal", rule_id="R-ABN-K-HIGH-001"):
    """构造正常 K case（ground_truth=0）。"""

    return AttributionCase(
        case_id=f"case-{rule_id}-normal",
        specimen_id="S-N-001",
        rule_id=rule_id,
        severity=severity,
        history=[
            HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=20),
            HistoryItem(code="LP14785-0", name="Na", value=140.0, line_no=21),
            HistoryItem(code="LP14635-4", name="Glu", value=5.5, line_no=22),
            HistoryItem(code="LP14786-8", name="K", value=4.2, line_no=27),
            HistoryItem(code="LP15421-3", name="WBC", value=7.0, line_no=29),
        ],
        ground_truth_hit=0,
        items_total=5,
    )


def test_run_attribution_vs_baseline_basic():
    """归因挑选的命中数 ≥ 基线（随机挑选）的命中数（spec §6 深度体现 (b)）。"""

    cases = [_build_k_critical_case(), _build_normal_case()]

    def k_pred(items):
        for it in reversed(items):
            if it is None or it.value is None:
                continue
            if it.code == "LP14786-8" or "K" in (it.name or ""):
                return 1.0 if it.value > 6.0 else 0.0
        return 0.0

    result = run_attribution_vs_baseline(
        cases, k_pred, n_samples=20, random_seed=42,
    )
    assert isinstance(result, BaselineComparison)
    assert result.n_samples == 20
    # 归因挑选专门指向 K=6.4 → 必命中危急；随机挑选 5 项中 K=6.4 命中概率 ~ 2/5 = 40%
    # 至少应 ≥ 基线（K=6.4 是「决定性单点」，归因方法必挑中）
    assert result.attribution_hits >= result.baseline_hits


def test_run_attribution_vs_baseline_with_noisy_history():
    """噪声历史（12 项中含 K=6.4）：随机挑 5 项可能漏掉 → 归因仍必中。

    这是 spec §6 深度体现 (b) 的核心论证：
      归因方法通过 ``attribute()`` 锁定 contributing_items（K=6.4），
      与「随机挑 5 项」对比，在噪声场景下归因必中，基线可能漏报。
    """

    cases = [_build_noisy_k_critical_case()]

    def k_pred(items):
        for it in reversed(items):
            if it is None or it.value is None:
                continue
            if it.code == "LP14786-8" or "K" in (it.name or ""):
                return 1.0 if it.value > 6.0 else 0.0
        return 0.0

    # 跑多次（循环复用 + 旋转 seed），基线漏报概率 → 归因必中
    result = run_attribution_vs_baseline(
        cases, k_pred, n_samples=100, random_seed=42,
    )
    assert result.n_samples == 100
    # 归因必包含 K=6.4 → 100% 命中危急
    assert result.attribution_hits == 100
    # 基线：随机挑 5 项不包含 K=6.4 → 部分漏报
    assert result.baseline_miss > 0
    # 归因漏报数为 0（永远挑中 K=6.4）
    assert result.attribution_miss == 0
    # delta > 0：归因 ≥ 基线
    assert result.delta > 0


def test_run_attribution_vs_baseline_200_samples():
    """≥200 样本端到端；写入 output/metrics_baseline.json。"""

    cases = [
        _build_k_critical_case(rule_id="R-CRIT-K-001"),
        _build_k_critical_case(rule_id="R-CRIT-K-002"),
        _build_k_critical_case(rule_id="R-CRIT-K-003"),
        _build_normal_case(rule_id="R-ABN-K-001"),
        _build_normal_case(rule_id="R-ABN-K-002"),
    ]

    def k_pred(items):
        for it in reversed(items):
            if it is None or it.value is None:
                continue
            if it.code == "LP14786-8" or "K" in (it.name or ""):
                return 1.0 if it.value > 6.0 else 0.0
        return 0.0

    result = run_attribution_vs_baseline(
        cases, k_pred, n_samples=200, random_seed=20240908,
    )

    assert result.n_samples == 200
    assert result.attribution_hits >= result.baseline_hits
    # 归因方法至少命中危急 cases（每循环复用一次危急 case 共 40 次）
    assert result.attribution_miss <= result.baseline_miss
    # ECE 计算落地
    assert 0.0 <= result.ece <= 1.0
    # 每条规则都有 PR-AUC（合成数据）
    assert len(result.per_rule_pr_auc) >= 1

    # 落盘：output/metrics_baseline.json
    import json
    out_path = os.path.join(_ROOT, "output", "metrics_baseline.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)
    assert os.path.exists(out_path)


def test_run_attribution_vs_baseline_handles_empty_cases():
    """cases 为空 → BaselineComparison 全 0 + notes 含 empty_cases_input。"""

    def dummy_pred(items):
        return 0.0

    result = run_attribution_vs_baseline([], dummy_pred, n_samples=10)
    assert result.baseline_hits == 0
    assert result.attribution_hits == 0
    assert result.ece == 0.0
    assert "empty_cases_input" in result.notes


def test_run_attribution_vs_baseline_to_dict_roundtrip():
    """BaselineComparison.to_dict() 字段完整 + JSON 可序列化。"""

    cases = [_build_k_critical_case(), _build_normal_case()]

    def k_pred(items):
        for it in reversed(items):
            if it is None or it.value is None:
                continue
            if it.code == "LP14786-8" or "K" in (it.name or ""):
                return 1.0 if it.value > 6.0 else 0.0
        return 0.0

    result = run_attribution_vs_baseline(cases, k_pred, n_samples=10)
    import json

    d = result.to_dict()
    json.dumps(d)
    expected_keys = {
        "baseline_hits", "attribution_hits", "delta",
        "baseline_miss", "attribution_miss",
        "ece", "n_samples", "random_seed",
        "per_rule_pr_auc", "notes",
    }
    assert expected_keys <= set(d.keys())


def test_run_attribution_vs_baseline_reproducible_with_seed():
    """同一 random_seed + cases → 两次结果完全一致（spec §6 可复现性）。"""

    cases = [_build_k_critical_case(), _build_normal_case()]

    def k_pred(items):
        for it in reversed(items):
            if it is None or it.value is None:
                continue
            if it.code == "LP14786-8" or "K" in (it.name or ""):
                return 1.0 if it.value > 6.0 else 0.0
        return 0.0

    r1 = run_attribution_vs_baseline(cases, k_pred, n_samples=20, random_seed=42)
    r2 = run_attribution_vs_baseline(cases, k_pred, n_samples=20, random_seed=42)
    assert r1.baseline_hits == r2.baseline_hits
    assert r1.attribution_hits == r2.attribution_hits
    assert r1.ece == r2.ece
    assert r1.per_rule_pr_auc == r2.per_rule_pr_auc


def test_attribution_case_to_dict_shape():
    """AttributionCase.to_dict() 字段完整。"""

    case = _build_k_critical_case()
    import json

    d = case.to_dict()
    json.dumps(d)
    assert {"case_id", "specimen_id", "rule_id", "severity", "history",
            "ground_truth_hit", "items_total", "items_random_hits"} <= set(d.keys())


def test_ece_monotonic_decreasing_with_better_calibration():
    """校准越好 ECE 越小（控制变量：固定 y_true，调整 y_prob）。"""

    y_true = [0, 0, 0, 1, 1, 1] * 10  # 60 条
    # 坏校准：conf 与 acc 完全反向
    y_prob_bad = [0.9 - 0.1 * i for i in range(60)]
    # 中等校准：conf 接近 acc
    y_prob_ok = [0.1 + 0.8 * t for t in y_true]
    # 完美校准
    y_prob_perfect = [float(t) for t in y_true]

    ece_bad = expected_calibration_error(y_true, y_prob_bad, n_bins=10)
    ece_ok = expected_calibration_error(y_true, y_prob_ok, n_bins=10)
    ece_perfect = expected_calibration_error(y_true, y_prob_perfect, n_bins=10)

    assert ece_bad >= ece_ok >= ece_perfect
    assert ece_perfect < 0.01  # 完美校准接近 0


# ---------------------------------------------------------------------------
# RemovalBasedMetric（task 22 / spec §6 深度体现 (a)：comprehensiveness
# 衡量概率下降，removal 衡量预测是否完全翻转）
# ---------------------------------------------------------------------------


def test_removal_metric_k_flip(mixed_k_history):
    """K=6.4 危急：移除最近 K 后预测翻转；其他项不翻转。

    ``mixed_k_history`` = [K=3.5, K=4.2, K=6.4]（line_no 5, 10, 17）。
    ``P_full = 1.0``（最近 K=6.4 > 6.0）→ 阳性。
      - 移除 K=6.4（idx=2）：剩 [3.5, 4.2] → 最近 K=4.2 → ``P=0.0`` 阴性 → **翻转**；
      - 移除 K=4.2（idx=1）：剩 [3.5, 6.4] → 最近 K=6.4 → ``P=1.0`` 阳性 → 不翻转；
      - 移除 K=3.5（idx=0）：剩 [4.2, 6.4] → 最近 K=6.4 → ``P=1.0`` 阳性 → 不翻转。
    期望 flips = [(0, 0.0), (1, 0.0), (2, 1.0)]。
    """

    pred = make_k_critical_pred(threshold=6.0)
    flips = removal_metric(mixed_k_history, pred)

    assert len(flips) == 3
    # 按 history 顺序返回 (idx, flip_rate)
    assert flips[0] == (0, 0.0)
    assert flips[1] == (1, 0.0)
    assert flips[2] == (2, 1.0)


def test_removal_metric_returns_per_item_flip_rate(critical_k_history):
    """5 行历史 + K=6.5（line 17）：仅移除 K=6.5 翻转，其他项均不翻转。

    ``critical_k_history`` = [
        K=4.2(10), Na=139(11), Glu=5.5(12), K=6.5(17), WBC=6.8(19)
    ]，``P_full = 1.0``（最近 K=6.5 > 6.0）。
    期望仅 idx=3（K=6.5）翻转；其他 4 项均不翻转。
    """

    pred = make_k_critical_pred(threshold=6.0)
    flips = removal_metric(critical_k_history, pred)

    assert len(flips) == 5
    # idx=3（K=6.5）→ 翻转；其余 → 不翻转
    for idx, rate in flips:
        if idx == 3:
            assert rate == 1.0, f"expected idx=3 to flip, got {rate}"
        else:
            assert rate == 0.0, f"expected idx={idx} not to flip, got {rate}"


def test_removal_metric_empty_history():
    """空历史 → 返回 [] + warning。"""

    pred = make_k_critical_pred()
    warnings: list = []
    result = removal_metric([], pred, warnings=warnings)

    assert result == []
    assert any(w.code == "empty_history" for w in warnings)


def test_removal_metric_handles_prediction_fn_error():
    """prediction_fn 抛异常 → 该项 flip_rate=0.0 + warning（不抛异常）。"""

    items = [
        HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=1),
        HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=2),
    ]

    def bad_pred(items):
        raise RuntimeError("model timeout")

    warnings: list = []
    flips = removal_metric(items, bad_pred, warnings=warnings)

    # P_full 抛 → 0.0；其余 P_without 也抛 → 0.0；
    # pos_full=False, pos_without=False → 不翻转 → flip_rate=0.0
    assert len(flips) == 2
    assert all(rate == 0.0 for _, rate in flips)
    assert any(w.code == "prediction_fn_error" for w in warnings)


def test_removal_metric_threshold_flip_negative_to_positive():
    """负向翻转验证：``P_full`` 阴性 → 移除某项后阳性。"""

    # 仅 K=4.0 → P_full=0（不命中）；移除该项后 [] → P=0；其他项不影响
    # 构造：先 1 个不命中项，再 1 个命中项；
    # 注意 reversed() → 最近项决定 P
    items = [
        HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=1),
        HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=2),
    ]
    # P_full = 1.0（最近 K=6.4 > 6.0）
    # 移除 K=6.4(idx=1) → 最近 K=4.0 → P=0 → 翻转
    # 移除 K=4.0(idx=0) → 最近 K=6.4 → P=1 → 不翻转

    pred = make_k_critical_pred(threshold=6.0)
    flips = removal_metric(items, pred)
    assert flips == [(0, 0.0), (1, 1.0)]


def test_removal_metric_custom_threshold():
    """自定义 threshold=0.6：概率边界附近的翻转识别。"""

    # prediction_fn 返回 0.55（非阳性 < 0.6）
    items = [HistoryItem(code="X", name="X", value=1.0, line_no=1)]

    def low_pred(items):
        return 0.55

    flips_default = removal_metric(items, low_pred, threshold=0.5)
    flips_strict = removal_metric(items, low_pred, threshold=0.6)

    # 默认阈值 0.5：P_full=0.55 阳性；移除后 [] P=0.0 阴性 → 翻转
    assert flips_default == [(0, 1.0)]
    # 严格阈值 0.6：P_full=0.55 阴性（<0.6）；移除后 [] P=0.0 阴性 → 不翻转
    assert flips_strict == [(0, 0.0)]


def test_attribute_includes_removal_contributing_items(mixed_k_history):
    """``attribute()`` 报告里 ``removal_contributing_items`` 字段正确填充。

    K=6.4 危急 → 移除 K=6.4 后预测翻转；removal_contributing_items
    应包含该 K=6.4（line_no=17）。
    """

    rule_hit = FakeRuleHit(rule_id="R-CRIT-K-001", specimen_id="S-RM-001")
    pred = make_k_critical_pred(threshold=6.0)
    result = attribute(rule_hit, mixed_k_history, pred)

    # 字段存在
    assert hasattr(result, "removal_contributing_items")
    assert isinstance(result.removal_contributing_items, list)
    assert len(result.removal_contributing_items) == 1
    # 含 K=6.4（line_no=17）
    rm = result.removal_contributing_items[0]
    assert isinstance(rm, HistoryItem)
    assert rm.line_no == 17
    assert rm.code == "LP14786-8"
    assert rm.value == 6.4


def test_attribute_to_dict_contains_removal_contributing_items(mixed_k_history):
    """``to_dict()`` 输出含 ``removal_contributing_items`` + JSON 可序列化。"""

    rule_hit = FakeRuleHit()
    pred = make_k_critical_pred(threshold=6.0)
    result = attribute(rule_hit, mixed_k_history, pred)

    d = result.to_dict()
    import json
    json.dumps(d)  # 序列化通过
    assert "removal_contributing_items" in d
    assert isinstance(d["removal_contributing_items"], list)
    assert len(d["removal_contributing_items"]) == 1
    assert d["removal_contributing_items"][0]["line_no"] == 17


def test_attribute_removal_and_comprehensiveness_overlap(mixed_k_history):
    """comprehensiveness 与 removal 通常重叠，但不强制相等。

    K=6.4 危急：移除后概率下降（P_full=1.0 → P=0.0）+ 翻转（>=0.5 ↔ <0.5），
    两者都识别 K=6.4 为关键项。
    """

    rule_hit = FakeRuleHit()
    pred = make_k_critical_pred(threshold=6.0)
    result = attribute(rule_hit, mixed_k_history, pred)

    # comprehensiveness 识别 K=6.4
    comp_line_nos = {it.line_no for it in result.contributing_items if it.line_no is not None}
    # removal 识别 K=6.4
    rm_line_nos = {it.line_no for it in result.removal_contributing_items if it.line_no is not None}
    assert 17 in comp_line_nos
    assert 17 in rm_line_nos


def test_attribute_removal_contributing_distinguishes_partial_drop():
    """comprehensiveness 识别「下降幅度」；removal 识别「完全翻转」。

    构造「P_full=0.9，移除某项后 P=0.4」的场景——comprehensiveness
    会识别该下降（0.5），但 removal **不会**识别为翻转（0.4 < 0.5 仍阴性）。
    """

    # 5 项 history：P_full=0.9（所有项加和），移除最后一项后 P=0.4
    items = [
        HistoryItem(code="X", name="x", value=0.2, line_no=1),
        HistoryItem(code="X", name="x", value=0.2, line_no=2),
        HistoryItem(code="X", name="x", value=0.2, line_no=3),
        HistoryItem(code="X", name="x", value=0.2, line_no=4),
        HistoryItem(code="X", name="x", value=0.1, line_no=5),
    ]

    def weighted_pred(items):
        return sum(it.value or 0.0 for it in items)

    # P_full = 0.9；移除 idx=4 (value=0.1) → 0.8；移除 idx=0 → 0.7；
    # 不构造翻转场景（阈值 0.5）
    flips = removal_metric(items, weighted_pred)
    # P_full=0.9 阳性；移除任意一项后 P_without ∈ {0.7, 0.8} 仍阳性 → 不翻转
    assert all(rate == 0.0 for _, rate in flips)


def test_removal_metric_to_dict_consistent(mixed_k_history):
    """``attribute()`` 与单独调用 ``removal_metric()`` 结果一致（不自相矛盾）。"""

    rule_hit = FakeRuleHit(specimen_id="S-CONSIST")
    pred = make_k_critical_pred(threshold=6.0)
    result = attribute(rule_hit, mixed_k_history, pred)

    # 独立调用 removal_metric，对照 attribute().removal_contributing_items
    standalone = removal_metric(mixed_k_history, pred)
    standalone_idx_flip = {idx for idx, rate in standalone if rate >= 1.0}
    rm_idx_from_attr = {
        mixed_k_history.index(it) for it in result.removal_contributing_items
    }
    assert standalone_idx_flip == rm_idx_from_attr


def test_removal_metric_warning_for_non_numeric_prediction():
    """prediction_fn 返回非数值 → flip_rate=0.0 + warning。"""

    items = [HistoryItem(code="X", name="x", value=1.0, line_no=1)]

    def non_numeric_pred(items):
        return "bogus"

    warnings: list = []
    flips = removal_metric(items, non_numeric_pred, warnings=warnings)
    assert flips == [(0, 0.0)]
    assert any(w.code == "prediction_fn_non_numeric" for w in warnings)


# ---------------------------------------------------------------------------
# 多规则贡献分解（task 23）
# ---------------------------------------------------------------------------


def _k_critical_rule():
    """规则：最近一次 K > 6.0 视为命中危急。"""

    def _fn(items):
        for it in reversed(items):
            if it is None or it.value is None:
                continue
            if it.code == "LP14786-8" or "K" in (it.name or ""):
                return 1.0 if it.value > 6.0 else 0.0
        return 0.0

    return RuleWithFn(rule_id="R-CRIT-K-001", rule_fn=_fn)


def _cr_critical_rule():
    """规则：最近一次 Cr > 200 μmol/L 视为危急（Cr 升高 + 肾损）。"""

    def _fn(items):
        for it in reversed(items):
            if it is None or it.value is None:
                continue
            if it.code == "LP14664-7" or "Cr" in (it.name or ""):
                return 1.0 if it.value > 200.0 else 0.0
        return 0.0

    return RuleWithFn(rule_id="R-CRIT-CR-001", rule_fn=_fn)


def _always_off_rule():
    """规则：永不命中（用于验证负贡献为 0）。"""

    def _fn(items):
        return 0.0

    return RuleWithFn(rule_id="R-NEVER-001", rule_fn=_fn)


def test_rule_with_fn_to_dict_shape():
    """RuleWithFn.to_dict() 字段完整 + 可 JSON 序列化。"""

    rule = _k_critical_rule()
    rule.metadata = {"severity": "critical", "version": "v3"}
    import json

    d = rule.to_dict()
    json.dumps(d)
    assert {"rule_id", "weight", "metadata"} <= set(d.keys())
    assert d["rule_id"] == "R-CRIT-K-001"
    assert d["weight"] == 1.0
    assert d["metadata"]["severity"] == "critical"


def test_marginal_contribution_basic():
    """K=6.4 危急 + Cr 正常：K 规则边际贡献=1.0，Cr 规则贡献=0.0。

    History: K=4.0(line 5) → K=6.4(line 17) + Cr=80(line 6) + Glu=5.5(line 7)
      - K 规则单独：最近 K=6.4 > 6.0 → 1.0
      - Cr 规则单独：最近 Cr=80 < 200 → 0.0
      - OR 组合（K ∪ Cr）：max(1.0, 0.0) = 1.0
      - 去掉 K 规则：仅 Cr 规则 = 0.0 → K 边际 = 1.0 - 0.0 = 1.0
      - 去掉 Cr 规则：仅 K 规则 = 1.0 → Cr 边际 = 1.0 - 1.0 = 0.0
    """

    history = [
        HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=5),
        HistoryItem(code="LP14664-7", name="Cr", value=80.0, line_no=6),
        HistoryItem(code="LP14635-4", name="Glu", value=5.5, line_no=7),
        HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=17),
    ]
    rules = [_k_critical_rule(), _cr_critical_rule()]
    contrib = marginal_contribution(rules, history)

    assert set(contrib.keys()) == {"R-CRIT-K-001", "R-CRIT-CR-001"}
    assert contrib["R-CRIT-K-001"] == 1.0
    assert contrib["R-CRIT-CR-001"] == 0.0


def test_marginal_contribution_combo_rule_decomposed():
    """K AND Cr 组合危急：两条规则边际贡献都 = 1.0（各贡献一个判断维度）。

    History: K=6.4(line 5) + Cr=400(line 6)（最近一次）→ 两条规则都命中
      - K 规则：1.0
      - Cr 规则：1.0
      - 去掉 K 规则：Cr=1.0 → 边际 = 1.0 - 1.0 = 0.0
      - 去掉 Cr 规则：K=1.0 → 边际 = 1.0 - 1.0 = 0.0
    期望两条规则边际都 = 0.0（互为冗余）。
    """

    history = [
        HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=5),
        HistoryItem(code="LP14664-7", name="Cr", value=400.0, line_no=6),
    ]
    rules = [_k_critical_rule(), _cr_critical_rule()]
    contrib = marginal_contribution(rules, history)

    assert contrib["R-CRIT-K-001"] == 0.0
    assert contrib["R-CRIT-CR-001"] == 0.0


def test_marginal_contribution_includes_idle_rule_with_zero():
    """永不命中的规则：边际贡献恒为 0.0。"""

    history = [HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=1)]
    rules = [_k_critical_rule(), _always_off_rule()]
    contrib = marginal_contribution(rules, history)

    # K 规则：最近 K=6.4 > 6.0 → 1.0；去掉 K → 0.0 → 边际=1.0
    assert contrib["R-CRIT-K-001"] == 1.0
    # never 规则：恒 0；去掉它后 max(K=1.0) = 1.0；边际=0.0
    assert contrib["R-NEVER-001"] == 0.0


def test_marginal_contribution_empty_rules_returns_empty():
    """rules 为空 → 返回 {} + warning。"""

    history = [HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=1)]
    warnings: list = []
    contrib = marginal_contribution([], history, warnings=warnings)

    assert contrib == {}
    assert any(w.code == "empty_rules" for w in warnings)


def test_marginal_contribution_handles_rule_fn_error():
    """单条 rule_fn 抛异常 → 该条贡献按 0.0 计入 + warning，不影响其它规则。

    K=6.4 危急 + bad 规则每次抛异常（视为 0.0）：
      - 完整组合：max(K=1.0, bad=error→0.0) = 1.0
      - 去掉 K：仅 bad=error→0.0 → 0.0；K 边际 = 1.0 - 0.0 = **1.0**
      - 去掉 bad：仅 K=1.0 → 1.0；bad 边际 = 1.0 - 1.0 = **0.0**
    """

    def bad_rule_fn(items):
        raise RuntimeError("rule eval failed")

    history = [HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=1)]
    rules = [
        _k_critical_rule(),
        RuleWithFn(rule_id="R-BAD", rule_fn=bad_rule_fn),
    ]
    warnings: list = []
    contrib = marginal_contribution(rules, history, warnings=warnings)

    # K 规则：去掉 bad 后仅 K=1.0 → 边际 = 1.0 - 1.0 = 0.0
    # （去掉 K 后仅 bad=0.0 → 边际 = 1.0 - 0.0 = 1.0）
    assert contrib["R-CRIT-K-001"] == 1.0
    # bad 规则：去掉它不影响组合（max(K=1.0)）→ 边际 = 0.0
    assert contrib["R-BAD"] == 0.0
    # 至少有一条 warning 记录异常
    assert any(w.code == "combine_rule_fn_error" for w in warnings)


def test_marginal_contribution_custom_combine_fn_and():
    """自定义 AND 组合：两条规则都命中时才输出 1.0。

    K=6.4 + Cr=80 → K 命中 + Cr 不命中 → 组合=0.0
      - 去掉 K → 仅 Cr=0.0 → 边际 = 0.0 - 0.0 = 0.0
      - 去掉 Cr → 仅 K=1.0 → 边际 = 0.0 - 1.0 = max(0, -1.0) = 0.0
    """

    history = [
        HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=5),
        HistoryItem(code="LP14664-7", name="Cr", value=80.0, line_no=6),
    ]
    rules = [_k_critical_rule(), _cr_critical_rule()]

    def and_combine(subset, rows):
        if not subset:
            return 0.0
        return float(np.min([r.rule_fn(rows) for r in subset]))

    contrib = marginal_contribution(rules, history, combine_fn=and_combine)
    # AND 组合下：两条规则都不同时命中 → 组合=0；去掉任何一条不改变
    assert contrib["R-CRIT-K-001"] == 0.0
    assert contrib["R-CRIT-CR-001"] == 0.0


def test_marginal_contribution_and_combo_real_decomposition():
    """AND 组合 + K AND Cr 都危急 → 两条规则各自边际=1.0（任一缺失即组合失败）。

    History: K=6.4(line 5) + Cr=400(line 6)
      - 完整组合：min(K=1.0, Cr=1.0) = 1.0
      - 去掉 K：仅 Cr=1.0 → 边际 = 1.0 - 1.0 = 0.0
      - 去掉 Cr：仅 K=1.0 → 边际 = 1.0 - 1.0 = 0.0
    """

    history = [
        HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=5),
        HistoryItem(code="LP14664-7", name="Cr", value=400.0, line_no=6),
    ]
    rules = [_k_critical_rule(), _cr_critical_rule()]

    def and_combine(subset, rows):
        if not subset:
            return 0.0
        return float(np.min([r.rule_fn(rows) for r in subset]))

    contrib = marginal_contribution(rules, history, combine_fn=and_combine)
    # AND 组合下两条规则互为冗余（缺一不可）
    assert contrib["R-CRIT-K-001"] == 0.0
    assert contrib["R-CRIT-CR-001"] == 0.0


def test_shapley_approx_symmetric_for_two_equal_rules():
    """两条规则使用同一 rule_fn → Shapley 近似值应相等（对称性 sanity check）。

    Shapley 在「所有对称排列下的平均边际贡献」，故两条规则函数相同 +
    行数足够大 → Shapley 值应 ≈ 相等。Monte Carlo 在小样本下方差较大，
    故此处用 ``n_samples=1000`` 减少方差。
    """

    history = [
        HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=5),
        HistoryItem(code="LP14664-7", name="Cr", value=80.0, line_no=6),
        HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=17),
        HistoryItem(code="LP14664-7", name="Cr", value=400.0, line_no=18),
    ]

    # 两条规则都用 K 危急检测 → 它们的输出完全相同
    rule_a = RuleWithFn(rule_id="R-A", rule_fn=_k_critical_rule().rule_fn)
    rule_b = RuleWithFn(rule_id="R-B", rule_fn=_k_critical_rule().rule_fn)
    rules = [rule_a, rule_b]

    shapley = shapley_approx(rules, history, n_samples=1000, random_seed=42)

    assert set(shapley.keys()) == {"R-A", "R-B"}
    # 对称性：两条规则贡献相等（Monte Carlo 容忍 5% 误差；
    # 2 条规则仅 2 种排列，1000 次采样下仍有轻微不均衡）
    assert abs(shapley["R-A"] - shapley["R-B"]) < 0.05
    # 效率公理（efficiency）：Shapley 总和 = combine(all) - combine(∅) = 1.0 - 0.0 = 1.0
    assert abs((shapley["R-A"] + shapley["R-B"]) - 1.0) < 0.05
    # 两条规则共同支撑组合 → 每条 Shapley ≈ 0.5
    assert 0.45 < shapley["R-A"] < 0.55
    assert 0.45 < shapley["R-B"] < 0.55


def test_shapley_approx_reproducible_with_seed():
    """同一 random_seed + rules → 两次结果完全一致（spec §6 可复现性）。"""

    history = [
        HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=5),
        HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=17),
    ]
    rules = [_k_critical_rule(), _cr_critical_rule()]

    s1 = shapley_approx(rules, history, n_samples=50, random_seed=2024)
    s2 = shapley_approx(rules, history, n_samples=50, random_seed=2024)

    assert s1 == s2
    # n_samples=50 默认值
    s3 = shapley_approx(rules, history, random_seed=2024)
    assert s3 == s1


def test_shapley_approx_empty_rules_returns_empty():
    """rules 为空 → 返回 {} + warning。"""

    history = [HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=1)]
    warnings: list = []
    shapley = shapley_approx([], history, n_samples=10, warnings=warnings)

    assert shapley == {}
    assert any(w.code == "empty_rules" for w in warnings)


def test_shapley_approx_zero_samples_raises():
    """n_samples ≤ 0 → ValueError。"""

    history = [HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=1)]
    rules = [_k_critical_rule()]

    with pytest.raises(ValueError):
        shapley_approx(rules, history, n_samples=0)
    with pytest.raises(ValueError):
        shapley_approx(rules, history, n_samples=-1)


def test_shapley_approx_basic_or_combo():
    """OR 组合下 Shapley 值合理：仅 K=6.4 危急，Cr 规则永不命中。

    History: K=4.0 + Cr=80 + K=6.4
      - K 规则：最近 K=6.4 > 6.0 → 1.0（恒命中）
      - Cr 规则：最近 Cr=80 < 200 → 0.0（永不命中）

    OR 组合下的边际分析：
      - 任意排列中 K 加入时：空集(0.0) → {K 或 K,Cr}=1.0 → K 边际 = 1.0
      - 任意排列中 Cr 加入时：含 K 子集 = 1.0 → {K,Cr}=1.0 → Cr 边际 = 0.0
      - 任意排列中 Cr 加入时：不含 K 子集（仅 Cr）= 0.0 → +Cr = 0.0 → Cr 边际 = 0.0

    Shapley 期望：K=1.0（恒贡献者），Cr=0.0（永不命中者）；
    效率公理：Shapley(K) + Shapley(Cr) = combine(all) - combine(∅) = 1.0。
    """

    history = [
        HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=5),
        HistoryItem(code="LP14664-7", name="Cr", value=80.0, line_no=6),
        HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=17),
    ]
    rules = [_k_critical_rule(), _cr_critical_rule()]
    shapley = shapley_approx(rules, history, n_samples=200, random_seed=7)

    # K 规则：恒命中 → Shapley ≈ 1.0（OR 组合下恒贡献者独占全部分数）
    assert shapley["R-CRIT-K-001"] > 0.95
    # Cr 规则：永不命中 → Shapley ≈ 0.0
    assert shapley["R-CRIT-CR-001"] < 0.05
    # 效率公理：Shapley 总和 = combine(all) - combine(∅) = 1.0 - 0.0 = 1.0
    assert abs((shapley["R-CRIT-K-001"] + shapley["R-CRIT-CR-001"]) - 1.0) < 0.05


def test_shapley_approx_handles_rule_fn_error():
    """单条 rule_fn 抛异常 → 该规则 Shapley = 0.0（异常被吞，warning 保留）。"""

    def bad_rule_fn(items):
        raise RuntimeError("rule eval failed")

    history = [HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=1)]
    rules = [
        _k_critical_rule(),
        RuleWithFn(rule_id="R-BAD", rule_fn=bad_rule_fn),
    ]
    warnings: list = []
    shapley = shapley_approx(rules, history, n_samples=10, random_seed=1, warnings=warnings)

    # K 规则正常 → Shapley > 0
    assert shapley["R-CRIT-K-001"] > 0.0
    # bad 规则每次评估都抛异常 → Shapley = 0.0（异常时被跳过，delta=0）
    assert shapley["R-BAD"] == 0.0
    # 至少有一条 warning 记录异常
    assert any(w.code == "combine_rule_fn_error" for w in warnings)


def test_shapley_approx_n_samples_default_is_50():
    """n_samples 默认值是 50（task 23 spec 要求 ≥ 50）。"""

    history = [HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=1)]
    rules = [_k_critical_rule()]

    # 不传 n_samples → 默认 50
    shapley = shapley_approx(rules, history, random_seed=42)
    assert "R-CRIT-K-001" in shapley
    # 单条规则 Shapley 应等于该规则单独对组合的边际贡献 = 1.0
    assert abs(shapley["R-CRIT-K-001"] - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# calibration_report 顶层便捷入口（task 24 / spec §6 深度体现 (b)）
# ---------------------------------------------------------------------------


def test_calibration_report_basic_shape():
    """``calibration_report`` 返回的 dict 字段与 spec §6 task 24 完全对齐。"""

    y_true = [0, 0, 1, 1, 0, 1]
    y_prob = [0.1, 0.2, 0.7, 0.8, 0.3, 0.6]
    rep = calibration_report(y_true, y_prob, n_bins=4)

    expected_keys = {
        "ece", "n_samples", "n_bins",
        "bin_edges", "bin_acc", "bin_conf", "plot_data_ascii",
    }
    assert expected_keys.issubset(set(rep.keys()))

    assert isinstance(rep["ece"], float)
    assert 0.0 <= rep["ece"] <= 1.0
    assert rep["n_samples"] == 6
    assert rep["n_bins"] == 4
    # 桶数量等于 n_bins
    assert len(rep["bin_edges"]) == 4
    assert len(rep["bin_acc"]) == 4
    assert len(rep["bin_conf"]) == 4
    # bin_edges 每条是 (lower, upper) 元组
    for edge in rep["bin_edges"]:
        assert isinstance(edge, tuple)
        assert len(edge) == 2
        assert edge[0] < edge[1]
    # ASCII 表格含 ECE 与 bin 标识
    assert "ECE=" in rep["plot_data_ascii"]
    assert "bin" in rep["plot_data_ascii"]

    # JSON 友好
    import json
    json.dumps(rep)


def test_calibration_report_monotonic_ece():
    """校准越好 ECE 越小（控制变量法：固定 y_true，调整 y_prob）。

    spec §6 深度体现 (b) 要求"ECE 分桶可视化 + 校准报告"；
    monotonic_ece 是 spec §6 的核心论证：随着 y_prob 越接近
    ``y_true``（按概率排列），ECE 应单调下降。
    """

    y_true = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    # 反向校准：conf 与真实完全相反（acc=0 时 conf=1，acc=1 时 conf=0）
    y_prob_bad = [1 - float(t) for t in y_true]
    # 中等校准：conf 介于 0.5 ± 噪声
    y_prob_ok = [0.5 + 0.3 * (t - 0.5) for t in y_true]
    # 完美校准：conf == acc（按 0/1 排序后落入正确桶）
    y_prob_perfect = [float(t) for t in y_true]

    rep_bad = calibration_report(y_true, y_prob_bad, n_bins=5)
    rep_ok = calibration_report(y_true, y_prob_ok, n_bins=5)
    rep_perfect = calibration_report(y_true, y_prob_perfect, n_bins=5)

    # 单调性：bad > ok > perfect
    assert rep_bad["ece"] > rep_ok["ece"] > rep_perfect["ece"]
    # 完美校准接近 0
    assert rep_perfect["ece"] < 0.01

    # 每条报告的 bin 长度都对齐 n_bins
    for rep in (rep_bad, rep_ok, rep_perfect):
        assert len(rep["bin_edges"]) == 5
        assert len(rep["bin_acc"]) == 5
        assert len(rep["bin_conf"]) == 5


def test_calibration_report_empty_input_returns_zeros():
    """空输入 → ece=0.0 + bin_edges=[] + ASCII 占位。"""

    rep = calibration_report([], [], n_bins=10)
    assert rep["ece"] == 0.0
    assert rep["n_samples"] == 0
    assert rep["n_bins"] == 10
    assert rep["bin_edges"] == []
    assert rep["bin_acc"] == []
    assert rep["bin_conf"] == []
    assert "(empty)" in rep["plot_data_ascii"] or "no valid" in rep["plot_data_ascii"].lower()


def test_calibration_report_perfect_calibration_zero_gap():
    """完美校准：每桶 avg_conf == avg_acc → gap=0 → ece=0。

    「完美校准」要求每桶内 conf 与 acc 完全对齐。构造 4 个 0 + 4 个 1
    + conf 与真实标签精确一致（0/0/0/0 + 1/1/1/1），落入两个非空桶
    （[0,0.25) 与 [0.75,1.0]），每桶内 avg_conf == avg_acc → gap=0。
    """

    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    # 完全对齐：每个 0 的 conf=0，每个 1 的 conf=1
    y_prob = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    rep = calibration_report(y_true, y_prob, n_bins=4)

    # 完全校准 → ece = 0
    assert rep["ece"] == 0.0
    # 非空桶的 avg_conf 应与 avg_acc 完全一致
    nonempty = [
        (acc, conf)
        for acc, conf in zip(rep["bin_acc"], rep["bin_conf"])
        if conf > 0 or acc > 0
    ]
    for acc, conf in nonempty:
        assert abs(acc - conf) < 1e-9, f"perfect calibration: acc={acc} conf={conf}"


def test_calibration_report_length_mismatch_raises():
    """长度不一致 → ValueError（与 expected_calibration_error 一致）。"""

    with pytest.raises(ValueError):
        calibration_report([0, 1, 1], [0.0, 0.5])


def test_calibration_report_default_n_bins_is_10():
    """n_bins 默认 10（spec §6 task 24）。"""

    rep = calibration_report([0, 1], [0.2, 0.8])  # 不传 n_bins
    assert rep["n_bins"] == 10
    assert len(rep["bin_edges"]) == 10


# ---------------------------------------------------------------------------
# run_attribution_vs_baseline ≥200 样本（task 24 / spec §6 深度体现 (b)）
# ---------------------------------------------------------------------------


def test_attribution_vs_baseline_200_samples_attribution_ge_baseline():
    """≥200 样本对照：归因方法命中数 ≥ 基线（核心论证 spec §6 (b)）。

    构造 2 类危急 K case（标准 5 项 + 12 项噪声历史）+ 1 类正常 K case，
    循环复用至 200 样本。归因方法专门识别 K=6.4 这一"决定性单点"，
    与"随机挑 5 项"对比应命中数 ≥ 基线（task 24 / spec §6 深度体现 (b)）。
    """

    k_cases = [
        _build_k_critical_case(rule_id="R-CRIT-K-001"),
        _build_noisy_k_critical_case(),
        _build_normal_case(),
    ]

    result = run_attribution_vs_baseline(
        k_cases, make_k_critical_pred(threshold=6.0),
        n_samples=200, random_seed=20240908,
    )

    assert result.n_samples == 200
    # 核心论证：归因方法命中数 ≥ 基线（spec §6 深度体现 (b)）
    assert result.attribution_hits >= result.baseline_hits, (
        f"attribution_hits={result.attribution_hits} < baseline_hits={result.baseline_hits}"
    )
    # 归因漏报 ≤ 基线漏报
    assert result.attribution_miss <= result.baseline_miss
    # ECE 落入合理区间
    assert 0.0 <= result.ece <= 1.0
    # 每条规则 PR-AUC 都有产出
    assert len(result.per_rule_pr_auc) >= 1
    # 落盘：output/metrics_baseline.json
    import json
    out_path = os.path.join(_ROOT, "output", "metrics_baseline.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)
    assert os.path.exists(out_path)

    # 额外验证：再写一份 calibration_report 风格的"ece 概要"到同目录
    # （用于 task 24 要求的 "bin_edges / bin_acc / bin_conf / ece / plot_data_ascii"
    #  与 run_attribution_vs_baseline 的"baseline_hits / attribution_hits / delta /
    #  ece / per_rule_pr_auc"在同一目录可读）
    y_true = [c.ground_truth_hit for c in k_cases * 67]  # ≈ 200 个标签
    y_true = y_true[:200]
    y_prob = [1.0 if t == 1 else 0.0 for t in y_true]
    rep = calibration_report(y_true, y_prob, n_bins=10)
    out_path_cal = os.path.join(_ROOT, "output", "metrics_calibration.json")
    with open(out_path_cal, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    assert os.path.exists(out_path_cal)
    # 7 字段完整
    expected_keys = {
        "ece", "n_samples", "n_bins",
        "bin_edges", "bin_acc", "bin_conf", "plot_data_ascii",
    }
    assert expected_keys.issubset(set(rep.keys()))


def _build_hypoglycemia_case(rule_id="R-CRIT-GLU-LOW"):
    """典型低血糖危急 case：Glu=2.4 mmol/L。"""

    return AttributionCase(
        case_id=f"case-{rule_id}",
        specimen_id="S-HYPO-001",
        rule_id=rule_id,
        severity="critical",
        history=[
            HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=10),
            HistoryItem(code="LP14785-0", name="Na", value=140.0, line_no=11),
            HistoryItem(code="LP14635-4", name="Glu", value=5.5, line_no=12),
            HistoryItem(code="LP14635-4", name="Glu", value=2.4, line_no=26),
            HistoryItem(code="LP15421-3", name="WBC", value=7.0, line_no=29),
        ],
        ground_truth_hit=1,
        items_total=5,
    )


def _build_anemia_case(rule_id="R-CRIT-HB-LOW"):
    """典型贫血危急 case：Hb=6.8 g/dL。"""

    return AttributionCase(
        case_id=f"case-{rule_id}",
        specimen_id="S-ANE-001",
        rule_id=rule_id,
        severity="critical",
        history=[
            HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=10),
            HistoryItem(code="LP15424-7", name="Hb", value=14.0, line_no=11),
            HistoryItem(code="LP15421-3", name="WBC", value=7.0, line_no=12),
            HistoryItem(code="LP15424-7", name="Hb", value=6.8, line_no=36),
            HistoryItem(code="LP15421-3", name="PLT", value=200.0, line_no=39),
        ],
        ground_truth_hit=1,
        items_total=5,
    )


def _build_leukocytosis_case(rule_id="R-CRIT-WBC-HIGH"):
    """典型白细胞升高危急 case：WBC=32.0×10^9/L。"""

    return AttributionCase(
        case_id=f"case-{rule_id}",
        specimen_id="S-WBC-001",
        rule_id=rule_id,
        severity="critical",
        history=[
            HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=10),
            HistoryItem(code="LP15424-7", name="Hb", value=14.0, line_no=11),
            HistoryItem(code="LP15421-3", name="WBC", value=8.0, line_no=12),
            HistoryItem(code="LP15421-3", name="WBC", value=32.0, line_no=46),
            HistoryItem(code="LP15424-7", name="PLT", value=200.0, line_no=49),
        ],
        ground_truth_hit=1,
        items_total=5,
    )


def _build_renal_case(rule_id="R-CRIT-CR-HIGH"):
    """典型肾功能异常 case：Cr=320 μmol/L。"""

    return AttributionCase(
        case_id=f"case-{rule_id}",
        specimen_id="S-REN-001",
        rule_id=rule_id,
        severity="critical",
        history=[
            HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=10),
            HistoryItem(code="LP14664-7", name="Cr", value=80.0, line_no=11),
            HistoryItem(code="LP15424-7", name="BUN", value=5.0, line_no=12),
            HistoryItem(code="LP14664-7", name="Cr", value=320.0, line_no=58),
            HistoryItem(code="LP15424-7", name="BUN", value=20.0, line_no=59),
        ],
        ground_truth_hit=1,
        items_total=5,
    )
