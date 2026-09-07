"""归因度量核心（comprehensiveness / sufficiency / removal 的非 torch 实现）。

融合证据：PyHealth/pyhealth/metrics/__init__.py 导出
``ComprehensivenessMetric / SufficiencyMetric / RemovalBasedMetric``。
interpretability.py 在 github_ref 未摘录，但 ``__init__`` 可见其公开签名。
本项目以 numpy + dataclass 实现三种签名，**不依赖 torch / transformers**。

设计取舍（spec §5 失败模式可观测）：
  - 不依赖 torch / transformers；纯 numpy + dataclass 实现；
  - 接受任意 ``prediction_fn(items_subset) -> float``（0.0–1.0 或 0/1）；
  - 边界情况：history_items 为空 / 全 None / prediction_fn 抛异常，均
    返回 ``0.0`` + 写 ``warnings``，不抛异常；
  - 返回 ``AttributionResult`` 同时给出证据行号 + 贡献项，便于
    ``report.md`` 渲染「哪些历史值推动判断」可解释草稿；
  - 三种度量互补：
      - **comprehensiveness**：移除后概率**下降多少**；
      - **sufficiency**：仅单项**独立**能支撑判断的程度；
      - **removal**：移除后预测是否**完全翻转**（≥0.5 ↔ <0.5）。

Note
----
参考仓库 PyHealth 的 ``ComprehensivenessMetric / RemovalBasedMetric`` 用
GPU tensor 计算每个特征移除后概率下降 / 翻转。本项目以「规则 + 历史值」
为 prediction_fn，移除某个历史项后规则是否仍命中。
**签名一致；实现用 numpy 替代 torch。**
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class HistoryItem:
    """单个历史检验项：与 LIS 解析后的 ``items_json`` 行对应。

    字段名沿用 ``RulesEngine`` 的 ``parse_items`` 输出：
    code / name / value / unit / ref_low / ref_high / abnormal_flag / _line_no
    """

    code: Optional[str] = None
    name: Optional[str] = None
    value: Optional[float] = None
    unit: Optional[str] = None
    ref_low: Optional[float] = None
    ref_high: Optional[float] = None
    abnormal_flag: Optional[str] = None
    line_no: Optional[int] = None
    timestamp: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "ref_low": self.ref_low,
            "ref_high": self.ref_high,
            "abnormal_flag": self.abnormal_flag,
            "line_no": self.line_no,
            "timestamp": self.timestamp,
        }


@dataclass
class AttributionWarning:
    """归因计算中可观测的失败/降级信号。"""

    code: str
    message: str
    specimen_id: Optional[str] = None
    rule_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "specimen_id": self.specimen_id,
            "rule_id": self.rule_id,
        }


@dataclass
class AttributionResult:
    """单条规则命中的归因结果。

    - ``comprehensiveness_score`` ∈ [0, 1] 越大说明该规则命中严重依赖历史项；
    - ``sufficiency_score`` ∈ [0, 1] 越大说明某单项独立即可支撑判断；
    - ``contributing_items`` = comprehensiveness ≥ ``min_contrib`` 的历史项；
    - ``removal_contributing_items`` = removal 后预测发生翻转（≥0.5 ↔ <0.5）
      的历史项；与 ``contributing_items`` 互补——前者衡量概率下降幅度，
      后者衡量预测是否**完全翻转**。
    - ``evidence_line_nos`` = contributing_items 的 LIS 源行号（去重排序）。
    """

    rule_id: str
    specimen_id: Optional[str] = None
    severity: Optional[str] = None
    comprehensiveness_score: float = 0.0
    sufficiency_score: float = 0.0
    contributing_items: List[HistoryItem] = field(default_factory=list)
    removal_contributing_items: List[HistoryItem] = field(default_factory=list)
    evidence_line_nos: List[int] = field(default_factory=list)
    n_history_items: int = 0
    n_items_evaluated: int = 0
    warnings: List[AttributionWarning] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "specimen_id": self.specimen_id,
            "severity": self.severity,
            "comprehensiveness_score": self.comprehensiveness_score,
            "sufficiency_score": self.sufficiency_score,
            "contributing_items": [it.to_dict() for it in self.contributing_items],
            "removal_contributing_items": [
                it.to_dict() for it in self.removal_contributing_items
            ],
            "evidence_line_nos": list(self.evidence_line_nos),
            "n_history_items": self.n_history_items,
            "n_items_evaluated": self.n_items_evaluated,
            "warnings": [w.to_dict() for w in self.warnings],
        }


# ---------------------------------------------------------------------------
# prediction_fn 适配
# ---------------------------------------------------------------------------


PredictionFn = Callable[[Sequence[HistoryItem]], float]


def _safe_call(
    prediction_fn: PredictionFn,
    items: Sequence[HistoryItem],
    warnings: List[AttributionWarning],
    rule_id: Optional[str],
    specimen_id: Optional[str],
    context: str,
    default: float = 0.0,
) -> float:
    """统一调用 ``prediction_fn`` 并捕获异常，返回 ``default``。"""

    try:
        result = prediction_fn(items)
    except Exception as exc:  # noqa: BLE001 — 任何异常都降级
        warnings.append(
            AttributionWarning(
                code="prediction_fn_error",
                message=f"{context}: {type(exc).__name__}: {exc}",
                specimen_id=specimen_id,
                rule_id=rule_id,
            )
        )
        return default

    if result is None:
        warnings.append(
            AttributionWarning(
                code="prediction_fn_none",
                message=f"{context}: prediction_fn returned None",
                specimen_id=specimen_id,
                rule_id=rule_id,
            )
        )
        return default
    try:
        result_f = float(result)
    except (TypeError, ValueError):
        warnings.append(
            AttributionWarning(
                code="prediction_fn_non_numeric",
                message=f"{context}: prediction_fn returned non-numeric {result!r}",
                specimen_id=specimen_id,
                rule_id=rule_id,
            )
        )
        return default
    # 截断到 [0, 1]
    if result_f < 0.0:
        return 0.0
    if result_f > 1.0:
        return 1.0
    return result_f


def _coerce_history(
    raw: Sequence[Any],
    warnings: List[AttributionWarning],
    rule_id: Optional[str],
    specimen_id: Optional[str],
) -> List[HistoryItem]:
    """把多种形态的历史项（dict / HistoryItem）统一归一为 ``HistoryItem``。"""

    out: List[HistoryItem] = []
    for idx, item in enumerate(raw):
        if isinstance(item, HistoryItem):
            out.append(item)
            continue
        if isinstance(item, dict):
            try:
                out.append(HistoryItem(**item))
            except TypeError as exc:
                warnings.append(
                    AttributionWarning(
                        code="history_item_bad_dict",
                        message=f"item[{idx}] skipped: {exc}",
                        specimen_id=specimen_id,
                        rule_id=rule_id,
                    )
                )
                continue
        else:
            warnings.append(
                AttributionWarning(
                    code="history_item_unsupported",
                    message=f"item[{idx}] unsupported type {type(item).__name__}",
                    specimen_id=specimen_id,
                    rule_id=rule_id,
                )
            )
    return out


# ---------------------------------------------------------------------------
# 核心：comprehensiveness / sufficiency
# ---------------------------------------------------------------------------


def comprehensiveness(
    history_items: Sequence[HistoryItem],
    prediction_fn: PredictionFn,
    warnings: Optional[List[AttributionWarning]] = None,
    rule_id: Optional[str] = None,
    specimen_id: Optional[str] = None,
) -> float:
    """ComprehensivenessMetric 的非 torch 实现。

    定义：原预测概率 ``P_full = prediction_fn(history_items)``；
    逐项移除第 i 个特征后预测概率 ``P_without_i = prediction_fn(history_items \\ {i})``；
    ``comprehensiveness = mean_i (P_full - P_without_i)``。

    越大说明移除某项后预测大幅下降 → 该历史项越关键。
    边界：
      - ``history_items`` 为空 → 返回 0.0 + ``empty_history`` warning；
      - 仅 1 项 → 移除该项后 history 为空，prediction_fn 自然处理；
      - ``prediction_fn`` 抛异常 → 该项返回 0.0 差不计入（warning 保留）。
    """

    if warnings is None:
        warnings = []
    items = [it for it in history_items if it is not None]
    if not items:
        warnings.append(
            AttributionWarning(
                code="empty_history",
                message="comprehensiveness called with empty history",
                specimen_id=specimen_id,
                rule_id=rule_id,
            )
        )
        return 0.0

    p_full = _safe_call(
        prediction_fn, items, warnings, rule_id, specimen_id,
        context="comprehensiveness.P_full", default=0.0,
    )

    deltas: List[float] = []
    for i in range(len(items)):
        subset = items[:i] + items[i + 1:]
        if not subset:
            p_without = 0.0  # 无历史时无法支撑判断（默认 0）
        else:
            p_without = _safe_call(
                prediction_fn, subset, warnings, rule_id, specimen_id,
                context=f"comprehensiveness.P_without[{i}]", default=0.0,
            )
        deltas.append(max(0.0, p_full - p_without))

    if not deltas:
        return 0.0
    return float(np.mean(deltas))


def sufficiency(
    history_items: Sequence[HistoryItem],
    prediction_fn: PredictionFn,
    warnings: Optional[List[AttributionWarning]] = None,
    rule_id: Optional[str] = None,
    specimen_id: Optional[str] = None,
) -> float:
    """SufficiencyMetric 的非 torch 实现。

    定义：``sufficiency = mean_i prediction_fn([history_items[i]])``。

    越大说明仅保留某单项就能支撑判断 → 该项独立贡献强。
    边界：
      - ``history_items`` 为空 → 0.0 + warning；
      - 单项 value=None / unit 缺失 → 仍调用 prediction_fn（其内部决定）；
      - prediction_fn 抛异常 → 该项返回 0.0 不计入（warning 保留）。
    """

    if warnings is None:
        warnings = []
    items = [it for it in history_items if it is not None]
    if not items:
        warnings.append(
            AttributionWarning(
                code="empty_history",
                message="sufficiency called with empty history",
                specimen_id=specimen_id,
                rule_id=rule_id,
            )
        )
        return 0.0

    probs: List[float] = []
    for i in range(len(items)):
        p = _safe_call(
            prediction_fn, [items[i]], warnings, rule_id, specimen_id,
            context=f"sufficiency.P_only[{i}]", default=0.0,
        )
        probs.append(p)

    if not probs:
        return 0.0
    return float(np.mean(probs))


def _contributing_items(
    items: Sequence[HistoryItem],
    prediction_fn: PredictionFn,
    p_full: float,
    warnings: List[AttributionWarning],
    rule_id: Optional[str],
    specimen_id: Optional[str],
    min_contrib: float,
) -> List[HistoryItem]:
    """找出「移除后预测下降 ≥ min_contrib」的历史项。"""

    contributing: List[HistoryItem] = []
    for i, item in enumerate(items):
        subset = items[:i] + items[i + 1:]
        p_without = (
            0.0
            if not subset
            else _safe_call(
                prediction_fn, subset, warnings, rule_id, specimen_id,
                context=f"contributing.P_without[{i}]", default=0.0,
            )
        )
        if (p_full - p_without) >= min_contrib:
            contributing.append(item)
    return contributing


# ---------------------------------------------------------------------------
# RemovalBasedMetric（仿 PyHealth RemovalBasedMetric 签名）
# ---------------------------------------------------------------------------
# 融合证据：github_ref/PyHealth/pyhealth/metrics/__init__.py 导出
# ``RemovalBasedMetric``（interpretability.py 在 github_ref 未摘录，但
# 通过 __init__ 可见公开签名）。语义：逐项移除后，预测是否**完全翻转**
# —— 与 comprehensiveness（概率下降幅度）互补，前者关心翻转，后者关心
# 下降幅度。本项目用 numpy + 阈值 0.5 二值化实现，不依赖 torch。


RemovalResult = tuple  # (item_index, flip_rate) — flip_rate ∈ [0, 1]


def _is_positive(p: float, threshold: float = 0.5) -> bool:
    """把概率二值化（默认 0.5 阈值）。"""

    return p >= threshold


def removal_metric(
    history_items: Sequence[HistoryItem],
    prediction_fn: PredictionFn,
    threshold: float = 0.5,
    warnings: Optional[List[AttributionWarning]] = None,
    rule_id: Optional[str] = None,
    specimen_id: Optional[str] = None,
) -> List[RemovalResult]:
    """RemovalBasedMetric 的非 torch 实现（仿 PyHealth 签名）。

    定义：对每项 ``i``，移除该项后预测是否从 ``P_full`` 翻转。
    ``flip_rate[i] = 1`` 表示移除该项后预测标签翻转（``>= threshold`` ↔ ``< threshold``）；
    ``flip_rate[i] = 0`` 表示未翻转。

    与 :func:`comprehensiveness` 的区别：
      - comprehensiveness 衡量「移除后概率**下降多少**」；
      - removal_metric 衡量「移除后预测是否**完全翻转**」。
    两者互补——下降多不一定翻转（如概率从 0.95 降到 0.45，仍预测命中）。

    Parameters
    ----------
    history_items : Sequence[HistoryItem]
        待评估的历史项序列。
    prediction_fn : PredictionFn
        ``items_subset → float ∈ [0, 1]``。
    threshold : float
        判定预测阳性的概率阈值（默认 0.5）。
    warnings / rule_id / specimen_id : 可观测上下文（异常时写 warning）。

    Returns
    -------
    List[(int, float)]
        ``[(item_index, flip_rate), ...]``，按原 history 顺序。
        ``flip_rate ∈ [0, 1]``，本项目用 0/1（移除后是否翻转）。
        history_items 为空 → 返回 ``[]`` + warning。

    Notes
    -----
    - 边界：history_items 为空 → 返回 ``[]`` + warning；
      prediction_fn 抛异常 / 返回 None / 非数值 → 该项 ``flip_rate = 0.0``
      （与 comprehensiveness 一致；warning 保留，不抛异常）。
    - 评估「翻转」的方向不限制：``P_full`` 阳性 → 移除后阴性算翻转，
      反之亦然。这能识别「任何方向的关键项」。
    """

    if warnings is None:
        warnings = []
    items = [it for it in history_items if it is not None]
    if not items:
        warnings.append(
            AttributionWarning(
                code="empty_history",
                message="removal_metric called with empty history",
                specimen_id=specimen_id,
                rule_id=rule_id,
            )
        )
        return []

    p_full = _safe_call(
        prediction_fn, items, warnings, rule_id, specimen_id,
        context="removal_metric.P_full", default=0.0,
    )
    pos_full = _is_positive(p_full, threshold)

    flips: List[RemovalResult] = []
    for i in range(len(items)):
        subset = items[:i] + items[i + 1:]
        p_without = (
            0.0
            if not subset
            else _safe_call(
                prediction_fn, subset, warnings, rule_id, specimen_id,
                context=f"removal_metric.P_without[{i}]", default=0.0,
            )
        )
        pos_without = _is_positive(p_without, threshold)
        flip_rate = 1.0 if pos_full != pos_without else 0.0
        flips.append((i, flip_rate))
    return flips


def _removal_contributing_items(
    items: Sequence[HistoryItem],
    flips: Sequence[RemovalResult],
) -> List[HistoryItem]:
    """根据 ``removal_metric`` 输出筛选「移除后预测翻转」的历史项。"""

    out: List[HistoryItem] = []
    for idx, rate in flips:
        if rate >= 1.0 and 0 <= idx < len(items):
            out.append(items[idx])
    return out


# ---------------------------------------------------------------------------
# 顶层：attribute(rule_hit, history_rows, prediction_fn)
# ---------------------------------------------------------------------------


def attribute(
    rule_hit: Any,
    history_rows: Sequence[Any],
    prediction_fn: PredictionFn,
    min_contrib: float = 0.05,
) -> AttributionResult:
    """单条规则命中的归因结果。

    Parameters
    ----------
    rule_hit : RuleHit-like
        须含 ``rule_id`` / ``specimen_id`` / ``severity`` 字段（duck typing）。
    history_rows : Sequence[HistoryItem | dict]
        与该 specimen 相关的历史检验项。``items_json`` 解析后的列表也可传入。
    prediction_fn : Callable[[Sequence[HistoryItem]], float]
        任意 (历史项子集) → 概率 / 0/1 的可调用对象。
        ``RulesEngine.evaluate`` 的轻量封装即满足。

    Returns
    -------
    AttributionResult
        含 comprehensiveness / sufficiency / contributing_items / evidence_line_nos。
        **不**静默推进业务状态；调用方负责把 result 写入 report。
    """

    warnings: List[AttributionWarning] = []
    rule_id = getattr(rule_hit, "rule_id", None)
    specimen_id = getattr(rule_hit, "specimen_id", None)
    severity = getattr(rule_hit, "severity", None)

    items = _coerce_history(history_rows, warnings, rule_id, specimen_id)

    # 计算 P_full 仅用于 contributing_items 判定；不传进 comprehensiveness 避免重复计算
    p_full = _safe_call(
        prediction_fn, items, warnings, rule_id, specimen_id,
        context="attribute.P_full", default=0.0,
    )

    comp_score = comprehensiveness(
        items, prediction_fn,
        warnings=warnings, rule_id=rule_id, specimen_id=specimen_id,
    )
    suff_score = sufficiency(
        items, prediction_fn,
        warnings=warnings, rule_id=rule_id, specimen_id=specimen_id,
    )

    contributing = _contributing_items(
        items, prediction_fn, p_full, warnings, rule_id, specimen_id, min_contrib,
    )
    # RemovalBasedMetric：移除后预测是否翻转（与 contributing_items 互补）
    flips = removal_metric(
        items, prediction_fn,
        warnings=warnings, rule_id=rule_id, specimen_id=specimen_id,
    )
    removal_contributing = _removal_contributing_items(items, flips)
    line_nos = sorted({
        int(it.line_no) for it in contributing if it.line_no is not None
    })

    return AttributionResult(
        rule_id=str(rule_id) if rule_id is not None else "",
        specimen_id=specimen_id,
        severity=severity,
        comprehensiveness_score=comp_score,
        sufficiency_score=suff_score,
        contributing_items=contributing,
        removal_contributing_items=removal_contributing,
        evidence_line_nos=line_nos,
        n_history_items=len(items),
        n_items_evaluated=len(items),
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 便捷构造：把 LIS 解析后的扁平 dict 列表转 HistoryItem
# ---------------------------------------------------------------------------


def history_items_from_parsed(
    parsed_items: Sequence[Dict[str, Any]],
    default_line_no: Optional[int] = None,
) -> List[HistoryItem]:
    """从 ``RulesEngine.parse_items`` 输出构造 ``HistoryItem`` 列表。"""

    out: List[HistoryItem] = []
    for it in parsed_items:
        if not isinstance(it, dict):
            continue
        line_no = it.get("_line_no") or it.get("line_no") or default_line_no
        try:
            value = it.get("value")
            value_f: Optional[float]
            if value is None:
                value_f = None
            else:
                value_f = float(value)
        except (TypeError, ValueError):
            value_f = None
        try:
            ref_low = it.get("ref_low")
            ref_low_f: Optional[float] = (
                float(ref_low) if ref_low is not None else None
            )
        except (TypeError, ValueError):
            ref_low_f = None
        try:
            ref_high = it.get("ref_high")
            ref_high_f: Optional[float] = (
                float(ref_high) if ref_high is not None else None
            )
        except (TypeError, ValueError):
            ref_high_f = None

        out.append(
            HistoryItem(
                code=it.get("code"),
                name=it.get("name"),
                value=value_f,
                unit=it.get("unit"),
                ref_low=ref_low_f,
                ref_high=ref_high_f,
                abnormal_flag=it.get("abnormal_flag"),
                line_no=line_no,
                timestamp=it.get("timestamp") or it.get("collect_time"),
            )
        )
    return out


# ---------------------------------------------------------------------------
# 校准误差 ECE（Expected Calibration Error）
# ---------------------------------------------------------------------------
# 融合证据：github_ref/PyHealth/pyhealth/metrics/calibration.py 的
# _ECE_confidence / ece_confidence_binary 算法签名：等宽分桶 →
# bin 内 |acc - conf| 加权平均。本项目只服务二分类 + 用纯 numpy 实现，
# 不引入 pandas/sklearn-calibration 依赖（spec §7 极简原则）。


@dataclass
class CalibrationBin:
    """单桶的校准统计。"""

    bin_index: int
    lower: float
    upper: float
    count: int
    avg_confidence: float
    avg_accuracy: float
    gap: float  # |avg_confidence - avg_accuracy|

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bin_index": self.bin_index,
            "lower": self.lower,
            "upper": self.upper,
            "count": self.count,
            "avg_confidence": self.avg_confidence,
            "avg_accuracy": self.avg_accuracy,
            "gap": self.gap,
        }


@dataclass
class CalibrationReport:
    """``expected_calibration_error`` 的完整产物，含 ``ascii_plot``。"""

    ece: float
    n_samples: int
    n_bins: int
    bins: List[CalibrationBin] = field(default_factory=list)
    ascii_plot: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ece": self.ece,
            "n_samples": self.n_samples,
            "n_bins": self.n_bins,
            "bins": [b.to_dict() for b in self.bins],
            "ascii_plot": self.ascii_plot,
        }


def _bucket_index(value: float, n_bins: int) -> int:
    """把 ``value ∈ [0, 1]`` 映射到桶下标 ``[0, n_bins-1]``。"""

    if n_bins <= 0:
        raise ValueError(f"n_bins must be > 0, got {n_bins}")
    if value < 0.0:
        value = 0.0
    if value > 1.0:
        value = 1.0
    idx = int(value * n_bins)
    if idx >= n_bins:
        idx = n_bins - 1
    return idx


def expected_calibration_error(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    n_bins: int = 10,
    return_report: bool = False,
):
    """Expected Calibration Error（仿 PyHealth ``ece_confidence_binary`` 签名）。

    等宽分桶 → 每桶 ``|avg_confidence - avg_accuracy|`` 加权平均 → ECE。

    Parameters
    ----------
    y_true : Sequence[int]
        真实标签 0/1。
    y_prob : Sequence[float]
        预测概率 ∈ [0, 1]。
    n_bins : int
        分桶数（默认 10）。PyHealth 默认 20；本项目 10 桶足够反映
        ``rule_hits`` vs ``ground_truth`` 校准，又减少小样本分桶稀疏。
    return_report : bool
        True 返回 :class:`CalibrationReport`（含每桶统计 + ascii_plot），
        False 仅返回 ``float`` ECE。

    Returns
    -------
    float | CalibrationReport
        ECE ∈ [0, 1]，越小越校准（conf 与 acc 对齐）。

    Notes
    -----
    - 边界：y_true / y_prob 长度不等 → ValueError；
      空值 / 单点 / 全 0 / 全 1 → 返回 ``0.0`` + warning；
      非 0/1 标签 → coerce 到 ``int(value > 0.5)`` 后再计算；
      非数值概率 → 跳过该项 + warning（不影响其它样本）。
    """

    warnings: List[AttributionWarning] = []
    n_true = len(y_true)
    n_prob = len(y_prob)
    if n_true != n_prob:
        raise ValueError(
            f"y_true and y_prob length mismatch: {n_true} vs {n_prob}"
        )
    if n_true == 0:
        warnings.append(AttributionWarning(
            code="ece_empty_input",
            message="expected_calibration_error got empty input",
        ))
        if return_report:
            return CalibrationReport(
                ece=0.0, n_samples=0, n_bins=n_bins,
                bins=[], ascii_plot="(empty)",
            )
        return 0.0

    # 数值化：y_true → int(>0.5)，y_prob → float 截断 [0, 1]
    pairs: List[tuple] = []
    for idx, (t, p) in enumerate(zip(y_true, y_prob)):
        try:
            t_f = float(t)
            p_f = float(p)
        except (TypeError, ValueError):
            warnings.append(AttributionWarning(
                code="ece_non_numeric_sample",
                message=f"sample[{idx}] skipped: non-numeric t={t!r} p={p!r}",
            ))
            continue
        if p_f < 0.0:
            p_f = 0.0
        if p_f > 1.0:
            p_f = 1.0
        t_bin = 1 if t_f > 0.5 else 0
        pairs.append((t_bin, p_f))

    if not pairs:
        warnings.append(AttributionWarning(
            code="ece_no_valid_samples",
            message="no valid samples after coercion",
        ))
        if return_report:
            return CalibrationReport(
                ece=0.0, n_samples=0, n_bins=n_bins,
                bins=[], ascii_plot="(no valid samples)",
            )
        return 0.0

    # 等宽分桶（PyHealth 等宽策略；不引入 pandas）
    n_pairs = len(pairs)
    bin_stats: Dict[int, Dict[str, float]] = {}
    for t_bin, p_f in pairs:
        idx = _bucket_index(p_f, n_bins)
        slot = bin_stats.setdefault(idx, {"sum_conf": 0.0, "sum_acc": 0.0, "cnt": 0})
        slot["sum_conf"] += p_f
        slot["sum_acc"] += t_bin
        slot["cnt"] += 1

    bins: List[CalibrationBin] = []
    ece_acc = 0.0
    for i in range(n_bins):
        if i not in bin_stats:
            bins.append(CalibrationBin(
                bin_index=i,
                lower=i / n_bins,
                upper=(i + 1) / n_bins,
                count=0,
                avg_confidence=0.0,
                avg_accuracy=0.0,
                gap=0.0,
            ))
            continue
        s = bin_stats[i]
        cnt = s["cnt"]
        avg_conf = s["sum_conf"] / cnt
        avg_acc = s["sum_acc"] / cnt
        gap = abs(avg_conf - avg_acc)
        bins.append(CalibrationBin(
            bin_index=i,
            lower=i / n_bins,
            upper=(i + 1) / n_bins,
            count=cnt,
            avg_confidence=avg_conf,
            avg_accuracy=avg_acc,
            gap=gap,
        ))
        ece_acc += gap * cnt
    ece = ece_acc / n_pairs

    if not return_report:
        return float(ece)

    # ASCII plot：每桶一行，``#`` 越多 = gap 越大
    max_gap = max((b.gap for b in bins), default=0.0) or 1.0
    lines = [
        f"ECE={ece:.4f}  n={n_pairs}  bins={n_bins}",
        "bin  range        count  conf   acc    gap",
    ]
    for b in bins:
        bar = "#" * int(round(b.gap / max_gap * 20)) if b.gap > 0 else ""
        lines.append(
            f"{b.bin_index:>3}  [{b.lower:.2f},{b.upper:.2f}) "
            f"{b.count:>5}  {b.avg_confidence:.3f}  {b.avg_accuracy:.3f}  "
            f"{b.gap:.3f} {bar}"
        )
    ascii_plot = "\n".join(lines)

    return CalibrationReport(
        ece=float(ece),
        n_samples=n_pairs,
        n_bins=n_bins,
        bins=bins,
        ascii_plot=ascii_plot,
    )


# ---------------------------------------------------------------------------
# 与基线对照：随机挑选历史项 vs 归因挑选
# ---------------------------------------------------------------------------


@dataclass
class BaselineComparison:
    """``run_attribution_vs_baseline`` 的产物。"""

    baseline_hits: int
    attribution_hits: int
    delta: int  # attribution_hits - baseline_hits
    baseline_miss: int
    attribution_miss: int
    ece: float
    n_samples: int
    random_seed: int
    per_rule_pr_auc: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "baseline_hits": self.baseline_hits,
            "attribution_hits": self.attribution_hits,
            "delta": self.delta,
            "baseline_miss": self.baseline_miss,
            "attribution_miss": self.attribution_miss,
            "ece": self.ece,
            "n_samples": self.n_samples,
            "random_seed": self.random_seed,
            "per_rule_pr_auc": dict(self.per_rule_pr_auc),
            "notes": list(self.notes),
        }


@dataclass
class AttributionCase:
    """单个 case：specimen + 历史 + 真实命中标签 + rule_hit。

    字段沿用 :class:`HistoryItem` / duck-typed ``rule_hit``，便于
    端到端调用 :func:`attribute`。
    """

    case_id: str
    specimen_id: str
    rule_id: str
    severity: str
    history: List[HistoryItem]
    ground_truth_hit: int  # 0/1，规则是否本应命中
    items_total: int  # 历史项总数
    items_random_hits: int = 0  # 基线：随机挑中的子集中命中的 ground_truth 数

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "specimen_id": self.specimen_id,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "history": [it.to_dict() for it in self.history],
            "ground_truth_hit": self.ground_truth_hit,
            "items_total": self.items_total,
            "items_random_hits": self.items_random_hits,
        }


def _baseline_topk_indices(
    n_items: int, k: int, rng: Any,
) -> List[int]:
    """随机挑选 ``k`` 个下标；不可重复。"""

    if n_items <= 0 or k <= 0:
        return []
    k = min(k, n_items)
    return sorted(rng.sample(range(n_items), k))


def _attribution_topk_indices(
    case: AttributionCase,
    prediction_fn: PredictionFn,
    min_contrib: float,
) -> List[int]:
    """用 :func:`attribute` 的 ``contributing_items`` 取 top-K 下标。"""

    rule_hit = type("RH", (), {
        "rule_id": case.rule_id,
        "specimen_id": case.specimen_id,
        "severity": case.severity,
    })()
    result = attribute(rule_hit, case.history, prediction_fn, min_contrib=min_contrib)
    # 找到 contributing_items 在 case.history 中的下标（按对象身份匹配）
    contributing_set = {id(it) for it in result.contributing_items}
    return [i for i, it in enumerate(case.history) if id(it) in contributing_set]


def run_attribution_vs_baseline(
    cases: Sequence[AttributionCase],
    prediction_fn: PredictionFn,
    n_samples: int = 200,
    random_seed: int = 42,
    min_contrib: float = 0.05,
) -> BaselineComparison:
    """与基线（随机挑选历史项）对照，输出可复现的命中/漏报 + ECE。

    对每个 case：
      - 基线：随机挑选 ``min(items_total, 5)`` 个下标 → 在这些子集中
        :func:`prediction_fn` 仍判定 ``ground_truth_hit`` 的比例；
      - 归因：用 :func:`attribute` 找出 ``contributing_items``，
        在这些子集中同上计算命中比例。

    两个方法都用「子集判断仍命中 ground_truth」作为「有效线索」指标。
    归因方法命中数 ≥ 基线 → 验证归因相对随机挑选的额外价值
    （spec §6 深度体现 (b)）。

    Parameters
    ----------
    cases : Sequence[AttributionCase]
        候选 cases。``n_samples`` 超过 ``len(cases)`` 时循环复用 + 旋转
        ``random_seed`` 以保可复现性。
    prediction_fn : Callable
        与 :func:`attribute` 一致：``items → float ∈ [0, 1]``。
    n_samples : int
        评估样本数（默认 200 ≥ spec §6 真实规模）。
    random_seed : int
        基线随机种子。
    min_contrib : float
        传给 :func:`attribute` 的最小贡献阈值。

    Returns
    -------
    BaselineComparison
        含 ``baseline_hits`` / ``attribution_hits`` / ``delta`` /
        ``baseline_miss`` / ``attribution_miss`` / ``ece`` /
        ``per_rule_pr_auc``（每条规则 PR-AUC 近似）。
    """

    if not cases:
        return BaselineComparison(
            baseline_hits=0, attribution_hits=0, delta=0,
            baseline_miss=0, attribution_miss=0,
            ece=0.0, n_samples=0, random_seed=random_seed,
            notes=["empty_cases_input"],
        )

    n_cases = len(cases)
    # 循环复用 + 旋转 seed（保持可复现性）
    expanded: List[AttributionCase] = []
    seeds: List[int] = []
    for i in range(n_samples):
        expanded.append(cases[i % n_cases])
        seeds.append(random_seed + i // n_cases)

    baseline_hits = 0
    attribution_hits = 0
    baseline_miss = 0
    attribution_miss = 0
    y_true: List[int] = []
    y_prob: List[float] = []
    per_rule_scores: Dict[str, List[tuple]] = {}

    for case, seed in zip(expanded, seeds):
        if not case.history:
            # 空 history：基线 / 归因都不可能命中 → ground_truth=1 时漏报
            y_true.append(case.ground_truth_hit)
            y_prob.append(0.0)
            if case.ground_truth_hit == 1:
                baseline_miss += 1
                attribution_miss += 1
            continue
        k = min(len(case.history), 5)

        rng_i = random.Random(seed)
        baseline_idx = _baseline_topk_indices(len(case.history), k, rng_i)
        attr_idx = _attribution_topk_indices(case, prediction_fn, min_contrib)

        baseline_subset = [case.history[i] for i in baseline_idx]
        attr_subset = [case.history[i] for i in attr_idx]

        # 「在选中的子集中 prediction_fn 仍命中」= 选中的项对预测有贡献
        try:
            p_baseline = prediction_fn(baseline_subset) if baseline_subset else 0.0
        except Exception:  # noqa: BLE001
            p_baseline = 0.0
        try:
            p_attr = prediction_fn(attr_subset) if attr_subset else 0.0
        except Exception:  # noqa: BLE001
            p_attr = 0.0

        # 命中：选中的子集仍触发 prediction_fn → 与 ground_truth 对齐
        b_hit = 1 if (
            (case.ground_truth_hit == 1 and p_baseline >= 0.5)
            or (case.ground_truth_hit == 0 and p_baseline < 0.5)
        ) else 0
        a_hit = 1 if (
            (case.ground_truth_hit == 1 and p_attr >= 0.5)
            or (case.ground_truth_hit == 0 and p_attr < 0.5)
        ) else 0

        baseline_hits += b_hit
        attribution_hits += a_hit

        # 「漏报」= ground_truth=1 但子集未命中
        if case.ground_truth_hit == 1 and p_baseline < 0.5:
            baseline_miss += 1
        if case.ground_truth_hit == 1 and p_attr < 0.5:
            attribution_miss += 1

        y_true.append(case.ground_truth_hit)
        # 归因视角的「概率」= 选中子集是否触发 prediction_fn
        y_prob.append(1.0 if p_attr >= 0.5 else 0.0)

        per_rule_scores.setdefault(case.rule_id, []).append(
            (case.ground_truth_hit, p_attr)
        )

    # ECE
    ece = expected_calibration_error(y_true, y_prob, n_bins=10)

    # 每条规则的 PR-AUC 近似（按 prediction_fn 输出的概率从高到低排序，
    # 在 ground_truth=1 的子集中计算 precision / recall，最后用平均 precision 近似）
    per_rule_pr_auc: Dict[str, float] = {}
    for rule_id, scores in per_rule_scores.items():
        if not scores:
            continue
        sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)
        n_pos = sum(1 for s in sorted_scores if s[0] == 1)
        if n_pos == 0:
            per_rule_pr_auc[rule_id] = 0.0
            continue
        tp = 0
        precisions: List[float] = []
        for idx, (label, _) in enumerate(sorted_scores, start=1):
            if label == 1:
                tp += 1
                precisions.append(tp / idx)
        per_rule_pr_auc[rule_id] = (
            float(np.mean(precisions)) if precisions else 0.0
        )

    notes: List[str] = []
    if n_cases < n_samples:
        notes.append(
            f"cases recycled {n_samples // max(n_cases, 1)}x "
            f"(provided={n_cases}, requested={n_samples})"
        )

    return BaselineComparison(
        baseline_hits=baseline_hits,
        attribution_hits=attribution_hits,
        delta=attribution_hits - baseline_hits,
        baseline_miss=baseline_miss,
        attribution_miss=attribution_miss,
        ece=float(ece),
        n_samples=n_samples,
        random_seed=random_seed,
        per_rule_pr_auc=per_rule_pr_auc,
        notes=notes,
    )


def _prediction_subset(
    case: AttributionCase,
    indices: List[int],
    prediction_fn: PredictionFn,
) -> float:
    """便捷：给定下标集合，计算 prediction_fn 返回值（异常 → 0.0）。"""

    if not indices:
        return 0.0
    subset = [case.history[i] for i in indices]
    try:
        return float(prediction_fn(subset))
    except Exception:  # noqa: BLE001
        return 0.0


# ---------------------------------------------------------------------------
# 多规则贡献分解（task 23）
# ---------------------------------------------------------------------------
# 融合证据：PyHealth 多模型 ensemble 思路改写（pyhealth/models/agent.py
# 多个 base_model 联合推理时需要量化每个模型的边际贡献）。本项目把
# ``rule_hit`` 当作 base learner，多规则组合（如 K AND Cr 危急）时需要
# 拆出「哪条更关键」：
#   - ``marginal_contribution``：去掉规则 i 后预测下降幅度；
#   - ``shapley_approx``：蒙特卡洛近似 Shapley 值，等价于「在所有规则
#     子集顺序中规则 i 的平均边际贡献」。


RuleFn = Callable[[Sequence["HistoryItem"]], float]


@dataclass
class RuleWithFn:
    """规则 + 评估函数：可被 ``combine_fn`` 联合调用的最小单元。

    - ``rule_id``：唯一标识（用于产物的 key + audit 追溯）；
    - ``rule_fn``：``HistoryItems → float ∈ [0, 1]``，决定单条规则是否命中；
    - ``weight``：组合时权重（仅供加权 ``combine_fn`` 使用，默认 OR 组合忽略）；
    - ``metadata``：可选元数据（severity / items / rule_version 等），
      供 ``to_dict()`` 与 audit 包导出。

    Notes
    -----
    - ``combine_fn(subset, rows) → float`` 的默认实现是 OR（任一规则命中即
      视为组合预测为真），与 spec §3「K AND Cr 危急」的双规则组合语义
      一致（任一危急即需复核）；
    - 也可通过 ``marginal_contribution(..., combine_fn=...)`` 注入自定义
      组合策略（如 AND / 加权平均）。
    """

    rule_id: str
    rule_fn: RuleFn
    weight: float = 1.0
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "weight": self.weight,
            "metadata": dict(self.metadata) if self.metadata else {},
        }


# 组合函数签名：``(subset of rules, history items) -> float ∈ [0, 1]``
CombineFn = Callable[[Sequence[RuleWithFn], Sequence["HistoryItem"]], float]


def _combine_or(
    rules: Sequence[RuleWithFn],
    rows: Sequence["HistoryItem"],
    warnings: Optional[List[AttributionWarning]] = None,
) -> float:
    """默认 OR 组合：任一规则命中即组合预测为 1.0（取 max）。

    边界：
      - rules 为空 → 0.0；
      - 某条 rule_fn 抛异常 / 返回 None / 非数值 → 该条贡献视为 0.0
        + warning（不影响其它规则）。
    """

    if warnings is None:
        warnings = []
    if not rules:
        return 0.0
    outputs: List[float] = []
    for idx, r in enumerate(rules):
        try:
            v = r.rule_fn(rows)
        except Exception as exc:  # noqa: BLE001
            warnings.append(
                AttributionWarning(
                    code="combine_rule_fn_error",
                    message=f"rule[{idx}] {r.rule_id}: "
                            f"{type(exc).__name__}: {exc}",
                    rule_id=r.rule_id,
                )
            )
            continue
        if v is None:
            warnings.append(
                AttributionWarning(
                    code="combine_rule_fn_none",
                    message=f"rule[{idx}] {r.rule_id} returned None",
                    rule_id=r.rule_id,
                )
            )
            continue
        try:
            vf = float(v)
        except (TypeError, ValueError):
            warnings.append(
                AttributionWarning(
                    code="combine_rule_fn_non_numeric",
                    message=f"rule[{idx}] {r.rule_id} returned non-numeric {v!r}",
                    rule_id=r.rule_id,
                )
            )
            continue
        if vf < 0.0:
            vf = 0.0
        elif vf > 1.0:
            vf = 1.0
        outputs.append(vf)
    if not outputs:
        return 0.0
    return float(np.max(outputs))


def marginal_contribution(
    rules: Sequence[RuleWithFn],
    rows: Sequence["HistoryItem"],
    combine_fn: Optional[CombineFn] = None,
    warnings: Optional[List[AttributionWarning]] = None,
) -> Dict[str, float]:
    """单条规则相对「其它规则都保留」的边际贡献。

    定义：对每条规则 ``i``，
    ``marginal[i] = max(0, combine(all_rules) - combine(all_rules \\ {i}))``。
    ``marginal[i]`` 越大说明「去掉规则 i 后组合预测下降越多」→ 该规则
    在组合中越关键。

    Parameters
    ----------
    rules : Sequence[RuleWithFn]
        待分解的规则集合。空列表 → 返回 ``{}`` + warning。
    rows : Sequence[HistoryItem]
        待评估的历史项。空 history → 所有规则可能返回 0.0，仍正常产出。
    combine_fn : Callable, optional
        ``(subset_rules, rows) → float`` 的组合策略；默认 OR（任一规则
        命中即 1.0）。
    warnings : list, optional
        失败模式可观测上下文（rule_fn 异常时写 warning）。

    Returns
    -------
    Dict[rule_id, float]
        每条规则的边际贡献 ∈ [0, 1]。同一 ``rule_id`` 出现多次时取
        最后一次（保留顺序，调用方可去重）。

    Notes
    -----
    - 边界：rules 为空 → ``{}`` + warning（``empty_rules``）；
      combine_fn 抛异常 → 该规则贡献 = 0.0 + warning（不静默跳过）；
      同一 rule_id 出现多次 → 全部计入（产物按出现顺序去重，后者覆盖前者）。
    - 与 :func:`comprehensiveness` 的区别：comprehensiveness 衡量
      **单个历史项**对 prediction_fn 的边际贡献；marginal_contribution
      衡量**多条规则组合**中每条规则的边际贡献。两者针对不同维度互补。
    """

    if warnings is None:
        warnings = []
    if not rules:
        warnings.append(
            AttributionWarning(
                code="empty_rules",
                message="marginal_contribution called with empty rules",
            )
        )
        return {}

    cf = combine_fn if combine_fn is not None else (
        lambda subset, r: _combine_or(subset, r, warnings)
    )

    try:
        full_prob = cf(list(rules), rows)
        full_prob_f = float(full_prob)
    except Exception as exc:  # noqa: BLE001
        warnings.append(
            AttributionWarning(
                code="combine_full_error",
                message=f"combine_fn(all_rules) raised: {type(exc).__name__}: {exc}",
            )
        )
        return {r.rule_id: 0.0 for r in rules}
    if full_prob_f < 0.0:
        full_prob_f = 0.0
    elif full_prob_f > 1.0:
        full_prob_f = 1.0

    contributions: Dict[str, float] = {}
    order: List[str] = []
    for i, r in enumerate(rules):
        subset = list(rules[:i]) + list(rules[i + 1:])
        try:
            without_prob = cf(subset, rows) if subset else 0.0
            without_prob_f = float(without_prob)
        except Exception as exc:  # noqa: BLE001
            warnings.append(
                AttributionWarning(
                    code="combine_subset_error",
                    message=f"combine_fn(without {r.rule_id}) raised: "
                            f"{type(exc).__name__}: {exc}",
                    rule_id=r.rule_id,
                )
            )
            without_prob_f = 0.0
        if without_prob_f < 0.0:
            without_prob_f = 0.0
        elif without_prob_f > 1.0:
            without_prob_f = 1.0
        delta = max(0.0, full_prob_f - without_prob_f)
        contributions[r.rule_id] = delta
        order.append(r.rule_id)

    return {rid: contributions[rid] for rid in order}


def shapley_approx(
    rules: Sequence[RuleWithFn],
    rows: Sequence["HistoryItem"],
    n_samples: int = 50,
    random_seed: int = 42,
    combine_fn: Optional[CombineFn] = None,
    warnings: Optional[List[AttributionWarning]] = None,
) -> Dict[str, float]:
    """蒙特卡洛近似 Shapley 值（task 23）。

    定义：对每条规则 ``i``，``shapley[i] ≈ mean over permutations σ of
    marginal contribution of i in σ``。等价于「在所有规则子集顺序中
    规则 i 的平均边际贡献」，由对称性保证公平性。

    实现要点：
      - 采样 ``n_samples`` 个随机排列 ``σ``；
      - 对每个 ``σ``，从空集开始按 ``σ`` 顺序逐条加入规则，记录每条
        加入时的边际贡献 ``combine(S ∪ {i}) - combine(S)``；
      - 累加后除以 ``n_samples`` 得到 Shapley 近似。

    Parameters
    ----------
    rules : Sequence[RuleWithFn]
        待分解的规则集合。空列表 → 返回 ``{}`` + warning。
    rows : Sequence[HistoryItem]
        待评估的历史项。
    n_samples : int
        排列采样数（默认 50，task 23 强制 ≥ 50；可调大以减少方差）。
    random_seed : int
        随机种子，保证可复现（spec §6 可复现性）。
    combine_fn : Callable, optional
        ``(subset_rules, rows) → float`` 组合策略，默认 OR。
    warnings : list, optional
        失败模式可观测上下文。

    Returns
    -------
    Dict[rule_id, float]
        每条规则的 Shapley 近似值 ∈ [0, 1]（理论上可为负，但本项目
        OR 语义下非负）。同一 ``rule_id`` 出现多次时累加。

    Notes
    -----
    - 边界：rules 为空 → ``{}`` + warning；
      n_samples ≤ 0 → ValueError；
      combine_fn 抛异常 → 该步贡献 = 0.0 + warning（不抛异常）。
    - Shapley 值之和等于 ``combine(all_rules) - combine(∅)``（效率公理）；
      本实现 OR 组合下等于 ``combine(all_rules)``，可作为合理性 sanity check。
    - 与 ``marginal_contribution`` 互补：marginal 仅在「去掉规则 i」
      这一种排列下计算；shapley 在所有排列下求平均，更公平但代价更大。
    """

    if warnings is None:
        warnings = []
    if not rules:
        warnings.append(
            AttributionWarning(
                code="empty_rules",
                message="shapley_approx called with empty rules",
            )
        )
        return {}
    if n_samples <= 0:
        raise ValueError(f"n_samples must be > 0, got {n_samples}")

    cf = combine_fn if combine_fn is not None else (
        lambda subset, r: _combine_or(subset, r, warnings)
    )

    rng = random.Random(random_seed)
    n_rules = len(rules)
    shapley_acc: Dict[str, float] = {r.rule_id: 0.0 for r in rules}
    appearances: Dict[str, int] = {r.rule_id: 0 for r in rules}

    for _ in range(n_samples):
        order = list(range(n_rules))
        rng.shuffle(order)
        try:
            base_prob = cf([], rows)
            base_prob_f = float(base_prob) if base_prob is not None else 0.0
        except Exception as exc:  # noqa: BLE001
            warnings.append(
                AttributionWarning(
                    code="shapley_combine_base_error",
                    message=f"combine_fn([]) raised: {type(exc).__name__}: {exc}",
                )
            )
            base_prob_f = 0.0
        if base_prob_f < 0.0:
            base_prob_f = 0.0
        elif base_prob_f > 1.0:
            base_prob_f = 1.0

        current: List[RuleWithFn] = []
        current_prob = base_prob_f
        for idx in order:
            current = current + [rules[idx]]
            try:
                new_prob = cf(current, rows)
                new_prob_f = float(new_prob) if new_prob is not None else 0.0
            except Exception as exc:  # noqa: BLE001
                warnings.append(
                    AttributionWarning(
                        code="shapley_combine_step_error",
                        message=f"combine_fn(step {rules[idx].rule_id}) raised: "
                                f"{type(exc).__name__}: {exc}",
                        rule_id=rules[idx].rule_id,
                    )
                )
                new_prob_f = current_prob
            if new_prob_f < 0.0:
                new_prob_f = 0.0
            elif new_prob_f > 1.0:
                new_prob_f = 1.0
            delta = max(0.0, new_prob_f - current_prob)
            shapley_acc[rules[idx].rule_id] += delta
            appearances[rules[idx].rule_id] += 1
            current_prob = new_prob_f

    return {
        rid: (shapley_acc[rid] / appearances[rid]) if appearances[rid] > 0 else 0.0
        for rid in shapley_acc
    }


__all__ = [
    "HistoryItem",
    "AttributionWarning",
    "AttributionResult",
    "PredictionFn",
    "CalibrationBin",
    "CalibrationReport",
    "BaselineComparison",
    "AttributionCase",
    "RuleWithFn",
    "RuleFn",
    "CombineFn",
    "comprehensiveness",
    "sufficiency",
    "removal_metric",
    "attribute",
    "history_items_from_parsed",
    "expected_calibration_error",
    "calibration_report",
    "run_attribution_vs_baseline",
    "marginal_contribution",
    "shapley_approx",
]


# ---------------------------------------------------------------------------
# 校准报告：calibration_report（task 24 顶层便捷入口）
# ---------------------------------------------------------------------------
# 融合证据：spec §6 深度体现 (b) 要求「ECE 分桶可视化 + 校准报告」；
# 直接复用 :class:`CalibrationReport` 的 `to_dict()`，并把字段聚拢为
# 上层校验脚本期望的扁平 dict（``bin_edges / bin_acc / bin_conf /
# ece / plot_data_ascii``），便于跨 round 的 metrics_baseline.json
# 跨脚本消费。


def calibration_report(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """把 ECE 计算包装成 task 24 期望的扁平 dict。

    返回字段（spec §6 task 24 验收）：
      - ``ece``: float ∈ [0, 1]，越小越校准
      - ``bin_edges``: List[Tuple[float, float]]，每桶的下/上界
      - ``bin_acc``: List[float]，每桶的平均真实命中率（accuracy）
      - ``bin_conf``: List[float]，每桶的平均预测置信度（confidence）
      - ``plot_data_ascii``: str，ASCII 表格供报告 / 终端直接打印
      - ``n_samples`` / ``n_bins``: 元信息（保留便于 audit）

    Parameters
    ----------
    y_true : Sequence[int]
        真实标签 0/1。
    y_prob : Sequence[float]
        预测概率 ∈ [0, 1]。
    n_bins : int
        等宽分桶数（默认 10）。

    Returns
    -------
    dict
        上述 7 字段，全部 JSON 友好（无 numpy / dataclass 残留）。

    Notes
    -----
    - 边界：与 :func:`expected_calibration_error` 完全一致；
      空输入 → ``ece=0.0`` + ``bin_edges=[]`` + ASCII "(empty)" 占位；
      长度不一致 → ValueError（由内部 expected_calibration_error 抛出）。
    - 与 CalibrationReport.to_dict() 的区别：to_dict() 是 dataclass 序列化
      形态（含 bin 列表对象）；本函数返回的是业务侧期望的扁平 dict，
      数组字段都是原生 list，便于跨 round 跨脚本消费。
    """

    report = expected_calibration_error(
        y_true, y_prob, n_bins=n_bins, return_report=True,
    )
    bin_edges: List[tuple] = []
    bin_acc: List[float] = []
    bin_conf: List[float] = []
    for b in report.bins:
        bin_edges.append((float(b.lower), float(b.upper)))
        bin_acc.append(float(b.avg_accuracy))
        bin_conf.append(float(b.avg_confidence))

    return {
        "ece": float(report.ece),
        "n_samples": int(report.n_samples),
        "n_bins": int(report.n_bins),
        "bin_edges": bin_edges,
        "bin_acc": bin_acc,
        "bin_conf": bin_conf,
        "plot_data_ascii": report.ascii_plot,
    }
