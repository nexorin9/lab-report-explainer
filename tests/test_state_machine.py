"""State machine tests for report lifecycle (draft → awaiting_review → confirmed/rejected)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from lab_report_explainer.state import (  # noqa: E402
    InvalidTransitionError,
    ReportState,
    TransitionResult,
    transition,
)


# ---------------------------------------------------------------------------
# 合法迁移
# ---------------------------------------------------------------------------


def test_draft_to_awaiting_review() -> None:
    """draft + submit_for_review → awaiting_review。"""
    r = transition(ReportState.DRAFT, "submit_for_review")
    assert isinstance(r, TransitionResult)
    assert r.previous == ReportState.DRAFT
    assert r.next == ReportState.AWAITING_REVIEW
    assert r.action == "submit_for_review"
    assert r.reason is None


def test_awaiting_review_to_confirmed() -> None:
    """awaiting_review + confirm → confirmed（无 reason 必填）。"""
    r = transition(ReportState.AWAITING_REVIEW, "confirm")
    assert r.previous == ReportState.AWAITING_REVIEW
    assert r.next == ReportState.CONFIRMED
    assert r.reason is None


def test_awaiting_review_to_rejected_with_reason() -> None:
    """awaiting_review + reject（带 reason）→ rejected，reason 落 TransitionResult。"""
    r = transition(
        ReportState.AWAITING_REVIEW, "reject", reason="LIS 字段缺失，无法核对。"
    )
    assert r.previous == ReportState.AWAITING_REVIEW
    assert r.next == ReportState.REJECTED
    assert r.action == "reject"
    assert r.reason == "LIS 字段缺失，无法核对。"


def test_reject_reason_is_stripped() -> None:
    """reason 前后空白应被清理。"""
    r = transition(
        ReportState.AWAITING_REVIEW, "reject", reason="   校验数据缺失   "
    )
    assert r.reason == "校验数据缺失"


def test_confirmed_can_reopen_to_draft() -> None:
    """confirmed + reopen → draft（允许二次复核）。"""
    r = transition(ReportState.CONFIRMED, "reopen")
    assert r.previous == ReportState.CONFIRMED
    assert r.next == ReportState.DRAFT


def test_rejected_can_reopen_to_draft() -> None:
    """rejected + reopen → draft（驳回后允许重做）。"""
    r = transition(ReportState.REJECTED, "reopen")
    assert r.previous == ReportState.REJECTED
    assert r.next == ReportState.DRAFT


def test_transition_result_to_dict() -> None:
    """TransitionResult.to_dict() 应序列化所有字段。"""
    r = transition(
        ReportState.AWAITING_REVIEW, "reject", reason="测试"
    )
    d = r.to_dict()
    assert d == {
        "previous": "awaiting_review",
        "next": "rejected",
        "action": "reject",
        "reason": "测试",
    }


# ---------------------------------------------------------------------------
# 非法迁移
# ---------------------------------------------------------------------------


def test_draft_to_confirmed_is_forbidden() -> None:
    """禁止 draft → confirmed 跳级。"""
    with pytest.raises(InvalidTransitionError) as exc_info:
        transition(ReportState.DRAFT, "confirm")
    assert "draft" in str(exc_info.value)
    assert "confirm" in str(exc_info.value)


def test_draft_to_rejected_is_forbidden() -> None:
    """禁止 draft → rejected 跳级（必须先 submit_for_review）。"""
    with pytest.raises(InvalidTransitionError):
        transition(ReportState.DRAFT, "reject", reason="直接驳回")


def test_awaiting_review_submit_for_review_is_forbidden() -> None:
    """已 awaiting_review 不应再次 submit（避免重复进入）。"""
    with pytest.raises(InvalidTransitionError):
        transition(ReportState.AWAITING_REVIEW, "submit_for_review")


def test_confirmed_to_rejected_is_forbidden() -> None:
    """已 confirmed 不应直接 reject（必须先 reopen → draft）。"""
    with pytest.raises(InvalidTransitionError):
        transition(
            ReportState.CONFIRMED, "reject", reason="事后驳回"
        )


def test_unknown_action_is_forbidden() -> None:
    """未知 action 应抛 InvalidTransitionError。"""
    with pytest.raises(InvalidTransitionError):
        transition(ReportState.DRAFT, "totally_made_up_action")


# ---------------------------------------------------------------------------
# reason 必填校验
# ---------------------------------------------------------------------------


def test_reject_requires_reason() -> None:
    """reject 缺 reason → InvalidTransitionError。"""
    with pytest.raises(InvalidTransitionError) as exc_info:
        transition(ReportState.AWAITING_REVIEW, "reject")
    assert "reason" in str(exc_info.value)


def test_reject_with_empty_string_is_forbidden() -> None:
    """reject 传空字符串 reason → InvalidTransitionError。"""
    with pytest.raises(InvalidTransitionError):
        transition(ReportState.AWAITING_REVIEW, "reject", reason="")


def test_reject_with_whitespace_only_is_forbidden() -> None:
    """reject 传纯空白 reason → InvalidTransitionError（strip 后空）。"""
    with pytest.raises(InvalidTransitionError):
        transition(ReportState.AWAITING_REVIEW, "reject", reason="   \t\n  ")


def test_non_reject_with_reason_ignores_reason() -> None:
    """非 reject 时 reason 应被忽略（不报错，调用方无需做条件判断）。"""
    r = transition(ReportState.AWAITING_REVIEW, "confirm", reason="不应该保留")
    assert r.reason is None


# ---------------------------------------------------------------------------
# 全状态机走查（用合法 action 走完所有态）
# ---------------------------------------------------------------------------


def test_full_lifecycle_draft_to_confirmed() -> None:
    """完整生命周期：draft → awaiting_review → confirmed → draft。"""
    s = ReportState.DRAFT
    s = transition(s, "submit_for_review").next
    assert s == ReportState.AWAITING_REVIEW
    s = transition(s, "confirm").next
    assert s == ReportState.CONFIRMED
    s = transition(s, "reopen").next
    assert s == ReportState.DRAFT


def test_full_lifecycle_draft_to_rejected() -> None:
    """完整生命周期：draft → awaiting_review → rejected → draft。"""
    s = ReportState.DRAFT
    s = transition(s, "submit_for_review").next
    s = transition(s, "reject", reason="evidence 不充分").next
    assert s == ReportState.REJECTED
    s = transition(s, "reopen").next
    assert s == ReportState.DRAFT
