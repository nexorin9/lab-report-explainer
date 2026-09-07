"""Report state machine for human-confirmed draft lifecycle.

仿 PyHealth chat-assistant/main.py TimedRotatingFileHandler 字段定义风格，
本模块只关心「草稿→待复核→已确认/已驳回」状态机；临床 / 业务系统的
最终确认必须由人工触发，不得自动跳级。

设计原则：
- 草稿态默认；只有人工 submit_for_review 才能进入 awaiting_review。
- awaiting_review 是唯一可被 confirm 或 reject 的来源态。
- reject 必填 reason（驳回原因将写入审计日志，供信息科/检验师复盘）。
- 禁止 draft → confirmed 跳级（spec §4「model_gateway 不可达时不静默
  推进业务状态」的状态层落地）。
- confirmed / rejected 可 reopen 回 draft；二次复核走同一管道。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class ReportState(str, Enum):
    """报告生命周期状态。"""

    DRAFT = "draft"
    AWAITING_REVIEW = "awaiting_review"
    CONFIRMED = "confirmed"
    REJECTED = "rejected"


class InvalidTransitionError(ValueError):
    """非法状态迁移（如跳级 / 缺少 reason / 重复进入同一态）。"""


# 合法迁移表：current_state -> {action -> next_state}
_ALLOWED_TRANSITIONS: dict[ReportState, dict[str, ReportState]] = {
    ReportState.DRAFT: {
        "submit_for_review": ReportState.AWAITING_REVIEW,
    },
    ReportState.AWAITING_REVIEW: {
        "confirm": ReportState.CONFIRMED,
        "reject": ReportState.REJECTED,
    },
    ReportState.CONFIRMED: {
        "reopen": ReportState.DRAFT,
    },
    ReportState.REJECTED: {
        "reopen": ReportState.DRAFT,
    },
}


@dataclass(frozen=True)
class TransitionResult:
    """状态迁移结果（含前后态与可选 reason）。"""

    previous: ReportState
    next: ReportState
    action: str
    reason: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "previous": self.previous.value,
            "next": self.next.value,
            "action": self.action,
            "reason": self.reason,
        }


def transition(
    current: ReportState,
    action: str,
    reason: Optional[str] = None,
) -> TransitionResult:
    """对当前状态执行指定动作；非法则抛 InvalidTransitionError。

    规则：
        - DRAFT + submit_for_review → AWAITING_REVIEW
        - AWAITING_REVIEW + confirm → CONFIRMED
        - AWAITING_REVIEW + reject (reason 必填) → REJECTED
        - CONFIRMED + reopen → DRAFT
        - REJECTED + reopen → DRAFT
        - 其它组合（任何跳级、任何未知 action、缺 reason）→ 抛异常

    Args:
        current: 当前状态。
        action: 动作字符串（submit_for_review / confirm / reject / reopen）。
        reason: 驳回原因（仅 reject 时必填；非 reject 时传值将被忽略）。

    Returns:
        TransitionResult（previous / next / action / reason）。

    Raises:
        InvalidTransitionError: 状态迁移非法。
    """
    allowed_for_current = _ALLOWED_TRANSITIONS.get(current, {})
    if action not in allowed_for_current:
        # 拼错误信息：当前态允许的全部 action + 跳级提示
        allowed_actions = sorted(allowed_for_current.keys())
        raise InvalidTransitionError(
            f"非法状态迁移: {current.value} + '{action}' "
            f"→ 不可达。{current.value} 仅接受 {allowed_actions}；"
            f"禁止跳级 / 重复进入同态 / 未知动作。"
        )

    next_state = allowed_for_current[action]

    # reject 必填 reason
    if action == "reject":
        if not reason or not reason.strip():
            raise InvalidTransitionError(
                "reject 必须填写 reason（驳回原因将写入审计）。"
            )
        cleaned_reason = reason.strip()
    else:
        # 非 reject：reason 不应被传入；如传入则忽略（不报错，避免调用方
        # 多余的状态判断）
        cleaned_reason = None

    return TransitionResult(
        previous=current,
        next=next_state,
        action=action,
        reason=cleaned_reason,
    )


def is_terminal(state: ReportState) -> bool:
    """是否为终态（confirmed / rejected）；当前实现两者都可 reopen 故均非终态。

    保留此函数供未来扩展（如冻结版本后转为终态）。
    """
    return False


__all__ = [
    "ReportState",
    "InvalidTransitionError",
    "TransitionResult",
    "transition",
    "is_terminal",
]
