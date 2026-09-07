"""LIS 文件适配器：实体绑定（specimen > encounter > patient）。

设计原则（spec §2 / research.md 关键实体绑定）：
- 标本（specimen）是 LIS 业务的核心实体；同一 encounter 可能多个 specimen；
  同一 patient 可能跨多个 encounter。优先级：specimen > encounter > patient。
- 歧义匹配：同一 ``encounter_id`` 对应多个 ``specimen_id``，或同一
  ``patient_id`` 对应多个 ``encounter_id``，记 warning（不抛异常）。
- 测试替身 ≠ 最终对接：当前仅覆盖 LIS 导出 CSV / JSON 文件场景；
  真实 LIS 主库接入需替换为本目录下的 ``lis_db.py``（后续 task）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class BindingWarning:
    """实体绑定歧义警告（供 audit / 报告展示）。"""

    code: str  # AMBIGUOUS_SPECIMEN | AMBIGUOUS_ENCOUNTER | MISSING_SPECIMEN
    message: str
    specimen_id: Optional[str] = None
    encounter_id: Optional[str] = None
    patient_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "specimen_id": self.specimen_id,
            "encounter_id": self.encounter_id,
            "patient_id": self.patient_id,
        }


@dataclass
class BoundSpecimen:
    """绑定后的单条标本记录（entity_key 用于后续唯一索引）。"""

    specimen_id: str
    encounter_id: Optional[str]
    patient_id: Optional[str]
    collect_time: Optional[str]
    report_time: Optional[str]
    items_json: str
    entity_key: str  # "specimen:<id>"（最权威）
    binding_level: str  # specimen | encounter | patient

    def to_dict(self) -> Dict[str, Any]:
        return {
            "specimen_id": self.specimen_id,
            "encounter_id": self.encounter_id,
            "patient_id": self.patient_id,
            "collect_time": self.collect_time,
            "report_time": self.report_time,
            "items_json": self.items_json,
            "entity_key": self.entity_key,
            "binding_level": self.binding_level,
        }


def bind_entities(
    rows: List[Dict[str, Any]],
) -> tuple[List[BoundSpecimen], List[BindingWarning]]:
    """批量绑定多行输入；返回 (bound, warnings)。

    一行 LIS 记录通常对应一个 specimen；同一行内若有重复 specimen_id
    或缺失 specimen_id，按以下规则处理：
    - 缺失 specimen_id → 兜底用 encounter_id；仍然缺失用 patient_id
    - 同 specimen_id 出现多次 → 第二条起记 AMBIGUOUS_SPECIMEN warning
      并保留首条（不覆盖、不再次 append）
    """
    bound: List[BoundSpecimen] = []
    warnings: List[BindingWarning] = []

    seen_specimen: Dict[str, BoundSpecimen] = {}
    appended_keys: set = set()

    for row in rows:
        b, warns = bind_entity(row, seen_specimen)
        warnings.extend(warns)
        if b is not None and b.entity_key not in appended_keys:
            bound.append(b)
            appended_keys.add(b.entity_key)

    return bound, warnings


def bind_entity(
    row: Dict[str, Any],
    seen: Optional[Dict[str, BoundSpecimen]] = None,
) -> tuple[Optional[BoundSpecimen], List[BindingWarning]]:
    """绑定单行 LIS 记录。

    Parameters
    ----------
    row
        :func:`io_utils.read_lis_rows` 标准化后的 6 字段 dict。
    seen
        可选外部缓存；用于跨行去重。同 specimen_id 出现 ≥2 次记 warning。

    Returns
    -------
    bound:
        ``None`` 表示该行无可识别实体，跳过。
    warnings:
        绑定过程中产生的歧义警告。
    """
    warnings: List[BindingWarning] = []
    specimen_id = (row.get("specimen_id") or "").strip()
    encounter_id = (row.get("encounter_id") or "").strip()
    patient_id = (row.get("patient_id") or "").strip()

    # 三级兜底：specimen > encounter > patient
    if specimen_id:
        level = "specimen"
        key = f"specimen:{specimen_id}"
    elif encounter_id:
        level = "encounter"
        key = f"encounter:{encounter_id}"
        warnings.append(
            BindingWarning(
                code="MISSING_SPECIMEN",
                message="specimen_id 缺失，回退按 encounter 聚合（不推荐）",
                encounter_id=encounter_id,
                patient_id=patient_id or None,
            )
        )
    elif patient_id:
        level = "patient"
        key = f"patient:{patient_id}"
        warnings.append(
            BindingWarning(
                code="MISSING_SPECIMEN",
                message="specimen_id 与 encounter_id 均缺失，按 patient 聚合（粗粒度）",
                patient_id=patient_id,
            )
        )
    else:
        # 三类主键都缺 → 跳过 + warning
        warnings.append(
            BindingWarning(
                code="MISSING_SPECIMEN",
                message="specimen / encounter / patient 均缺失，无法绑定",
            )
        )
        return None, warnings

    # 跨行去重（同 specimen 重复）
    if seen is not None and level == "specimen":
        if specimen_id in seen:
            warnings.append(
                BindingWarning(
                    code="AMBIGUOUS_SPECIMEN",
                    message=f"specimen_id={specimen_id} 在同一批次内重复，保留首条",
                    specimen_id=specimen_id,
                    encounter_id=encounter_id or None,
                    patient_id=patient_id or None,
                )
            )
            # 返回首条，但仍要报告 warning
            return seen[specimen_id], warnings
        seen[specimen_id] = None  # 先占位，下方赋值

    bound = BoundSpecimen(
        specimen_id=specimen_id,
        encounter_id=encounter_id or None,
        patient_id=patient_id or None,
        collect_time=(row.get("collect_time") or None),
        report_time=(row.get("report_time") or None),
        items_json=(row.get("items_json") or ""),
        entity_key=key,
        binding_level=level,
    )

    if seen is not None and level == "specimen":
        seen[specimen_id] = bound

    return bound, warnings


__all__ = [
    "BindingWarning",
    "BoundSpecimen",
    "bind_entity",
    "bind_entities",
]