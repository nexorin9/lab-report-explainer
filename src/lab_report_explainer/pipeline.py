"""Five-stage pipeline skeleton.

仿 PyHealth/pyhealth/trainer.py Trainer.train() 的阶段串联与
best-checkpoint 语义：把"解读 LIS 报告"拆为五个有序阶段，
每个阶段产出 dataclass，便于后续按阶段替换实现并独立验收。

阶段契约：
    1. DatasetArtifact      — io_utils + LIS 适配器读入的原始行表
    2. MappedArtifact       — field_mapper + code_map 标准化的字段表
    3. TaskResult           — rules_engine 命中的危急 / 异常 / 兜底列表
    4. MetricsArtifact      — attribution 度量（comprehensiveness 等）
    5. SimilarityArtifact   — similarity + kg 复合的相似病例检索结果
    6. ReportArtifact       — report 渲染 + model_gateway 综述草稿

首版为占位实现（mock dataclass），保证端到端可调用。
后续 task 在不动 run_pipeline 主路径的前提下，按阶段替换实现。
"""

from __future__ import annotations

import hashlib
import os
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Stage artifacts (dataclass 契约)
# ---------------------------------------------------------------------------


@dataclass
class DatasetArtifact:
    """阶段 1：原始数据集（io_utils 读入 + LIS 适配器绑定）。"""

    source_path: str
    detected_format: str
    row_count: int
    rows: List[Dict[str, Any]] = field(default_factory=list)
    binding_warnings: List[str] = field(default_factory=list)
    input_hash: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MappedArtifact:
    """阶段 2：标准化后的字段表（field_mapper + code_map 标准化）。"""

    field_map_loaded_from: str
    mapped_rows: List[Dict[str, Any]] = field(default_factory=list)
    unmapped_field_warnings: List[str] = field(default_factory=list)
    unit_normalized_count: int = 0
    code_resolved_count: int = 0
    code_unresolved_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TaskResult:
    """阶段 3：规则引擎命中结果（含危急 / 异常 / 兜底）。"""

    rule_version: str
    rule_hits: List[Dict[str, Any]] = field(default_factory=list)
    no_match_specimen_ids: List[str] = field(default_factory=list)
    rules_lint_warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MetricsArtifact:
    """阶段 4：归因度量（comprehensiveness / sufficiency / removal / ECE）。"""

    comprehensiveness: Dict[str, float] = field(default_factory=dict)
    sufficiency: Dict[str, float] = field(default_factory=dict)
    removal_flip_rate: Dict[str, float] = field(default_factory=dict)
    calibration_ece: float = 0.0
    baseline_comparison: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SimilarityArtifact:
    """阶段 5：相似病例检索结果（similarity + kg 复合）。"""

    query_specimen_id: str
    similar_cases: List[Dict[str, Any]] = field(default_factory=list)
    kg_filter_applied: bool = False
    kg_subgraph_ascii: str = ""
    data_sparse: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ReportArtifact:
    """阶段 6：最终报告（render_json / render_markdown + 处置综述草稿）。"""

    run_id: str
    report_json: Dict[str, Any] = field(default_factory=dict)
    report_markdown: str = ""
    summary_text: Optional[str] = None
    summary_status: str = "ok"  # ok | degraded
    summary_provider: Optional[str] = None
    summary_latency_ms: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineResult:
    """五阶段管道一次执行的最终产物。"""

    run_id: str
    started_at: float
    ended_at: float
    dataset: DatasetArtifact
    mapped: MappedArtifact
    task_result: TaskResult
    metrics: MetricsArtifact
    similarity: SimilarityArtifact
    report: ReportArtifact
    rule_version: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "rule_version": self.rule_version,
            "dataset": self.dataset.to_dict(),
            "mapped": self.mapped.to_dict(),
            "task_result": self.task_result.to_dict(),
            "metrics": self.metrics.to_dict(),
            "similarity": self.similarity.to_dict(),
            "report": self.report.to_dict(),
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _hash_file(path: str) -> str:
    """Stable input hash for audit."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return ""


def _detect_format_placeholder(path: str) -> str:
    """最简占位格式识别（task 17 用真正的魔数识别替换）。"""
    p = path.lower()
    if p.endswith(".csv"):
        return "csv"
    if p.endswith(".json"):
        return "json"
    if p.endswith(".xls"):
        return "xls"
    if p.endswith(".xlsx"):
        return "xlsx"
    return "unknown"


# ---------------------------------------------------------------------------
# Pipeline main
# ---------------------------------------------------------------------------


def run_pipeline(
    input_path: str,
    rule_version: str = "v4",
    run_id: Optional[str] = None,
) -> PipelineResult:
    """按五阶段串联执行；首版为占位（mock dataclass）。

    后续 task 在不动主路径的前提下按阶段替换实现：
      1. DatasetArtifact    ← io_utils + adapters/lis_file.py（task 3, 17）
      2. MappedArtifact     ← field_mapper + code_map（task 4, 16, 18）
      3. TaskResult         ← rules_engine（task 5, 6, 19, 20, 21）
      4. MetricsArtifact    ← attribution（task 7, 8, 22, 23, 24）
      5. SimilarityArtifact ← similarity + kg（task 9, 10, 25–29）
      6. ReportArtifact     ← report + model_gateway + state（task 11, 12, 14）

    Parameters
    ----------
    input_path:
        LIS 导出文件路径（CSV / JSON / XLS / XLSX）。
    rule_version:
        规则版本号（v3 / v4 …），用于重放与 diff 对照。
    run_id:
        可选外部指定；不传则按时间戳生成。

    Returns
    -------
    PipelineResult
        六阶段产物全集，序列化通过 ``to_dict()``。
    """
    started_at = time.time()
    rid = run_id or f"run-{uuid.uuid4().hex[:12]}-{int(started_at)}"

    # 阶段 1：DatasetArtifact —— 占位（task 3 接入真实 io_utils）
    detected = _detect_format_placeholder(input_path)
    input_hash = _hash_file(input_path) if os.path.exists(input_path) else ""
    row_count = 0
    if os.path.exists(input_path) and detected == "csv":
        # 占位：粗略行数嗅探（task 3 替换为真实解析）
        with open(input_path, "r", encoding="utf-8", errors="ignore") as f:
            row_count = max(0, sum(1 for _ in f) - 1)

    dataset = DatasetArtifact(
        source_path=input_path,
        detected_format=detected,
        row_count=row_count,
        rows=[],
        binding_warnings=[],
        input_hash=input_hash,
    )

    # 阶段 2：MappedArtifact —— 占位（task 4/16/18 接入 code_map + field_mapper）
    mapped = MappedArtifact(
        field_map_loaded_from="data/lis_field_map.yaml",
        mapped_rows=[],
        unmapped_field_warnings=[],
        unit_normalized_count=0,
        code_resolved_count=0,
        code_unresolved_count=0,
    )

    # 阶段 3：TaskResult —— 占位（task 5/6/19–21 接入 rules_engine）
    task_result = TaskResult(
        rule_version=rule_version,
        rule_hits=[],
        no_match_specimen_ids=[],
        rules_lint_warnings=[],
    )

    # 阶段 4：MetricsArtifact —— 占位（task 7/8/22–24 接入 attribution）
    metrics = MetricsArtifact()

    # 阶段 5：SimilarityArtifact —— 占位（task 9/10/25–29 接入 similarity + kg）
    similarity = SimilarityArtifact(
        query_specimen_id="",
        similar_cases=[],
        kg_filter_applied=False,
        kg_subgraph_ascii="",
        data_sparse=False,
    )

    # 阶段 6：ReportArtifact —— 占位（task 11/12/14 接入 report + model_gateway）
    report = ReportArtifact(
        run_id=rid,
        report_json={
            "run_id": rid,
            "input": input_path,
            "rule_version": rule_version,
            "stages": [
                "dataset",
                "mapped",
                "task_result",
                "metrics",
                "similarity",
                "report",
            ],
            "note": "首版占位实现，task 3 起按阶段替换。",
        },
        report_markdown=(
            f"# 解读草稿（占位 · run_id={rid}）\n\n"
            f"- 输入：`{input_path}`\n"
            f"- 规则版本：`{rule_version}`\n"
            f"- 阶段：dataset → mapped → task_result → metrics → similarity → report\n"
            f"- 后续 task 接入真实实现后填入异常项 / 证据 / 相似病例 / 处置综述。\n"
        ),
        summary_text=None,
        summary_status="degraded",
        summary_provider=None,
        summary_latency_ms=None,
    )

    ended_at = time.time()

    return PipelineResult(
        run_id=rid,
        started_at=started_at,
        ended_at=ended_at,
        dataset=dataset,
        mapped=mapped,
        task_result=task_result,
        metrics=metrics,
        similarity=similarity,
        report=report,
        rule_version=rule_version,
    )
