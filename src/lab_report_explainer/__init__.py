"""lab-report-explainer package.

检验报告解读助手系统：把 LIS 导出的检验报告按五阶段管道解析，
输出可解释草稿（异常项 + 证据行号 + 相似历史处置 + 处置综述）。

设计原则：
- 五阶段契约对齐 Trainer.train() 的阶段串联与 best-checkpoint 语义
  （仿 PyHealth/pyhealth/trainer.py），便于后续按阶段替换实现。
- 模型网关不可达时仅返回规则结果 + summary_status="degraded"，
  业务状态不静默推进。
- 所有阶段产出 dataclass 化，便于序列化与审计追溯。
"""

from lab_report_explainer.pipeline import (
    DatasetArtifact,
    MappedArtifact,
    TaskResult,
    MetricsArtifact,
    SimilarityArtifact,
    ReportArtifact,
    PipelineResult,
    run_pipeline,
)
from lab_report_explainer.code_map import (
    CodeEntry,
    CodeMap,
    UnitConversion as CodeUnitConversion,
    UnitInfo,
    find_by_name_zh,
    get_ancestors,
    get_ancestors_chain,
    load_loinc,
    load_unit_conversions,
    normalize_unit,
)
from lab_report_explainer.model_gateway import (
    BUILTIN_TEMPLATES,
    CallAudit,
    GatewayError,
    ModelGateway,
    PromptTemplate,
    call_with_template,
    get_template,
    list_templates,
    render_template,
    render_treatment_prompt,
    summarize_treatment,
)
from lab_report_explainer.state import (
    InvalidTransitionError,
    ReportState,
    TransitionResult,
    transition,
)
from lab_report_explainer.audit import (
    AuditManifest,
    AuditRecord,
    export_audit_pkg,
    filter_by_run_id,
    hash_input,
    read_audit_log,
    verify_audit_pkg,
    write_audit,
)
from lab_report_explainer.field_mapper import (
    ApplyResult,
    FieldMapping,
    ValueNormalizer,
    apply_mapping,
    handle_missing_required,
    load_field_map,
)

__version__ = "0.1.0"
__all__ = [
    "DatasetArtifact",
    "MappedArtifact",
    "TaskResult",
    "MetricsArtifact",
    "SimilarityArtifact",
    "ReportArtifact",
    "PipelineResult",
    "run_pipeline",
    "CodeMap",
    "CodeEntry",
    "UnitInfo",
    "CodeUnitConversion",
    "load_loinc",
    "find_by_name_zh",
    "get_ancestors",
    "get_ancestors_chain",
    "load_unit_conversions",
    "normalize_unit",
    "ModelGateway",
    "CallAudit",
    "GatewayError",
    "PromptTemplate",
    "BUILTIN_TEMPLATES",
    "list_templates",
    "get_template",
    "render_template",
    "call_with_template",
    "render_treatment_prompt",
    "summarize_treatment",
    "ReportState",
    "InvalidTransitionError",
    "TransitionResult",
    "transition",
    "AuditRecord",
    "AuditManifest",
    "hash_input",
    "write_audit",
    "read_audit_log",
    "filter_by_run_id",
    "export_audit_pkg",
    "verify_audit_pkg",
    "FieldMapping",
    "ValueNormalizer",
    "ApplyResult",
    "load_field_map",
    "apply_mapping",
    "handle_missing_required",
    "compare_metrics",
    "mmr_rerank",
    "find_similar_mmr",
    "explain_similarity",
]


# 相似检索（task 25/26/27 扩展）
from lab_report_explainer.similarity import (  # noqa: E402
    compare_metrics,
    explain_similarity,
    find_similar_mmr,
    mmr_rerank,
)
