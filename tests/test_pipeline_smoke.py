"""Smoke test for the five-stage pipeline skeleton.

首版契约测试：保证 run_pipeline() 端到端可调用，6 阶段 dataclass
全部产出并可序列化。后续 task 按阶段替换实现时，本测试仍须通过。

task 15 扩展：
- test_golden_case_critical_k：K=6.4 → 命中 R-CRIT-K-001 + 证据行号 + 相似病例
- test_golden_case_replay_consistency：v3 vs v4 重放 diff
- test_golden_case_degraded：model_gateway 不可达 → summary_status=degraded
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from lab_report_explainer.pipeline import (  # noqa: E402
    DatasetArtifact,
    MappedArtifact,
    TaskResult,
    MetricsArtifact,
    SimilarityArtifact,
    ReportArtifact,
    PipelineResult,
    run_pipeline,
)
from lab_report_explainer.rules_engine import (  # noqa: E402
    evaluate_with_files,
    load_rules,
    load_unit_conversions,
)
from lab_report_explainer.code_map import load_loinc  # noqa: E402
from lab_report_explainer.io_utils import rows_to_list  # noqa: E402
from lab_report_explainer.similarity import (  # noqa: E402
    SpecimenHistory,
    find_similar,
    load_history_pool,
)
from lab_report_explainer.kg import KnowledgeGraph, filter_similar_by_kg, load_triples  # noqa: E402


PROJECT_ROOT = ROOT
DEFAULT_CODE_MAP = PROJECT_ROOT / "data" / "code_maps" / "loinc_zh.csv"
DEFAULT_CRITICAL = PROJECT_ROOT / "data" / "rules" / "critical.yaml"
DEFAULT_ABNORMAL = PROJECT_ROOT / "data" / "rules" / "abnormal.yaml"
DEFAULT_UNITS = PROJECT_ROOT / "data" / "rules" / "units.yaml"
DEFAULT_KG = PROJECT_ROOT / "data" / "kg" / "lab_kg.csv"
DEFAULT_HISTORY = PROJECT_ROOT / "samples" / "fixtures" / "history_pool.csv"


# ---------------------------------------------------------------------------
# 基础契约（task 2）
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_lis_csv(tmp_path: Path) -> Path:
    """最小占位 LIS 导出：仅供 pipeline 占位解析。"""
    p = tmp_path / "lis_export_smoke.csv"
    p.write_text(
        "encounter_id,patient_id,specimen_id,collect_time,report_time,items\n"
        "E001,P001,S001,2024-01-01T08:00,2024-01-01T10:00,\"{'K':5.0}\"\n"
        "E002,P002,S002,2024-01-01T08:05,2024-01-01T10:05,\"{'K':6.4}\"\n",
        encoding="utf-8",
    )
    return p


def test_run_pipeline_smoke(fake_lis_csv: Path) -> None:
    """端到端跑通 run_pipeline，断言六阶段 dataclass 全部产出。"""
    result = run_pipeline(str(fake_lis_csv), rule_version="v4")

    assert isinstance(result, PipelineResult)
    assert result.run_id
    assert result.rule_version == "v4"
    assert result.ended_at >= result.started_at

    assert isinstance(result.dataset, DatasetArtifact)
    assert result.dataset.source_path == str(fake_lis_csv)
    assert result.dataset.detected_format == "csv"
    assert result.dataset.row_count == 2
    assert isinstance(result.dataset.input_hash, str)

    assert isinstance(result.mapped, MappedArtifact)
    assert result.mapped.field_map_loaded_from

    assert isinstance(result.task_result, TaskResult)
    assert result.task_result.rule_version == "v4"

    assert isinstance(result.metrics, MetricsArtifact)
    assert isinstance(result.similarity, SimilarityArtifact)
    assert isinstance(result.report, ReportArtifact)
    assert result.report.run_id == result.run_id
    assert result.report.summary_status in {"ok", "degraded"}
    assert result.report.summary_status == "degraded"
    assert result.report.summary_text is None

    d = result.to_dict()
    assert d["run_id"] == result.run_id
    for stage in ("dataset", "mapped", "task_result", "metrics", "similarity", "report"):
        assert stage in d


def test_run_pipeline_smoke_with_explicit_run_id(fake_lis_csv: Path) -> None:
    result = run_pipeline(str(fake_lis_csv), rule_version="v3", run_id="run-fixed-001")
    assert result.run_id == "run-fixed-001"
    assert result.task_result.rule_version == "v3"
    assert result.report.run_id == "run-fixed-001"


def test_run_pipeline_smoke_missing_file() -> None:
    result = run_pipeline("/nonexistent/path/lis.csv", rule_version="v4")
    assert isinstance(result, PipelineResult)
    assert result.dataset.row_count == 0
    assert result.dataset.detected_format == "csv"
    assert result.dataset.input_hash == ""


def test_run_pipeline_smoke_json_format(tmp_path: Path) -> None:
    p = tmp_path / "lis_export_smoke.json"
    p.write_text("[]", encoding="utf-8")
    result = run_pipeline(str(p), rule_version="v4")
    assert result.dataset.detected_format == "json"


# ---------------------------------------------------------------------------
# task 15 · Golden Case A · 危急 K
# ---------------------------------------------------------------------------


@pytest.fixture
def real_lis_csv() -> Path:
    """samples/fixtures/lis_export.csv（含危急 K=6.4 等典型异常）。"""
    p = DEFAULT_HISTORY.parent / "lis_export.csv"
    if not p.exists():
        pytest.skip("samples/fixtures/lis_export.csv 不存在；先跑 sample-init")
    return p


@pytest.fixture
def real_history_csv() -> Path:
    if not DEFAULT_HISTORY.exists():
        pytest.skip("samples/fixtures/history_pool.csv 不存在；先跑 sample-init")
    return DEFAULT_HISTORY


def test_golden_case_critical_k(real_lis_csv: Path, real_history_csv: Path) -> None:
    """K=6.4 → 命中 R-CRIT-K-001 + 证据行号 + 相似病例 ≥ 1。"""
    rows, _ = rows_to_list(str(real_lis_csv))
    cm = load_loinc(str(DEFAULT_CODE_MAP))
    units = load_unit_conversions(str(DEFAULT_UNITS))

    hits, no_match = evaluate_with_files(
        rows,
        [str(DEFAULT_CRITICAL), str(DEFAULT_ABNORMAL)],
        code_map=cm,
        unit_conversions=units,
        target_units=None,
    )

    # A1：危急 K 必须命中
    k_hits = [h for h in hits if h.rule_id == "R-CRIT-K-001"]
    assert k_hits, f"R-CRIT-K-001 未命中；hits={[h.rule_id for h in hits]}"
    assert k_hits[0].specimen_id == "SP-2025-0001"
    # A2：证据行号必须回引到 LIS 文件中的真实行
    assert k_hits[0].evidence_line_no == 2, (
        f"evidence_line_no 应为 2（LIS 文件 SP-2025-0001 所在行），得到 {k_hits[0].evidence_line_no}"
    )
    # A3：matched_item_value 应为危急阈值之上的真实值
    assert k_hits[0].matched_item_value == pytest.approx(6.4)
    # A4：evidence_text 包含危急语义
    assert "危急阈值" in k_hits[0].evidence_text

    # A5：相似病例检索对危急 K 标本能找到至少 1 例历史相似（K 危急历史）
    pool = load_history_pool(str(real_history_csv))
    target_row = next(r for r in rows if r.get("specimen_id") == "SP-2025-0001")
    items = json.loads(target_row.get("items_json") or "{}")
    query = SpecimenHistory(
        specimen_id=target_row["specimen_id"],
        encounter_id=target_row.get("encounter_id") or "",
        patient_id=target_row.get("patient_id") or "",
        events=[{"time": target_row.get("collect_time") or "", "items": {k: float(v) for k, v in items.items() if isinstance(v, (int, float))}}],
    )
    cases, sparse = find_similar(query, pool, k=5, min_history_points=3)
    # 注：可能 sparse（pool 中无 K 列）；但若不 sparse，应至少 1 例
    if not sparse:
        assert len(cases) >= 1
        # Top-1 应包含 K（z_score 主导项）
        contributing = cases[0].contributing_items or []
        top_codes = [it.get("code") if hasattr(it, "get") else it[0] for it in contributing]
        assert "K" in top_codes, f"Top-1 相似病例应包含 K 主导项；contributing={top_codes}"


def test_golden_case_kg_filter_does_not_crash(real_lis_csv: Path, real_history_csv: Path) -> None:
    """KG 过滤对危急 K 标本不应 crash；过滤后保留数 ≤ 输入数。"""
    rows, _ = rows_to_list(str(real_lis_csv))
    cm = load_loinc(str(DEFAULT_CODE_MAP))
    units = load_unit_conversions(str(DEFAULT_UNITS))
    hits, _ = evaluate_with_files(
        rows,
        [str(DEFAULT_CRITICAL), str(DEFAULT_ABNORMAL)],
        code_map=cm,
        unit_conversions=units,
        target_units=None,
    )
    triples = load_triples(str(DEFAULT_KG))
    kg = KnowledgeGraph(triples)
    seed_codes = sorted({
        (h.matched_item_code or h.matched_item_name or "").strip()
        for h in hits
        if (h.matched_item_code or h.matched_item_name)
    })
    seed_codes = [s for s in seed_codes if s]

    pool = load_history_pool(str(real_history_csv))
    target_row = next(r for r in rows if r.get("specimen_id") == "SP-2025-0001")
    items = json.loads(target_row.get("items_json") or "{}")
    query = SpecimenHistory(
        specimen_id=target_row["specimen_id"],
        encounter_id=target_row.get("encounter_id") or "",
        patient_id=target_row.get("patient_id") or "",
        events=[{"time": target_row.get("collect_time") or "", "items": {k: float(v) for k, v in items.items() if isinstance(v, (int, float))}}],
    )
    cases, sparse = find_similar(query, pool, k=5, min_history_points=3)
    if sparse or not cases:
        pytest.skip("数据稀疏或无相似候选，跳过 KG 过滤断言")

    kept, removed, info = filter_similar_by_kg(cases, kg, seed_codes, k=2, min_overlap=1)
    assert len(kept) + len(removed) == len(cases)
    assert isinstance(info, dict)
    assert "subgraph_n_entities" in info
    assert "subgraph_n_triples" in info


# ---------------------------------------------------------------------------
# task 15 · Golden Case B · 重放一致性（v3 ↔ v4）
# ---------------------------------------------------------------------------


def test_golden_case_replay_consistency(real_lis_csv: Path) -> None:
    """v3 与 v4 重放必须产出 diff.json；v4 命中数 ≥ v3 命中数（v4 在 v3 基础上扩展）。"""
    from lab_report_explainer import cli as cli_mod

    out_dir = PROJECT_ROOT / "output" / "_replay_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    # v3 重放（通过 CliRunner 调起以避免 OptionInfo 问题）
    import typer.testing
    runner = typer.testing.CliRunner()
    res = runner.invoke(
        cli_mod.app,
        [
            "replay",
            "--input", str(real_lis_csv),
            "--rule-version", "v3",
            "--baseline", "v4",
            "--output-dir", str(out_dir),
            "--top-k", "5",
        ],
    )
    assert res.exit_code == 0, f"replay 失败: exit={res.exit_code}, output={res.output[-500:]}"
    diff_path = out_dir / "diff.json"
    assert diff_path.exists()
    diff = json.loads(diff_path.read_text(encoding="utf-8"))
    assert "count_a" in diff and "count_b" in diff and "delta" in diff
    assert "added" in diff and "removed" in diff and "kept" in diff
    # v4 命中数 ≥ v3 命中数（v4 是 v3 的扩展）
    assert diff["count_b"] >= diff["count_a"], (
        f"v4 命中数应 ≥ v3；v3={diff['count_a']}, v4={diff['count_b']}"
    )


# ---------------------------------------------------------------------------
# task 15 · Golden Case C · 模型不可达 → degraded
# ---------------------------------------------------------------------------


def test_golden_case_degraded() -> None:
    """model_gateway 不可达时 summary_status=degraded 且规则结果仍在。"""
    from lab_report_explainer import cli as cli_mod
    from lab_report_explainer.model_gateway import ModelGateway

    out_dir = PROJECT_ROOT / "output" / "_degraded_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 使用一个不可达的 base_url 强制 ModelGateway 失败
    gateway = ModelGateway(
        base_url="http://127.0.0.1:1",  # 几乎一定连接失败
        api_key="dummy",
        model="dummy",
        timeout=1,
    )
    rid = "degraded-test-run"
    report = cli_mod._run_explain(
        input_path=PROJECT_ROOT / "samples" / "fixtures" / "lis_export.csv",
        output_dir=out_dir,
        rule_version="v4",
        run_id=rid,
        history_pool_path=PROJECT_ROOT / "samples" / "fixtures" / "history_pool.csv",
        kg_triples_path=PROJECT_ROOT / "data" / "kg" / "lab_kg.csv",
        code_map_path=PROJECT_ROOT / "data" / "code_maps" / "loinc_zh.csv",
        rule_paths=[
            PROJECT_ROOT / "data" / "rules" / "critical.yaml",
            PROJECT_ROOT / "data" / "rules" / "abnormal.yaml",
        ],
        units_path=PROJECT_ROOT / "data" / "rules" / "units.yaml",
        model_gateway=gateway,
        dry_run=True,
        top_k=5,
    )

    # C1：summary_status 必须为 degraded
    assert report["summary"]["summary_status"] == "degraded"
    assert report["summary"]["summary_text"] is None
    # C2：规则结果仍在（危急 K 必须命中）
    rule_ids = [h["rule_id"] for h in report["rule_hits"]]
    assert "R-CRIT-K-001" in rule_ids, f"degraded 模式下规则结果应保留；命中={rule_ids}"
    # C3：state 必须为 draft（不可达时不静默推进）
    assert report["state"] == "draft"
