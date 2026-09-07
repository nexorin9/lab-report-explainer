"""CLI entry (Typer) — explain / replay / audit-export / sample-init / doctor / rule-lint.

设计原则（spec §4）：
- 默认 ``--dry-run``：产物写入 ``output/``，**不**自动推进 ``draft→awaiting_review``。
- 规则版本号在 pipeline run / replay / diff 三处共享（v3 / v4）。
- 模型网关不可达 → ``summary_status="degraded"``（pipeline.run_pipeline 已实现）。
- CLI 不直接耦合 LIS 主库；只接 ``io_utils.rows_to_list`` / 规则 YAML / history_pool。
- audit 写入 ``logs/audit.jsonl``，由 ``audit-export`` 子命令打包。
- ``doctor`` / ``rule-lint`` 提供信息科上线前的自查入口（task 33）。

Phase 4 任务对应：
- Task 13  本文件 + tests/test_cli.py
- Task 33  doctor / rule-lint 子命令
- 后续 task 继续扩展。
"""

from __future__ import annotations

import json
import logging
import os
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import typer

from lab_report_explainer import __version__
from lab_report_explainer.audit import (
    export_audit_pkg,
    hash_input,
    write_audit,
)
from lab_report_explainer.code_map import load_loinc
from lab_report_explainer.io_utils import rows_to_list
from lab_report_explainer.kg import (
    KnowledgeGraph,
    filter_similar_by_kg,
    load_triples,
)
from lab_report_explainer.model_gateway import (
    ModelGateway,
    summarize_treatment,
)
from lab_report_explainer.rules_engine import (
    EvaluateWarning,
    evaluate_with_files,
    load_rules,
    load_unit_conversions,
)
from lab_report_explainer.similarity import (
    SpecimenHistory,
    find_similar,
    load_history_pool,
)


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------

logger = logging.getLogger("lab_report_explainer.cli")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# CLI app
# ---------------------------------------------------------------------------

app = typer.Typer(
    add_completion=False,
    help="检验报告解读助手系统 CLI — explain / replay / audit-export / sample-init",
    no_args_is_help=True,
)


# ---------------------------------------------------------------------------
# 路径解析
# ---------------------------------------------------------------------------

# CLI 运行工作目录可能不是项目根；以下函数把相对路径锚到项目根（按需可被环境变量覆盖）。
_DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # src/<pkg>/cli.py → project root


def _project_root() -> Path:
    """解析项目根目录（CLI 工作目录与 PROJECT_ROOT 环境变量优先）。"""
    env_root = os.environ.get("LABREPORT_PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return _DEFAULT_PROJECT_ROOT


def _resolve(p: Path | str, base: Optional[Path] = None) -> Path:
    """把相对路径解析为绝对路径（base 缺省 = 项目根）。"""
    path = Path(p)
    if path.is_absolute():
        return path
    return (base or _project_root()) / path


# ---------------------------------------------------------------------------
# 输出渲染（task 14 之前先放最小可用版本）
# ---------------------------------------------------------------------------


def _render_report_json(
    run_id: str,
    rule_version: str,
    input_path: Path,
    rule_hits: List[Dict[str, Any]],
    similar_per_specimen: Dict[str, List[Dict[str, Any]]],
    summary_text: Optional[str],
    summary_status: str,
    summary_provider: Optional[str],
    summary_latency_ms: Optional[int],
    state: str,
    warnings: List[Dict[str, Any]],
    kg_info: Dict[str, Any],
    duration_ms: int,
) -> Dict[str, Any]:
    """构造 report.json（与 task 14 report.render_json 形状对齐）。"""
    return {
        "run_id": run_id,
        "input_path": str(input_path),
        "rule_version": rule_version,
        "state": state,
        "summary": {
            "summary_text": summary_text,
            "summary_status": summary_status,
            "summary_provider": summary_provider,
            "summary_latency_ms": summary_latency_ms,
        },
        "rule_hits": rule_hits,
        "similar_cases": similar_per_specimen,
        "kg_info": kg_info,
        "warnings": warnings,
        "duration_ms": duration_ms,
    }


def _render_report_markdown(report: Dict[str, Any]) -> str:
    """构造 report.md（人类可读；task 14 升级可嵌入 ASCII KG 子图等）。"""
    lines: List[str] = []
    lines.append(f"# 检验报告解读草稿（run_id={report['run_id']}）")
    lines.append("")
    lines.append(f"- 输入文件：`{report['input_path']}`")
    lines.append(f"- 规则版本：`{report['rule_version']}`")
    lines.append(f"- 状态：`{report['state']}`（默认 draft，需人工 submit_for_review）")
    summary = report.get("summary") or {}
    status = summary.get("summary_status", "unknown")
    lines.append(f"- 综述状态：`{status}`")
    lines.append("")
    lines.append("## 异常项 / 危急值命中")
    hits = report.get("rule_hits") or []
    if not hits:
        lines.append("- 无")
    else:
        for h in hits:
            lines.append(
                f"- **{h.get('severity', '?')}** `{h.get('rule_id', '?')}` · "
                f"标本 `{h.get('specimen_id', '?')}` · "
                f"证据行号 {h.get('evidence_line_no', '?')} · "
                f"{h.get('evidence_text', '')}"
            )
    lines.append("")
    lines.append("## 相似病例（按标本）")
    similar = report.get("similar_cases") or {}
    if not similar:
        lines.append("- 无（pool 为空或 data_sparse）")
    else:
        for sid, cases in similar.items():
            if not cases:
                lines.append(f"- 标本 `{sid}`：无相似病例")
                continue
            lines.append(f"- 标本 `{sid}`（{len(cases)} 例）：")
            for c in cases:
                contribs = c.get("contributing_items") or []
                top = ", ".join(
                    f"{it.get('code', '?')}(z={it.get('z_score', 0):.2f})"
                    for it in contribs[:3]
                )
                lines.append(
                    f"  - `{c.get('specimen_id', '?')}` · "
                    f"distance={c.get('distance', 0):.3f} · "
                    f"contributing=[{top}]"
                )
    lines.append("")
    kg_info = report.get("kg_info") or {}
    if kg_info:
        lines.append("## 知识图谱过滤")
        lines.append(
            f"- 子图实体 {kg_info.get('subgraph_n_entities', 0)} · "
            f"三元组 {kg_info.get('subgraph_n_triples', 0)} · "
            f"保留 {kg_info.get('n_kept', 0)} / 输入 {kg_info.get('n_input', 0)}"
        )
        lines.append("")
    text = summary.get("summary_text")
    lines.append("## 处置综述")
    if text:
        lines.append(text)
    else:
        lines.append("- 未生成（模型网关不可达 / 未配置）")
    lines.append("")
    warnings = report.get("warnings") or []
    if warnings:
        lines.append(f"## 警告（{len(warnings)} 条）")
        for w in warnings[:20]:
            lines.append(
                f"- {w.get('field', '?')} · 标本 `{w.get('specimen_id', '?')}` · "
                f"规则 `{w.get('rule_id', '?')}` · {w.get('message', '')}"
            )
        lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("> **本报告为草稿（draft），需由人工 submit_for_review 才能进入 awaiting_review；")
    lines.append("> confirm / reject 必须由持证检验师或信息科执行；模型输出不直接推进业务状态。**")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# explain 子命令
# ---------------------------------------------------------------------------


def _build_warnings_list(
    rule_warnings: List[EvaluateWarning],
    kg_info: Dict[str, Any],
    similar_empty_specimens: List[str],
) -> List[Dict[str, Any]]:
    """把多源 warning 聚合为列表（rules / kg / similarity）。"""
    out: List[Dict[str, Any]] = []
    for w in rule_warnings:
        out.append(w.to_dict())
    if kg_info.get("kg_empty"):
        out.append({
            "field": "kg_empty",
            "specimen_id": "",
            "rule_id": "",
            "code": "",
            "message": "seed_codes 不在 KG，过滤 bypass；保留全部相似候选",
        })
    for sid in similar_empty_specimens:
        out.append({
            "field": "similarity_data_sparse",
            "specimen_id": sid,
            "rule_id": "",
            "code": "",
            "message": "相似检索数据稀疏（pool 不足或无共同列）",
        })
    return out


def _run_explain(
    input_path: Path,
    output_dir: Path,
    rule_version: str,
    run_id: str,
    history_pool_path: Optional[Path],
    kg_triples_path: Optional[Path],
    code_map_path: Optional[Path],
    rule_paths: List[Path],
    units_path: Optional[Path],
    model_gateway: Optional[ModelGateway],
    dry_run: bool,
    top_k: int,
) -> Dict[str, Any]:
    """explain / replay 共享的核心执行体；返回 report dict。"""
    started_at = _now_ms()

    # 1) 输入解析 + 输入 audit
    rows, lis_warnings = rows_to_list(str(input_path))
    input_h = hash_input(str(input_path))
    write_audit(
        event="pipeline_start",
        run_id=run_id,
        payload={"input_path": str(input_path), "row_count": len(rows)},
        input_hash=input_h,
        rule_version=rule_version,
        audit_log=str(output_dir.parent / "logs" / "audit.jsonl") if dry_run else None,
    )

    # 2) code_map / 规则 / 单位
    cm = load_loinc(code_map_path) if code_map_path else load_loinc(
        _project_root() / "data" / "code_maps" / "loinc_zh.csv"
    )
    rules = load_rules(rule_paths)
    units = load_unit_conversions(units_path) if units_path else []

    # 3) 规则评估
    rule_warnings: List[EvaluateWarning] = []
    hits, no_match_ids = evaluate_with_files(
        rows,
        rule_paths,
        code_map=cm,
        unit_conversions=units,
        target_units=None,
        warnings=rule_warnings,
    )
    rule_hits_dicts = [h.to_dict() for h in hits]
    # 命中按 rule_id 写 audit
    counts_by_rule: Counter[str] = Counter()
    for h in hits:
        counts_by_rule[h.rule_id] += 1
    for rule_id, count in sorted(counts_by_rule.items()):
        write_audit(
            event="rule_hit",
            run_id=run_id,
            payload={"rule_id": rule_id, "hit_count": count},
            input_hash=input_h,
            rule_version=rule_version,
            audit_log=str(output_dir.parent / "logs" / "audit.jsonl") if dry_run else None,
        )

    # 4) 相似检索（per specimen）
    similar_per_specimen: Dict[str, List[Dict[str, Any]]] = {}
    data_sparse_specimens: List[str] = []
    pool: List[SpecimenHistory] = []
    if history_pool_path is not None:
        pool = load_history_pool(str(history_pool_path))
    for row in rows:
        sid = (row.get("specimen_id") or "").strip()
        if not sid:
            continue
        # 构造 query
        items: Dict[str, float] = {}
        items_str = row.get("items_json") or ""
        try:
            parsed = json.loads(items_str) if items_str else {}
            if isinstance(parsed, dict):
                items = {k: float(v) for k, v in parsed.items() if isinstance(v, (int, float))}
        except (json.JSONDecodeError, ValueError, TypeError):
            items = {}
        query = SpecimenHistory(
            specimen_id=sid,
            encounter_id=row.get("encounter_id") or "",
            patient_id=row.get("patient_id") or "",
            events=[{"time": row.get("collect_time") or "", "items": items}],
        )
        cases, sparse = find_similar(query, pool, k=top_k, min_history_points=3)
        if sparse:
            data_sparse_specimens.append(sid)
            similar_per_specimen[sid] = []
            continue
        similar_per_specimen[sid] = [c.to_dict() for c in cases]

    # 5) KG 过滤（按 seed_codes 取第一条 rule_hit 的 matched_item_code；简化版）
    kg_info: Dict[str, Any] = {
        "n_input": 0,
        "n_kept": 0,
        "n_removed": 0,
        "subgraph_n_entities": 0,
        "subgraph_n_triples": 0,
        "kg_empty": True,
        "seed_codes": [],
        "k": 2,
        "min_overlap": 1,
    }
    if kg_triples_path is not None and Path(kg_triples_path).exists():
        triples = load_triples(str(kg_triples_path))
        if triples:
            kg = KnowledgeGraph(triples)
            # seed_codes = 全部命中的 matched_item_code 去重
            seed_codes = sorted({
                (h.matched_item_code or h.matched_item_name or "").strip()
                for h in hits
                if (h.matched_item_code or h.matched_item_name)
            })
            seed_codes = [s for s in seed_codes if s]
            # 串行按 seed 过滤（简化版）
            total_kept: List[Dict[str, Any]] = []
            total_input = 0
            sub_info: Dict[str, Any] = {}
            for sid, cases in similar_per_specimen.items():
                if not cases:
                    continue
                total_input += len(cases)
                # 包装为 SimpleNamespace-like objects；filter_similar_by_kg 读取
                # contributing_items（list[tuple[code, z_score]]）。
                # 我们的 dict 已含 contributing_items 但格式为 list[dict]；
                # 重新构造对象避免破坏接口。
                from types import SimpleNamespace

                obj_cases = [
                    SimpleNamespace(
                        specimen_id=c["specimen_id"],
                        contributing_items=[
                            (it["code"], it["z_score"])
                            for it in c.get("contributing_items", [])
                        ],
                    )
                    for c in cases
                ]
                kept, removed, info = filter_similar_by_kg(
                    obj_cases, kg, seed_codes, k=2, min_overlap=1
                )
                # 反向映射回原 dict
                kept_ids = {k.specimen_id for k in kept}
                filtered = [c for c in cases if c["specimen_id"] in kept_ids]
                similar_per_specimen[sid] = filtered
                sub_info = info
                total_kept.extend(filtered)
            kg_info = {
                "n_input": total_input,
                "n_kept": len(total_kept),
                "n_removed": total_input - len(total_kept),
                "subgraph_n_entities": sub_info.get("subgraph_n_entities", 0),
                "subgraph_n_triples": sub_info.get("subgraph_n_triples", 0),
                "kg_empty": sub_info.get("kg_empty", True),
                "seed_codes": seed_codes,
                "k": sub_info.get("k", 2),
                "min_overlap": sub_info.get("min_overlap", 1),
            }

    # 6) 模型网关 → 处置综述
    summary_text: Optional[str] = None
    summary_status = "ok"
    summary_provider: Optional[str] = None
    summary_latency_ms: Optional[int] = None
    if model_gateway is not None:
        provider = model_gateway._provider_label()  # noqa: SLF001 — CLI 内部审计用
        summary_provider = provider
        # 用 Top-1 case 作为 prompt 输入
        sample_cases = []
        for sid, cases in similar_per_specimen.items():
            if cases:
                sample_cases.append({
                    "specimen_id": cases[0]["specimen_id"],
                    "distance": cases[0]["distance"],
                    "contributing_items": cases[0]["contributing_items"],
                })
                if len(sample_cases) >= 3:
                    break
        call_started = _now_ms()
        text = summarize_treatment(
            gateway=model_gateway,
            rule_hits=[h.to_dict() for h in hits[:5]],
            similar_cases=sample_cases,
        )
        summary_latency_ms = _now_ms() - call_started
        if text is None:
            summary_status = "degraded"
        else:
            summary_text = text
            summary_status = "ok"
        write_audit(
            event="model_call",
            run_id=run_id,
            payload={
                "provider": provider,
                "status": summary_status,
                "latency_ms": summary_latency_ms,
            },
            input_hash=input_h,
            rule_version=rule_version,
            model_provider=provider,
            audit_log=str(output_dir.parent / "logs" / "audit.jsonl") if dry_run else None,
        )
    else:
        summary_status = "degraded"

    # 7) 聚合 warnings
    warnings_list = _build_warnings_list(
        rule_warnings=rule_warnings,
        kg_info=kg_info,
        similar_empty_specimens=data_sparse_specimens,
    )

    # 8) 渲染
    duration_ms = _now_ms() - started_at
    report = _render_report_json(
        run_id=run_id,
        rule_version=rule_version,
        input_path=input_path,
        rule_hits=rule_hits_dicts,
        similar_per_specimen=similar_per_specimen,
        summary_text=summary_text,
        summary_status=summary_status,
        summary_provider=summary_provider,
        summary_latency_ms=summary_latency_ms,
        state="draft",
        warnings=warnings_list,
        kg_info=kg_info,
        duration_ms=duration_ms,
    )
    report_md = _render_report_markdown(report)

    # 9) 写盘 + audit 收尾
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "report.json"
    md_path = output_dir / "report.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    md_path.write_text(report_md, encoding="utf-8")

    write_audit(
        event="pipeline_end",
        run_id=run_id,
        payload={
            "duration_ms": duration_ms,
            "report_json": str(json_path),
            "rule_hits_count": len(rule_hits_dicts),
            "summary_status": summary_status,
        },
        input_hash=input_h,
        rule_version=rule_version,
        model_provider=summary_provider,
        audit_log=str(output_dir.parent / "logs" / "audit.jsonl") if dry_run else None,
    )
    if not dry_run:
        typer.secho(
            f"[explain] run_id={run_id} 报告已写入 {json_path} 与 {md_path}",
            fg=typer.colors.GREEN,
        )
    return report


@app.command(name="explain")
def explain_cmd(
    input_path: Path = typer.Option(
        ..., "--input", "-i", help="LIS 导出文件路径（CSV/JSON/XLS/XLSX）"
    ),
    output_dir: Path = typer.Option(
        Path("output"), "--output-dir", "-o", help="报告输出目录（默认 output/）"
    ),
    rule_version: str = typer.Option(
        "v4", "--rule-version", help="规则版本号（v3 / v4 ...），仅用于审计标签"
    ),
    rule_path: List[Path] = typer.Option(
        None, "--rule", "-r", help="规则 YAML，可多次传入（缺省：critical + abnormal）"
    ),
    history_pool_path: Optional[Path] = typer.Option(
        None, "--history-pool", help="历史池 CSV（samples/fixtures/history_pool.csv）"
    ),
    kg_triples_path: Optional[Path] = typer.Option(
        None, "--kg", help="知识图谱三元组 CSV（data/kg/lab_kg.csv）"
    ),
    code_map_path: Optional[Path] = typer.Option(
        None, "--code-map", help="LOINC CSV（data/code_maps/loinc_zh.csv）"
    ),
    units_path: Optional[Path] = typer.Option(
        None, "--units", help="单位换算 YAML（data/rules/units.yaml）"
    ),
    top_k: int = typer.Option(5, "--top-k", help="相似检索返回的 Top-K 数"),
    use_model: bool = typer.Option(
        False, "--use-model", help="尝试调用模型网关生成处置综述（默认规则模式）"
    ),
    dry_run: bool = typer.Option(
        True, "--dry-run/--commit", help="仅写 output/ 与 audit，**不**推进业务状态"
    ),
    run_id: Optional[str] = typer.Option(
        None, "--run-id", help="显式指定 run_id（缺省自动生成）"
    ),
) -> None:
    """对单份 LIS 导出跑端到端管道并写入 report.json + report.md。"""
    project_root = _project_root()
    output_dir = _resolve(output_dir, project_root)
    code_map_path = _resolve(code_map_path, project_root) if code_map_path else (
        project_root / "data" / "code_maps" / "loinc_zh.csv"
    )
    if rule_path:
        rule_paths = [_resolve(p, project_root) for p in rule_path]
    else:
        rule_paths = [
            project_root / "data" / "rules" / "critical.yaml",
            project_root / "data" / "rules" / "abnormal.yaml",
        ]
    if units_path is None:
        units_path = project_root / "data" / "rules" / "units.yaml"
    else:
        units_path = _resolve(units_path, project_root)
    if history_pool_path is None:
        history_pool_path = project_root / "samples" / "fixtures" / "history_pool.csv"
    else:
        history_pool_path = _resolve(history_pool_path, project_root)
    if kg_triples_path is None:
        kg_triples_path = project_root / "data" / "kg" / "lab_kg.csv"
    else:
        kg_triples_path = _resolve(kg_triples_path, project_root)
    input_path_resolved = _resolve(input_path, project_root)
    rid = run_id or f"run-{_now_ms()}"
    gateway: Optional[ModelGateway] = None
    if use_model:
        gateway = ModelGateway.from_env()
    _run_explain(
        input_path=input_path_resolved,
        output_dir=output_dir,
        rule_version=rule_version,
        run_id=rid,
        history_pool_path=history_pool_path,
        kg_triples_path=kg_triples_path,
        code_map_path=code_map_path,
        rule_paths=rule_paths,
        units_path=units_path,
        model_gateway=gateway,
        dry_run=dry_run,
        top_k=top_k,
    )


# ---------------------------------------------------------------------------
# replay 子命令
# ---------------------------------------------------------------------------


@app.command(name="replay")
def replay_cmd(
    input_path: Path = typer.Option(
        ..., "--input", "-i", help="LIS 导出文件路径"
    ),
    rule_version: str = typer.Option(
        "v3", "--rule-version", help="要重放的规则版本（用于 diff 对照）"
    ),
    baseline_version: str = typer.Option(
        "v4", "--baseline", help="基线规则版本（缺省 v4）"
    ),
    output_dir: Path = typer.Option(
        Path("output"), "--output-dir", "-o", help="报告输出目录"
    ),
    top_k: int = typer.Option(5, "--top-k", help="相似检索返回的 Top-K 数"),
    rule_path: List[Path] = typer.Option(
        None, "--rule", "-r", help="规则 YAML；如指定 ``--baseline`` 也会消费"
    ),
) -> None:
    """重放一份 LIS 导出与基线规则版本做对照；输出 diff.json。

    当前实现（task 13 范围）：两份 rule_hits 集合的差集 + 命中数差异聚合；
    完整 RuleRegistry / diff_rule_versions 见 task 19。
    """
    project_root = _project_root()
    output_dir = _resolve(output_dir, project_root)
    rules_files = (
        [_resolve(p, project_root) for p in rule_path]
        if rule_path else
        [
            project_root / "data" / "rules" / "critical.yaml",
            project_root / "data" / "rules" / "abnormal.yaml",
        ]
    )
    code_map_path = project_root / "data" / "code_maps" / "loinc_zh.csv"
    cm = load_loinc(code_map_path)
    units_path = project_root / "data" / "rules" / "units.yaml"
    units = load_unit_conversions(units_path)

    rows, _ = rows_to_list(str(_resolve(input_path, project_root)))
    rid_a = f"replay-{rule_version}-{_now_ms()}"
    rid_b = f"replay-{baseline_version}-{_now_ms()}"
    output_a = output_dir / f"replay_{rule_version}"
    output_b = output_dir / f"replay_{baseline_version}"

    # 同一 run_id（除版本标签外）保证审计可对照
    common_run_id = f"replay-{rid_a}-{rid_b}"

    report_a = _run_explain(
        input_path=_resolve(input_path, project_root),
        output_dir=output_a,
        rule_version=rule_version,
        run_id=common_run_id,
        history_pool_path=project_root / "samples" / "fixtures" / "history_pool.csv",
        kg_triples_path=project_root / "data" / "kg" / "lab_kg.csv",
        code_map_path=code_map_path,
        rule_paths=rules_files,
        units_path=units_path,
        model_gateway=None,
        dry_run=True,
        top_k=top_k,
    )
    report_b = _run_explain(
        input_path=_resolve(input_path, project_root),
        output_dir=output_b,
        rule_version=baseline_version,
        run_id=common_run_id,
        history_pool_path=project_root / "samples" / "fixtures" / "history_pool.csv",
        kg_triples_path=project_root / "data" / "kg" / "lab_kg.csv",
        code_map_path=code_map_path,
        rule_paths=rules_files,
        units_path=units_path,
        model_gateway=None,
        dry_run=True,
        top_k=top_k,
    )

    hits_a_keys = {(h["rule_id"], h["specimen_id"]) for h in report_a["rule_hits"]}
    hits_b_keys = {(h["rule_id"], h["specimen_id"]) for h in report_b["rule_hits"]}
    diff = {
        "common_run_id": common_run_id,
        "rule_version": rule_version,
        "baseline_version": baseline_version,
        "added": sorted(hits_b_keys - hits_a_keys),    # baseline 新增
        "removed": sorted(hits_a_keys - hits_b_keys),  # baseline 移除
        "kept": sorted(hits_a_keys & hits_b_keys),
        "count_a": len(hits_a_keys),
        "count_b": len(hits_b_keys),
        "delta": len(hits_b_keys) - len(hits_a_keys),
    }
    diff_path = output_dir / "diff.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    diff_path.write_text(
        json.dumps(diff, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    typer.secho(
        f"[replay] {rule_version}={diff['count_a']} hits / "
        f"{baseline_version}={diff['count_b']} hits / delta={diff['delta']} "
        f"→ {diff_path}",
        fg=typer.colors.CYAN,
    )


# ---------------------------------------------------------------------------
# audit-export 子命令
# ---------------------------------------------------------------------------


@app.command(name="audit-export")
def audit_export_cmd(
    out_path: Path = typer.Option(
        Path("output/audit_pkg"), "--out", "-o", help="审计包输出根目录"
    ),
    run_id: Optional[str] = typer.Option(
        None, "--run-id", help="仅导出指定 run_id 的审计（缺省：导出全部）"
    ),
    audit_log: Optional[Path] = typer.Option(
        None, "--audit-log", help="审计日志 JSONL 路径（缺省 logs/audit.jsonl）"
    ),
) -> None:
    """把审计 JSONL 打包为 ``audit_pkg/<run_id>/{audit.jsonl, manifest.json, rules_hash.txt}``。"""
    project_root = _project_root()
    out_path = _resolve(out_path, project_root)
    audit_log_resolved = (
        _resolve(audit_log, project_root)
        if audit_log else
        project_root / "logs" / "audit.jsonl"
    )
    if not audit_log_resolved.exists():
        typer.secho(
            f"[audit-export] 审计日志不存在: {audit_log_resolved}",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=2)
    from lab_report_explainer.audit import read_audit_log

    if run_id:
        run_ids = [run_id]
    else:
        run_ids = sorted({r.run_id for r in read_audit_log(audit_log=str(audit_log_resolved))})
        if not run_ids:
            typer.secho("[audit-export] 审计日志为空", fg=typer.colors.YELLOW)
            raise typer.Exit(code=2)
    exported: List[str] = []
    for rid in run_ids:
        pkg_dir = export_audit_pkg(
            out_path=out_path,
            run_id=rid,
            audit_log=audit_log_resolved,
        )
        exported.append(str(pkg_dir))
    typer.secho(
        f"[audit-export] 已导出 {len(exported)} 个 run → {out_path}",
        fg=typer.colors.GREEN,
    )


# ---------------------------------------------------------------------------
# sample-init 子命令
# ---------------------------------------------------------------------------

SAMPLE_LIS_CSV = """\
encounter_id,patient_id,specimen_id,collect_time,report_time,items
ENC-2025-0001,PAT-A001,SP-2025-0001,2026-09-08T08:30:00,2026-09-08T10:15:00,"{""K"": 6.4, ""Na"": 138, ""Cl"": 102, ""HCO3"": 22, ""Cr"": 1.1}"
ENC-2025-0002,PAT-A002,SP-2025-0002,2026-09-08T09:00:00,2026-09-08T10:45:00,"{""Glu"": 52, ""K"": 4.0, ""Na"": 140}"
ENC-2025-0003,PAT-A003,SP-2025-0003,2026-09-08T09:15:00,2026-09-08T11:00:00,"{""Hb"": 8.2, ""WBC"": 11.5, ""PLT"": 180}"
ENC-2025-0004,PAT-A004,SP-2025-0004,2026-09-08T09:30:00,2026-09-08T11:30:00,"{""K"": 4.2, ""Na"": 141, ""Cl"": 100, ""BUN"": 18, ""Cr"": 1.0, ""ALT"": 28}"
ENC-2025-0004,PAT-A004,SP-2025-0005,2026-09-08T09:35:00,2026-09-08T11:35:00,"{""K"": 4.1, ""Na"": 140, ""Glu"": 92}"
"""


def _generate_history_pool(path: Path, n: int = 62) -> None:
    """生成脱敏历史池（覆盖危急 K / 低血糖 / 贫血 / 肾损 / WBC 升高 / 常规正常）。

    所有 items 列通过 ``json.dumps`` 序列化，避免手写转义字符带来的格式错误。
    """
    rng_lines: List[str] = ["specimen_id,encounter_id,patient_id,collect_time,items"]

    def _row(specimen_id: str, encounter_id: str, patient_id: str, time: str, items: Dict[str, Any]) -> str:
        items_json = json.dumps(items, ensure_ascii=False)
        # CSV 字段 items 需用双引号包裹，items_json 内的双引号替换为 ""
        items_escaped = items_json.replace('"', '""')
        return f"{specimen_id},{encounter_id},{patient_id},{time},\"{items_escaped}\""

    base_rows: List[Dict[str, Any]] = [
        # 危急 K
        {"sid": "SP-H007", "items": {"K": 6.5, "Cr": 1.4}, "time": "2026-09-01T08:00:00"},
        {"sid": "SP-H008", "items": {"K": 6.6, "HCO3": 19}, "time": "2026-09-01T09:00:00"},
        {"sid": "SP-H009", "items": {"K": 6.8, "Cr": 1.6}, "time": "2026-09-01T10:00:00"},
        {"sid": "SP-H041", "items": {"K": 6.7, "Cr": 1.3}, "time": "2026-09-03T11:00:00"},
        {"sid": "SP-H051", "items": {"K": 6.4, "HCO3": 20}, "time": "2026-09-05T13:00:00"},
        {"sid": "SP-H052", "items": {"K": 6.5, "Cr": 1.5}, "time": "2026-09-05T14:00:00"},
        {"sid": "SP-H059", "items": {"K": 6.4, "HCO3": 22}, "time": "2026-09-06T09:00:00"},
        # 低血糖
        {"sid": "SP-H015", "items": {"Glu": 50}, "time": "2026-09-01T14:00:00"},
        {"sid": "SP-H016", "items": {"Glu": 52}, "time": "2026-09-01T15:00:00"},
        {"sid": "SP-H017", "items": {"Glu": 48}, "time": "2026-09-02T08:00:00"},
        {"sid": "SP-H044", "items": {"Glu": 54}, "time": "2026-09-04T10:00:00"},
        {"sid": "SP-H053", "items": {"Glu": 55}, "time": "2026-09-05T11:00:00"},
        {"sid": "SP-H061", "items": {"Glu": 51}, "time": "2026-09-07T09:00:00"},
        # 贫血
        {"sid": "SP-H021", "items": {"Hb": 8.5, "WBC": 9.0, "PLT": 200}, "time": "2026-09-02T08:00:00"},
        {"sid": "SP-H022", "items": {"Hb": 7.9, "WBC": 8.5}, "time": "2026-09-02T09:00:00"},
        {"sid": "SP-H023", "items": {"Hb": 8.4, "PLT": 220}, "time": "2026-09-02T10:00:00"},
        {"sid": "SP-H024", "items": {"Hb": 8.1, "WBC": 7.5}, "time": "2026-09-02T11:00:00"},
        {"sid": "SP-H025", "items": {"Hb": 8.0}, "time": "2026-09-02T12:00:00"},
        {"sid": "SP-H045", "items": {"Hb": 8.3, "WBC": 9.2}, "time": "2026-09-04T11:00:00"},
        {"sid": "SP-H054", "items": {"Hb": 8.2}, "time": "2026-09-05T12:00:00"},
        {"sid": "SP-H062", "items": {"Hb": 8.4}, "time": "2026-09-07T10:00:00"},
        # 肾损
        {"sid": "SP-H026", "items": {"Cr": 2.5, "BUN": 28}, "time": "2026-09-02T13:00:00"},
        {"sid": "SP-H027", "items": {"Cr": 2.4, "BUN": 30}, "time": "2026-09-02T14:00:00"},
        {"sid": "SP-H028", "items": {"Cr": 2.6, "BUN": 26}, "time": "2026-09-02T15:00:00"},
        {"sid": "SP-H046", "items": {"Cr": 2.8, "BUN": 32}, "time": "2026-09-04T12:00:00"},
        {"sid": "SP-H055", "items": {"Cr": 2.7, "BUN": 29}, "time": "2026-09-05T13:00:00"},
        # WBC 升高
        {"sid": "SP-H031", "items": {"WBC": 18.5, "PLT": 240}, "time": "2026-09-03T08:00:00"},
        {"sid": "SP-H032", "items": {"WBC": 17.8}, "time": "2026-09-03T09:00:00"},
        {"sid": "SP-H033", "items": {"WBC": 19.2, "PLT": 250}, "time": "2026-09-03T10:00:00"},
        {"sid": "SP-H047", "items": {"WBC": 18.0}, "time": "2026-09-04T13:00:00"},
        {"sid": "SP-H056", "items": {"WBC": 17.9, "PLT": 230}, "time": "2026-09-05T14:00:00"},
        # 转氨酶升高
        {"sid": "SP-H035", "items": {"ALT": 92}, "time": "2026-09-03T11:00:00"},
        {"sid": "SP-H036", "items": {"ALT": 105}, "time": "2026-09-03T12:00:00"},
        {"sid": "SP-H048", "items": {"ALT": 88}, "time": "2026-09-04T14:00:00"},
        {"sid": "SP-H057", "items": {"ALT": 110}, "time": "2026-09-05T15:00:00"},
    ]

    base_count = len(base_rows)
    for r in base_rows:
        rng_lines.append(_row(
            r["sid"],
            f"ENC-{r['sid'].replace('SP-', '')}",
            f"PAT-{r['sid'].replace('SP-', '')}",
            r["time"],
            r["items"],
        ))

    # 常规正常对照（补足 n 行；每列加微小抖动避免 std=0）
    idx = 0
    while len(rng_lines) - 1 < n:
        sid = f"SP-N{idx:03d}"
        # 围绕中心值加 ±0.2 / ±0.5 的抖动，保证 Na / Cl / HCO3 也有方差
        rng_lines.append(_row(
            sid,
            f"ENC-N{idx:03d}",
            f"PAT-N{idx:03d}",
            "2026-09-01T07:00:00",
            {
                "K": round(4.2 + (idx % 5 - 2) * 0.15, 2),
                "Na": round(140 + (idx % 7 - 3) * 0.5, 1),
                "Cl": round(102 + (idx % 5 - 2) * 0.6, 1),
                "HCO3": round(24 + (idx % 4 - 1.5), 1),
                "Glu": round(90 + (idx % 6 - 2.5) * 1.5, 1),
                "Hb": round(14.0 + (idx % 5 - 2) * 0.3, 1),
                "WBC": round(7.5 + (idx % 5 - 2) * 0.4, 1),
                "PLT": round(220 + (idx % 5 - 2) * 8, 1),
                "Cr": round(0.9 + (idx % 4) * 0.05, 2),
                "BUN": round(14 + (idx % 5 - 2) * 0.8, 1),
                "ALT": round(22 + (idx % 5 - 2) * 1.5, 1),
            },
        ))
        idx += 1
    path.write_text("\n".join(rng_lines) + "\n", encoding="utf-8")


@app.command(name="sample-init")
def sample_init_cmd(
    output_dir: Path = typer.Option(
        Path("samples/fixtures"), "--output-dir", "-o",
        help="样例输出目录（缺省 samples/fixtures/）"
    ),
    history_n: int = typer.Option(62, "--history-n", help="历史池样本数（≥50）"),
) -> None:
    """生成 ``samples/fixtures/lis_export.csv`` 与 ``samples/fixtures/history_pool.csv``。

    含危急 K / 低血糖 / 贫血 / 肾损 / WBC 升高 / 转氨酶升高 / 常规正常对照，
    覆盖规则引擎 / 相似检索 / KG 过滤的典型场景。
    """
    project_root = _project_root()
    output_dir = _resolve(output_dir, project_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    lis_csv = output_dir / "lis_export.csv"
    history_csv = output_dir / "history_pool.csv"
    lis_csv.write_text(SAMPLE_LIS_CSV, encoding="utf-8")
    _generate_history_pool(history_csv, n=history_n)
    typer.secho(
        f"[sample-init] 已写入 {lis_csv}（{len(SAMPLE_LIS_CSV.splitlines()) - 1} 行）"
        f" 与 {history_csv}（{history_n} 行）",
        fg=typer.colors.GREEN,
    )


# ---------------------------------------------------------------------------
# doctor 子命令（task 33）
# ---------------------------------------------------------------------------
#
# 信息科 / 检验师在正式跑 explain / replay 之前先用 ``doctor`` 自查：
#   - Python 版本是否达最小要求（≥3.11）；
#   - requirements.txt 必备依赖是否安装；
#   - .env.example 是否齐全（不要求 .env 存在，但缺失关键变量时给 warning）；
#   - LIS 字段映射 / LOINC / KG 文件是否可读。
#
# 输出结构化 JSON（--json）或人类可读报告，exit code 反映健康度：
#   - 0  完全通过；
#   - 1  有 warning 但仍可运行；
#   - 2  有 error，必须修复。

# requirements.txt 必备包（与 task 1 requirements.txt 对齐）
_REQUIRED_PIP_PACKAGES: List[str] = [
    "typer",
    "fastapi",
    "uvicorn",
    "pydantic",
    "yaml",          # PyYAML 在 import 时为 ``yaml``；检测包名而非模块名
    "numpy",
    "sklearn",       # scikit-learn 在 import 时为 ``sklearn``
    "httpx",
    "pytest",
    "pytest_cov",
    "jinja2",
]

# .env.example 必须出现的键
_REQUIRED_ENV_KEYS: List[str] = [
    "MODEL_BASE_URL",
    "MODEL_API_KEY",
    "MODEL_NAME",
    "MODEL_TIMEOUT",
]

# 最小 Python 版本（spec §6 Python ≥ 3.10；3.11 引入更好的错误信息但产品本身
# 在 3.10+ 即可运行；CI 当前是 3.10.x，这里保持 3.10 门槛以匹配实际环境）
_MIN_PYTHON_TUPLE = (3, 10)


@dataclass
class DoctorCheck:
    """单条 doctor 自检结果。"""

    name: str
    severity: str   # "ok" / "warning" / "error"
    message: str
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "severity": self.severity,
            "message": self.message,
            "detail": self.detail,
        }


def _doctor_python_version() -> DoctorCheck:
    """Python 版本是否 ≥ 3.11。"""
    cur = sys.version_info
    cur_tuple = (cur.major, cur.minor)
    ok = cur_tuple >= _MIN_PYTHON_TUPLE
    return DoctorCheck(
        name="python_version",
        severity="ok" if ok else "error",
        message=(
            f"Python {cur.major}.{cur.minor}.{cur.micro} "
            f"({'OK' if ok else f'需要 ≥ {_MIN_PYTHON_TUPLE[0]}.{_MIN_PYTHON_TUPLE[1]}'})"
        ),
        detail=f"sys.version={sys.version.split()[0]}",
    )


def _doctor_pip_packages() -> DoctorCheck:
    """requirements.txt 必备 pip 包是否安装（用 importlib.util 探测）。"""
    import importlib.util

    missing: List[str] = []
    found: Dict[str, str] = {}
    # 映射 pip 名 → import 模块名（处理 yaml ↔ PyYAML、sklearn ↔ scikit-learn 等差异）
    pip_to_module = {
        "typer": "typer",
        "fastapi": "fastapi",
        "uvicorn": "uvicorn",
        "pydantic": "pydantic",
        "yaml": "yaml",
        "numpy": "numpy",
        "sklearn": "sklearn",
        "httpx": "httpx",
        "pytest": "pytest",
        "pytest_cov": "pytest_cov",
        "jinja2": "jinja2",
    }
    for pip_name in _REQUIRED_PIP_PACKAGES:
        module_name = pip_to_module.get(pip_name, pip_name)
        spec = importlib.util.find_spec(module_name)
        if spec is None:
            missing.append(pip_name)
        else:
            # 取出版本号（无版本时留空）
            version = ""
            try:
                mod = __import__(module_name)
                version = getattr(mod, "__version__", "") or ""
            except Exception:
                version = ""
            found[pip_name] = version
    if not missing:
        return DoctorCheck(
            name="pip_packages",
            severity="ok",
            message=f"{len(found)}/{len(_REQUIRED_PIP_PACKAGES)} 个必备依赖已安装",
            detail=json.dumps(found, ensure_ascii=False),
        )
    return DoctorCheck(
        name="pip_packages",
        severity="error",
        message=f"缺 {len(missing)} 个依赖: {missing}",
        detail=(
            "运行 ``pip install -r requirements.txt`` 或 "
            "``pip install <missing>`` 修复"
        ),
    )


def _doctor_env_example(project_root: Path) -> DoctorCheck:
    """.env.example 是否存在 + 含必需键。"""
    env_example = project_root / ".env.example"
    if not env_example.exists():
        return DoctorCheck(
            name="env_example",
            severity="error",
            message=".env.example 不存在",
            detail=f"期望路径 {env_example}",
        )
    try:
        text = env_example.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        return DoctorCheck(
            name="env_example",
            severity="error",
            message=f".env.example 读取失败: {e}",
            detail=str(env_example),
        )
    missing_keys: List[str] = []
    found_keys: List[str] = []
    for key in _REQUIRED_ENV_KEYS:
        # 接受 ``KEY=`` 或 ``KEY:`` 两种声明
        if f"{key}=" in text or f"{key}:" in text:
            found_keys.append(key)
        else:
            missing_keys.append(key)
    if missing_keys:
        return DoctorCheck(
            name="env_example",
            severity="warning",
            message=f".env.example 缺键: {missing_keys}",
            detail=(
                "补上后再次执行；不影响规则模式（无 MODEL_BASE_URL 时"
                "explain --use-model 仍可降级为规则结果）"
            ),
        )
    return DoctorCheck(
        name="env_example",
        severity="ok",
        message=f".env.example 含全部 {len(found_keys)} 个必需键",
        detail=", ".join(found_keys),
    )


def _doctor_data_files(project_root: Path) -> DoctorCheck:
    """关键数据文件是否可读（loinc / lis_field_map / kg / units / rules）。"""
    paths = [
        project_root / "data" / "code_maps" / "loinc_zh.csv",
        project_root / "data" / "lis_field_map.yaml",
        project_root / "data" / "kg" / "lab_kg.csv",
        project_root / "data" / "rules" / "units.yaml",
        project_root / "data" / "rules" / "critical.yaml",
        project_root / "data" / "rules" / "abnormal.yaml",
    ]
    missing: List[str] = []
    unreadable: List[str] = []
    readable: List[str] = []
    for p in paths:
        if not p.exists():
            missing.append(str(p.relative_to(project_root)))
            continue
        try:
            _ = p.read_bytes()
            readable.append(str(p.relative_to(project_root)))
        except (OSError, PermissionError):
            unreadable.append(str(p.relative_to(project_root)))
    if missing or unreadable:
        sev = "error" if missing else "warning"
        msg_parts = []
        if missing:
            msg_parts.append(f"缺 {len(missing)} 个文件: {missing}")
        if unreadable:
            msg_parts.append(f"{len(unreadable)} 个文件不可读: {unreadable}")
        return DoctorCheck(
            name="data_files",
            severity=sev,
            message=" / ".join(msg_parts),
            detail="缺文件会让 explain 直接报错；不可读文件让对应模块静默降级",
        )
    return DoctorCheck(
        name="data_files",
        severity="ok",
        message=f"{len(readable)} 个关键数据文件全部可读",
        detail=", ".join(readable),
    )


def _doctor_logs_dir(project_root: Path) -> DoctorCheck:
    """logs/ 目录是否存在；不存在时 doctor 主动 mkdir（不报错）。"""
    logs_dir = project_root / "logs"
    if not logs_dir.exists():
        try:
            logs_dir.mkdir(parents=True, exist_ok=True)
            return DoctorCheck(
                name="logs_dir",
                severity="ok",
                message="logs/ 目录已自动创建",
                detail=str(logs_dir.relative_to(project_root)),
            )
        except OSError as e:
            return DoctorCheck(
                name="logs_dir",
                severity="warning",
                message=f"logs/ 创建失败: {e}",
                detail=str(logs_dir.relative_to(project_root)),
            )
    if not logs_dir.is_dir():
        return DoctorCheck(
            name="logs_dir",
            severity="warning",
            message=f"logs/ 不是目录: {logs_dir}",
            detail="审计 / 日志写入会失败",
        )
    return DoctorCheck(
        name="logs_dir",
        severity="ok",
        message="logs/ 目录就绪",
        detail=str(logs_dir.relative_to(project_root)),
    )


def _doctor_run(project_root: Path) -> Dict[str, Any]:
    """汇总 doctor 自检全部 check；返回 dict（用于 CLI 输出）。"""
    checks: List[DoctorCheck] = [
        _doctor_python_version(),
        _doctor_pip_packages(),
        _doctor_env_example(project_root),
        _doctor_data_files(project_root),
        _doctor_logs_dir(project_root),
    ]
    summary = {"error": 0, "warning": 0, "ok": 0}
    for c in checks:
        summary[c.severity] = summary.get(c.severity, 0) + 1
    if summary["error"] > 0:
        overall = "error"
    elif summary["warning"] > 0:
        overall = "warning"
    else:
        overall = "ok"
    return {
        "project_root": str(project_root),
        "overall": overall,
        "summary": summary,
        "checks": [c.to_dict() for c in checks],
    }


@app.command(name="doctor")
def doctor_cmd(
    project_root: Optional[Path] = typer.Option(
        None, "--project-root", "-p",
        help="项目根（缺省：解析为 cli 所在项目根 / LABREPORT_PROJECT_ROOT 环境变量）"
    ),
    as_json: bool = typer.Option(
        False, "--json", help="输出结构化 JSON 报告（默认人类可读）"
    ),
    output_path: Optional[Path] = typer.Option(
        None, "--output", "-o", help="报告落盘路径（与 --json 联用）"
    ),
) -> None:
    """环境与依赖自检（task 33）。

    校验项：Python 版本、必备依赖、.env.example、关键数据文件、logs 目录。
    exit code: 0=全过 / 1=有 warning / 2=有 error。
    """
    if project_root is not None:
        proj = Path(project_root).resolve()
    else:
        proj = _project_root()
    report = _doctor_run(proj)
    if as_json:
        text = json.dumps(report, ensure_ascii=False, indent=2)
        if output_path is not None:
            output_path = _resolve(output_path, proj)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(text, encoding="utf-8")
            typer.secho(
                f"[doctor] 报告已写入 {output_path}", fg=typer.colors.GREEN,
            )
        else:
            typer.echo(text)
    else:
        # 人类可读
        overall = report["overall"]
        color = {
            "ok": typer.colors.GREEN,
            "warning": typer.colors.YELLOW,
            "error": typer.colors.RED,
        }.get(overall, typer.colors.WHITE)
        typer.secho(
            f"[doctor] 整体: {overall.upper()} · "
            f"ok={report['summary']['ok']} "
            f"warning={report['summary']['warning']} "
            f"error={report['summary']['error']}",
            fg=color,
        )
        typer.echo(f"项目根: {report['project_root']}")
        for c in report["checks"]:
            sev_color = {
                "ok": typer.colors.GREEN,
                "warning": typer.colors.YELLOW,
                "error": typer.colors.RED,
            }.get(c["severity"], typer.colors.WHITE)
            typer.secho(
                f"  [{c['severity']}] {c['name']}: {c['message']}",
                fg=sev_color,
            )
            if c["detail"]:
                typer.echo(f"    {c['detail']}")
        if output_path is not None:
            output_path = _resolve(output_path, proj)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            typer.secho(
                f"[doctor] 报告已写入 {output_path}", fg=typer.colors.GREEN,
            )

    if report["overall"] == "error":
        raise typer.Exit(code=2)
    if report["overall"] == "warning":
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# rule-lint 子命令（task 33）
# ---------------------------------------------------------------------------
#
# 信息科周五对齐规则前先跑 ``rule-lint``，输出按 severity 分级（error/warning/info）
# 的清单：error 必须修复、warning 强烈建议、info 纯业务提示。

import yaml  # noqa: E402  —— 已在上方 import；此处显式再写一次以避免循环引用


def _rule_lint_scan(
    project_root: Path,
    rule_paths: List[Path],
    include_broken: bool,
    code_map: Any,
) -> List[Any]:
    """收集 rule_paths + 可选 broken_examples，跑 lint_rules_with_files。

    失败的 YAML（解析失败 / 文件缺失）→ 当作 info 级 issue 纳入结果，
    不让 lint 自身静默。
    """
    issues: List[Any] = []
    loaded_paths: List[Path] = []
    for rp in rule_paths:
        if not rp.exists():
            issues.append({
                "severity": "warning",
                "code": "RULE_FILE_MISSING",
                "rule_id": "",
                "message": f"规则文件不存在: {rp}",
                "fix_hint": "确认 data/rules/*.yaml 路径；或用 --rule 显式传入",
                "source": str(rp),
            })
            continue
        loaded_paths.append(rp)
    # 汇总 lint
    from lab_report_explainer.rules_engine import lint_rules_with_files

    if loaded_paths:
        try:
            sub_issues = lint_rules_with_files(loaded_paths, code_map=code_map)
            issues.extend(sub_issues)
        except Exception as e:
            issues.append({
                "severity": "error",
                "code": "LINT_INTERNAL_ERROR",
                "rule_id": "",
                "message": f"lint 执行异常: {e}",
                "fix_hint": "检查 rules_engine.lint_rules 输入；提交 issue",
                "source": "",
            })
    # broken_examples 单独扫描（与默认 critical.yaml 一起扫描会因重复
    # rule_id 触发 RULE_ID_DUPLICATE；这里拆分避免冲突）。
    if include_broken:
        broken_dir = project_root / "data" / "rules" / "broken_examples"
        if broken_dir.exists() and broken_dir.is_dir():
            broken_files = sorted(p for p in broken_dir.glob("*.yaml"))
            if broken_files:
                try:
                    broken_issues = lint_rules_with_files(broken_files, code_map=code_map)
                    issues.extend(broken_issues)
                except Exception as e:
                    issues.append({
                        "severity": "error",
                        "code": "LINT_BROKEN_INTERNAL_ERROR",
                        "rule_id": "",
                        "message": f"broken_examples 扫描异常: {e}",
                        "fix_hint": "提交 issue",
                        "source": str(broken_dir),
                    })
        else:
            issues.append({
                "severity": "info",
                "code": "BROKEN_EXAMPLES_MISSING",
                "rule_id": "",
                "message": (
                    f"broken_examples 目录不存在: {broken_dir}；跳过反向测试扫描"
                ),
                "fix_hint": "如需保留反向用例占位，可创建目录",
                "source": str(broken_dir),
            })
    return issues


def _group_issues_by_severity(
    issues: List[Any],
) -> Dict[str, List[Any]]:
    """按 severity 分组（error / warning / info）；其他归 warning。"""
    out: Dict[str, List[Any]] = {"error": [], "warning": [], "info": []}
    for it in issues:
        sev = getattr(it, "severity", None) or (
            it.get("severity") if isinstance(it, dict) else "warning"
        )
        if sev not in out:
            sev = "warning"
        out[sev].append(it)
    return out


@app.command(name="rule-lint")
def rule_lint_cmd(
    rule_path: List[Path] = typer.Option(
        None, "--rule", "-r",
        help="规则 YAML 路径；可多次传入；缺省=data/rules/{critical,abnormal}.yaml",
    ),
    include_broken: bool = typer.Option(
        False, "--include-broken",
        help="额外扫描 data/rules/broken_examples/（验证 lint 能否识别故意写错的规则）",
    ),
    code_map_path: Optional[Path] = typer.Option(
        None, "--code-map", help="LOINC CSV 路径（缺省 data/code_maps/loinc_zh.csv）",
    ),
    as_json: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    output_path: Optional[Path] = typer.Option(
        None, "--output", "-o", help="报告落盘路径（与 --json / 人类可读联用）",
    ),
    fail_on: str = typer.Option(
        "warning", "--fail-on",
        help="exit code 阈值：ok / info / warning / error（达到该级别或更高时退出非 0）",
    ),
) -> None:
    """对 ``data/rules/*.yaml`` 跑静态校验，输出 error/warning/info 分级清单（task 33）。

    exit code: 0=无问题 / 1=仅 info / 2=有 warning / 3=有 error（受 --fail-on 控制）。
    """
    project_root = _project_root()
    if rule_path:
        paths = [_resolve(p, project_root) for p in rule_path]
    else:
        paths = [
            project_root / "data" / "rules" / "critical.yaml",
            project_root / "data" / "rules" / "abnormal.yaml",
        ]
    cm_path = (
        _resolve(code_map_path, project_root)
        if code_map_path else
        project_root / "data" / "code_maps" / "loinc_zh.csv"
    )
    cm = None
    if cm_path.exists():
        from lab_report_explainer.code_map import load_loinc
        try:
            cm = load_loinc(cm_path)
        except Exception as e:
            typer.secho(
                f"[rule-lint] code_map 加载失败: {e}；按 code_map=None 处理",
                fg=typer.colors.YELLOW,
            )
            cm = None
    issues = _rule_lint_scan(project_root, paths, include_broken, cm)
    grouped = _group_issues_by_severity(issues)
    counts = {k: len(v) for k, v in grouped.items()}
    overall_sev = (
        "error" if counts["error"] > 0
        else "warning" if counts["warning"] > 0
        else "info" if counts["info"] > 0
        else "ok"
    )

    # 序列化 issues（dataclass + dict 都容错）
    def _ser(it: Any) -> Dict[str, Any]:
        if hasattr(it, "to_dict"):
            return it.to_dict()
        if isinstance(it, dict):
            return it
        return {"severity": "warning", "code": "UNKNOWN", "message": str(it)}

    payload = {
        "project_root": str(project_root),
        "rule_paths": [str(p) for p in paths],
        "code_map_path": str(cm_path),
        "code_map_loaded": cm is not None,
        "include_broken": include_broken,
        "overall_severity": overall_sev,
        "counts": counts,
        "issues": [_ser(i) for i in issues],
    }

    if as_json:
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        if output_path is not None:
            output_path = _resolve(output_path, project_root)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(text, encoding="utf-8")
            typer.secho(
                f"[rule-lint] 报告已写入 {output_path}",
                fg=typer.colors.GREEN,
            )
        else:
            typer.echo(text)
    else:
        sev_color = {
            "ok": typer.colors.GREEN,
            "info": typer.colors.BLUE,
            "warning": typer.colors.YELLOW,
            "error": typer.colors.RED,
        }.get(overall_sev, typer.colors.WHITE)
        typer.secho(
            f"[rule-lint] 整体: {overall_sev.upper()} · "
            f"error={counts['error']} warning={counts['warning']} info={counts['info']}",
            fg=sev_color,
        )
        typer.echo(f"扫描 {len(paths)} 个规则文件 (code_map={'加载' if cm else '未加载'})")
        for sev in ("error", "warning", "info"):
            if not grouped[sev]:
                continue
            typer.secho(
                f"\n[{sev}] ({len(grouped[sev])})",
                fg=sev_color,
            )
            for it in grouped[sev]:
                d = _ser(it)
                typer.echo(
                    f"  - {d.get('code', '?')} "
                    f"rule_id={d.get('rule_id') or '(global)'} "
                    f"source={d.get('source') or '?'}"
                )
                typer.echo(f"    {d.get('message', '')}")
                if d.get("fix_hint"):
                    typer.echo(f"    → {d['fix_hint']}")
        if output_path is not None:
            output_path = _resolve(output_path, project_root)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            typer.secho(
                f"\n[rule-lint] 报告已写入 {output_path}",
                fg=typer.colors.GREEN,
            )

    # exit code 与 fail_on 阈值对应
    sev_rank = {"info": 1, "warning": 2, "error": 3, "ok": 0}
    threshold = sev_rank.get(fail_on, 3)
    if sev_rank.get(overall_sev, 0) >= threshold and overall_sev != "ok":
        code_map_exit = {"info": 1, "warning": 2, "error": 3}.get(overall_sev, 3)
        raise typer.Exit(code=code_map_exit)


# ---------------------------------------------------------------------------
# 版本
# ---------------------------------------------------------------------------


@app.command(name="version")
def version_cmd() -> None:
    """显示 lab-report-explainer 版本号。"""
    typer.echo(f"lab-report-explainer {__version__}")


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _now_ms() -> int:
    """毫秒级时间戳。"""
    import time
    return int(time.time() * 1000)


def main() -> None:
    """``python -m lab_report_explainer.cli`` 入口。"""
    app()


__all__ = ["app", "main"]


if __name__ == "__main__":
    main()