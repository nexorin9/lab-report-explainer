"""FastAPI HTTP entry — specimen-level queries + state machine transitions.

设计原则（spec §4 / §5）：
- POST /explain    跑端到端管道；默认 ``dry_run=True``，**不**推进业务状态。
- GET  /report/{run_id}   读已生成的报告；Accept: application/json | text/markdown
- POST /confirm    人工确认 / 驳回；调用 state.transition() + write_audit()。
- GET  /rules      当前规则版本 + 每条规则摘要（信息科不读 YAML 也能查）。
- GET  /field-map  LIS 字段映射配置（厂商别名 / 归一化器 / 必填字段）。
- GET  /kg         知识图谱节点与边统计 + 样例三元组。
- 启动入口 ``start_dev()``：uvicorn 仅监听 127.0.0.1（本机调试）。
- **接入院内网络前需加 SSO**（spec §4「接入层」）；当前仅 127.0.0.1 可达。
- 模型网关不可达 → ``summary_status="degraded"``；业务流不中断。
- 报告 / 状态存于内存 ``_REPORT_STORE`` / ``_STATE_STORE``；测试场景可
  通过 ``create_app(project_root=..., audit_log=...)`` 注入隔离。
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from lab_report_explainer import __version__
from lab_report_explainer.audit import write_audit
from lab_report_explainer.cli import _run_explain, _project_root
from lab_report_explainer.report import render_json, render_markdown
from lab_report_explainer.state import (
    InvalidTransitionError,
    ReportState,
    TransitionResult,
    transition,
)


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------

logger = logging.getLogger("lab_report_explainer.api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class ExplainRequest(BaseModel):
    """POST /explain 请求体。

    所有路径字段既可传绝对路径，也可传相对项目根的路径。
    ``run_id`` 不传则按时间戳自动生成。
    ``use_model=False`` 表示规则模式（不调模型网关）；可显式 ``dry_run=False``
    让 state 进入 awaiting_review（仅当 use_model 与审计都齐全时允许）。
    """

    input_path: str = Field(..., description="LIS 导出文件路径（CSV/JSON/XLS/XLSX）")
    output_dir: str = Field("output/api_run", description="报告输出目录")
    rule_version: str = Field("v4", description="规则版本号（v3 / v4 ...）")
    run_id: Optional[str] = Field(None, description="显式 run_id；不传则自动生成")
    top_k: int = Field(5, ge=1, le=50, description="相似检索 Top-K")
    use_model: bool = Field(False, description="是否尝试调用模型网关")
    rule_paths: Optional[List[str]] = Field(None, description="规则 YAML；缺省 critical+abnormal")
    history_pool_path: Optional[str] = Field(None, description="历史池 CSV")
    kg_triples_path: Optional[str] = Field(None, description="KG 三元组 CSV")
    code_map_path: Optional[str] = Field(None, description="LOINC CSV")
    units_path: Optional[str] = Field(None, description="单位换算 YAML")


class ExplainResponse(BaseModel):
    """POST /explain 响应体（不含完整报告——用 GET /report/{run_id} 取）。"""

    run_id: str
    rule_version: str
    summary_status: str
    state: str
    rule_hits_count: int
    duration_ms: int


class ConfirmRequest(BaseModel):
    """POST /confirm 请求体（state machine 触发器）。"""

    run_id: str = Field(..., description="要操作的 run_id")
    action: str = Field(..., description="submit_for_review / confirm / reject / reopen")
    reason: Optional[str] = Field(None, description="驳回原因（仅 reject 时必填）")


class ConfirmResponse(BaseModel):
    """POST /confirm 响应体。"""

    run_id: str
    previous_state: str
    next_state: str
    action: str
    reason: Optional[str] = None


# ---------------------------------------------------------------------------
# 元数据查询 schemas（task 34）
# ---------------------------------------------------------------------------


class RuleSummary(BaseModel):
    """GET /rules 中单条规则摘要（不含内部 AST / source 绝对路径）。"""

    rule_id: str
    items: List[str]
    condition: str
    severity: str
    evidence_template: str
    version: str
    description: str = ""
    updated_at: str = ""
    updated_by: str = ""


class RulesResponse(BaseModel):
    """GET /rules 响应体。

    ``version`` 为本次加载规则集的主版本（多版本混载时取出现最多的那个）；
    ``versions`` 列出全部出现过的版本号，便于信息科确认「YAML 是否混版」。
    """

    version: str
    versions: List[str]
    n_rules: int
    loaded_from: List[str]
    severity_counts: Dict[str, int]
    rules: List[RuleSummary]


class FieldMapEntry(BaseModel):
    """GET /field-map 中单个内部字段的别名声明。"""

    internal_field: str
    lis_fields: List[str]
    required: bool
    normalizer: Optional[str] = None


class FieldMapResponse(BaseModel):
    """GET /field-map 响应体。"""

    loaded_from: str
    vendor: str
    description: str = ""
    required_fields: List[str]
    available_vendors: List[str]
    n_aliases: int
    mappings: List[FieldMapEntry]


class KgResponse(BaseModel):
    """GET /kg 响应体。"""

    loaded_from: str
    n_nodes: int
    n_edges: int
    n_relations: int
    relation_counts: Dict[str, int]
    sample_triples: List[Dict[str, str]]


# ---------------------------------------------------------------------------
# In-memory stores（进程级；测试可由 create_app 隔离）
# ---------------------------------------------------------------------------


class _AppState:
    """API 进程级状态：报告 / state / audit 路径。"""

    def __init__(self, project_root: Path, audit_log: Optional[Path] = None) -> None:
        self.project_root = project_root
        self.audit_log = audit_log or (project_root / "logs" / "audit.jsonl")
        # run_id → report dict
        self.reports: Dict[str, Dict[str, Any]] = {}
        # run_id → state machine 元数据
        self.states: Dict[str, Dict[str, Any]] = {}

    def reset(self) -> None:
        self.reports.clear()
        self.states.clear()


# ---------------------------------------------------------------------------
# 路径解析
# ---------------------------------------------------------------------------


def _resolve(p: Optional[str], root: Path) -> Optional[Path]:
    """把相对路径解析为绝对路径（相对 project_root）。None 返回 None。"""
    if p is None:
        return None
    path = Path(p)
    if path.is_absolute():
        return path
    return (root / path).resolve()


def _relative_to_root(p: Path, root: Path) -> str:
    """把绝对路径显示为相对项目根的短路径（避免响应体泄露本机目录结构）。"""
    try:
        return str(p.resolve().relative_to(root))
    except ValueError:
        return str(p)


# ---------------------------------------------------------------------------
# FastAPI app factory
# ---------------------------------------------------------------------------


def create_app(
    project_root: Optional[Path] = None,
    audit_log: Optional[Path] = None,
) -> FastAPI:
    """构造 FastAPI app。

    Parameters
    ----------
    project_root:
        项目根目录；None 表示按 ``_project_root()`` / ``LABREPORT_PROJECT_ROOT``
        环境变量解析。测试场景显式传 ``tmp_path`` 即可隔离。
    audit_log:
        审计 JSONL 路径；None 表示 ``<project_root>/logs/audit.jsonl``。
    """
    root = (project_root or _project_root()).resolve()
    state = _AppState(project_root=root, audit_log=audit_log)

    app = FastAPI(
        title="检验报告解读助手系统 API",
        version=__version__,
        description=(
            "标本级 LIS 解读 REST 接口；"
            "默认 127.0.0.1 本机；接入院内网络前需加 SSO。"
        ),
    )
    # 把 _AppState 挂到 app.state 供 endpoint 使用
    app.state.lr_state = state  # type: ignore[attr-defined]

    # -----------------------------------------------------------------------
    # Health
    # -----------------------------------------------------------------------

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok", "version": __version__, "project_root": str(root)}

    # -----------------------------------------------------------------------
    # POST /explain
    # -----------------------------------------------------------------------

    @app.post("/explain", response_model=ExplainResponse)
    def explain(req: ExplainRequest) -> ExplainResponse:
        # 路径解析
        input_path = _resolve(req.input_path, root)
        if input_path is None or not input_path.exists():
            raise HTTPException(
                status_code=400,
                detail=f"输入文件不存在或路径无效: {req.input_path}",
            )
        output_dir = _resolve(req.output_dir, root) or (root / "output" / "api_run")
        code_map_path = _resolve(
            req.code_map_path, root
        ) or (root / "data" / "code_maps" / "loinc_zh.csv")
        rule_paths_input = req.rule_paths or [
            "data/rules/critical.yaml",
            "data/rules/abnormal.yaml",
        ]
        rule_paths = [_resolve(p, root) for p in rule_paths_input]
        rule_paths = [p for p in rule_paths if p is not None]
        units_path = _resolve(req.units_path, root) or (root / "data" / "rules" / "units.yaml")
        history_pool_path = _resolve(
            req.history_pool_path, root
        ) or (root / "samples" / "fixtures" / "history_pool.csv")
        kg_triples_path = _resolve(
            req.kg_triples_path, root
        ) or (root / "data" / "kg" / "lab_kg.csv")

        rid = req.run_id or f"api-{int(time.time() * 1000)}"

        # 模型网关：仅当 use_model=True 才尝试
        model_gateway = None
        if req.use_model:
            from lab_report_explainer.model_gateway import ModelGateway

            model_gateway = ModelGateway.from_env()

        # dry_run=True 时不推进 state；CLI 默认行为
        dry_run = True

        try:
            report = _run_explain(
                input_path=input_path,
                output_dir=output_dir,
                rule_version=req.rule_version,
                run_id=rid,
                history_pool_path=history_pool_path,
                kg_triples_path=kg_triples_path,
                code_map_path=code_map_path,
                rule_paths=rule_paths,
                units_path=units_path,
                model_gateway=model_gateway,
                dry_run=dry_run,
                top_k=req.top_k,
            )
        except FileNotFoundError as e:
            raise HTTPException(status_code=400, detail=f"必需文件缺失: {e}") from e
        except Exception as e:  # noqa: BLE001
            logger.exception("explain 失败: %s", e)
            raise HTTPException(status_code=500, detail=f"explain 执行失败: {e}") from e

        # 持久化到内存 store
        state.reports[rid] = report
        state.states[rid] = {
            "state": ReportState.DRAFT.value,
            "transitions": [],
        }

        summary = report.get("summary") or {}
        return ExplainResponse(
            run_id=rid,
            rule_version=req.rule_version,
            summary_status=summary.get("summary_status", "degraded"),
            state=ReportState.DRAFT.value,
            rule_hits_count=len(report.get("rule_hits") or []),
            duration_ms=int(report.get("duration_ms", 0) or 0),
        )

    # -----------------------------------------------------------------------
    # GET /report/{run_id}
    # -----------------------------------------------------------------------

    @app.get("/report/{run_id}")
    def get_report(run_id: str, request: Request) -> Any:
        if run_id not in state.reports:
            raise HTTPException(status_code=404, detail=f"run_id 不存在: {run_id}")
        report = render_json(state.reports[run_id])
        accept = request.headers.get("accept", "").lower()
        if "text/markdown" in accept or "markdown" in accept:
            return PlainTextResponse(
                content=render_markdown(state.reports[run_id]),
                media_type="text/markdown; charset=utf-8",
            )
        return JSONResponse(content=report)

    # -----------------------------------------------------------------------
    # POST /confirm（state machine 触发器）
    # -----------------------------------------------------------------------

    @app.post("/confirm", response_model=ConfirmResponse)
    def confirm(req: ConfirmRequest) -> ConfirmResponse:
        if req.run_id not in state.states:
            raise HTTPException(
                status_code=404, detail=f"run_id 不存在: {req.run_id}（无法 confirm）"
            )
        meta = state.states[req.run_id]
        current_state = ReportState(meta["state"])
        try:
            result: TransitionResult = transition(current_state, req.action, req.reason)
        except InvalidTransitionError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e

        # 更新 store + 写 audit
        meta["state"] = result.next.value
        meta["transitions"].append(result.to_dict())
        if state.reports.get(req.run_id) is not None:
            state.reports[req.run_id]["state"] = result.next.value
        write_audit(
            event="state_change",
            run_id=req.run_id,
            payload={
                "action": result.action,
                "reason": result.reason,
            },
            input_hash=None,
            rule_version=state.reports.get(req.run_id, {}).get("rule_version"),
            state_change=result.to_dict(),
            audit_log=str(state.audit_log),
        )
        return ConfirmResponse(
            run_id=req.run_id,
            previous_state=result.previous.value,
            next_state=result.next.value,
            action=result.action,
            reason=result.reason,
        )

    # -----------------------------------------------------------------------
    # GET /state/{run_id}
    # -----------------------------------------------------------------------

    @app.get("/state/{run_id}")
    def get_state(run_id: str) -> Dict[str, Any]:
        if run_id not in state.states:
            raise HTTPException(status_code=404, detail=f"run_id 不存在: {run_id}")
        meta = state.states[run_id]
        return {
            "run_id": run_id,
            "state": meta["state"],
            "transitions": list(meta["transitions"]),
        }

    # -----------------------------------------------------------------------
    # GET /rules — 规则版本与每条规则摘要（task 34）
    # -----------------------------------------------------------------------

    @app.get("/rules", response_model=RulesResponse)
    def get_rules(paths: Optional[str] = None) -> RulesResponse:
        """列出当前规则版本与每条规则摘要。

        Parameters
        ----------
        paths:
            逗号分隔的 YAML 路径（相对项目根或绝对）；缺省
            ``data/rules/critical.yaml,data/rules/abnormal.yaml``。
        """
        from lab_report_explainer.rules_engine import load_rules

        rule_paths_input = (
            [p.strip() for p in paths.split(",") if p.strip()]
            if paths
            else ["data/rules/critical.yaml", "data/rules/abnormal.yaml"]
        )
        resolved = [p for p in (_resolve(p, root) for p in rule_paths_input) if p is not None]
        existing = [p for p in resolved if p.exists()]
        if not existing:
            raise HTTPException(
                status_code=404,
                detail=f"规则文件不存在: {', '.join(str(p) for p in resolved)}",
            )

        rules = load_rules(existing)
        version_counts: Dict[str, int] = {}
        severity_counts: Dict[str, int] = {}
        for r in rules:
            version_counts[r.version] = version_counts.get(r.version, 0) + 1
            severity_counts[r.severity] = severity_counts.get(r.severity, 0) + 1
        main_version = (
            max(version_counts.items(), key=lambda kv: kv[1])[0] if version_counts else ""
        )

        return RulesResponse(
            version=main_version,
            versions=sorted(version_counts),
            n_rules=len(rules),
            loaded_from=[_relative_to_root(p, root) for p in existing],
            severity_counts=severity_counts,
            rules=[
                RuleSummary(
                    rule_id=r.rule_id,
                    items=[str(i) for i in r.items],
                    condition=r.condition,
                    severity=r.severity,
                    evidence_template=r.evidence_template,
                    version=r.version,
                    description=r.description,
                    updated_at=r.updated_at,
                    updated_by=r.updated_by,
                )
                for r in rules
            ],
        )

    # -----------------------------------------------------------------------
    # GET /field-map — LIS 字段映射配置（task 34）
    # -----------------------------------------------------------------------

    @app.get("/field-map", response_model=FieldMapResponse)
    def get_field_map(
        vendor: str = "default",
        path: Optional[str] = None,
    ) -> FieldMapResponse:
        """返回 LIS 字段映射配置（内部字段 ← 厂商别名）。

        Parameters
        ----------
        vendor:
            厂商标识（``default`` / ``LIS-A`` / ``LIS-B`` …）。
        path:
            YAML 路径；缺省 ``data/lis_field_map.yaml``。
        """
        from lab_report_explainer.field_mapper import load_field_map

        yaml_path = _resolve(path, root) or (root / "data" / "lis_field_map.yaml")
        if not yaml_path.exists():
            raise HTTPException(status_code=404, detail=f"字段映射文件不存在: {yaml_path}")

        mapping = load_field_map(str(yaml_path), vendor=vendor)
        available = sorted((mapping.raw_config.get("vendors") or {}).keys())
        if vendor != "default" and vendor not in available:
            raise HTTPException(
                status_code=404,
                detail=f"厂商配置不存在: {vendor}（可选: default, {', '.join(available)}）",
            )

        # internal_field → 别名列表（保序：按 alias_index 插入顺序聚合）
        by_field: Dict[str, List[str]] = {}
        for alias, internal in mapping.alias_index.items():
            by_field.setdefault(internal, []).append(alias)

        required_set = set(mapping.required_fields)
        # 必填字段优先按 required_fields 顺序输出，其余追加在后
        ordered_fields = [f for f in mapping.required_fields if f in by_field]
        ordered_fields += [f for f in by_field if f not in required_set]

        return FieldMapResponse(
            loaded_from=_relative_to_root(yaml_path, root),
            vendor=mapping.vendor,
            description=mapping.description,
            required_fields=list(mapping.required_fields),
            available_vendors=available,
            n_aliases=len(mapping.alias_index),
            mappings=[
                FieldMapEntry(
                    internal_field=f,
                    lis_fields=by_field[f],
                    required=f in required_set,
                    normalizer=(
                        mapping.normalizers[f].parser if f in mapping.normalizers else None
                    ),
                )
                for f in ordered_fields
            ],
        )

    # -----------------------------------------------------------------------
    # GET /kg — 知识图谱节点与边统计（task 34）
    # -----------------------------------------------------------------------

    @app.get("/kg", response_model=KgResponse)
    def get_kg(path: Optional[str] = None, sample: int = 5) -> KgResponse:
        """返回 KG 节点 / 边统计与样例三元组。

        Parameters
        ----------
        path:
            三元组 CSV 路径；缺省 ``data/kg/lab_kg.csv``。
        sample:
            返回的样例三元组条数（1–50）。
        """
        from lab_report_explainer.kg import KnowledgeGraph

        kg_path = _resolve(path, root) or (root / "data" / "kg" / "lab_kg.csv")
        if not kg_path.exists():
            raise HTTPException(status_code=404, detail=f"KG 文件不存在: {kg_path}")

        n_sample = max(1, min(int(sample), 50))
        kg = KnowledgeGraph(kg_path)
        relation_counts: Dict[str, int] = {}
        for t in kg.triples:
            relation_counts[t.relation] = relation_counts.get(t.relation, 0) + 1

        return KgResponse(
            loaded_from=_relative_to_root(kg_path, root),
            n_nodes=kg.num_entities,
            n_edges=kg.num_triples,
            n_relations=kg.num_relations,
            relation_counts=relation_counts,
            sample_triples=[t.to_dict() for t in kg.triples[:n_sample]],
        )

    return app


# ---------------------------------------------------------------------------
# 模块级默认 app（供 uvicorn 导入）
# ---------------------------------------------------------------------------

app = create_app()


# ---------------------------------------------------------------------------
# 开发服务器入口
# ---------------------------------------------------------------------------


def start_dev(host: str = "127.0.0.1", port: int = 8765) -> None:
    """仅本机启动 uvicorn（接入院内网络前需加 SSO）。

    Parameters
    ----------
    host:
        默认 127.0.0.1（spec §4：仅本机可访问，避免生产暴露）。
    port:
        默认 8765；可被命令行参数覆盖。
    """
    try:
        import uvicorn
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("uvicorn 未安装；请 pip install uvicorn[standard]") from e

    logger.info("启动开发服务器：http://%s:%d （仅本机；接入院内网络前需加 SSO）", host, port)
    uvicorn.run(
        "lab_report_explainer.api:app",
        host=host,
        port=port,
        log_level="info",
        reload=False,
    )


# ---------------------------------------------------------------------------
# CLI 入口（python -m lab_report_explainer.api）
# ---------------------------------------------------------------------------


def main() -> None:
    import sys

    host = "127.0.0.1"
    port = 8765
    if len(sys.argv) > 1:
        port = int(sys.argv[1])
    start_dev(host=host, port=port)


__all__ = [
    "app",
    "create_app",
    "ExplainRequest",
    "ExplainResponse",
    "ConfirmRequest",
    "ConfirmResponse",
    "RuleSummary",
    "RulesResponse",
    "FieldMapEntry",
    "FieldMapResponse",
    "KgResponse",
    "start_dev",
    "main",
]


if __name__ == "__main__":
    main()
