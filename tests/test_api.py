"""Tests for FastAPI HTTP entry (api.py).

Phase 4 Task 14 — 覆盖：
- GET /health 输出 ok
- POST /explain 跑端到端管道 → 返回 ExplainResponse；存储报告
- GET /report/{run_id} JSON 与 Markdown 两种 Accept
- POST /confirm 合法迁移 + reject 必填 reason + 跳级拒绝
- 闭环：POST /explain → GET /report → POST /confirm (submit_for_review → confirm)
- test_confirm_requires_existing_run_id：run_id 不在 store → 404
- dry_run=True 默认；state 起始为 draft

所有测试在 tmp_path 内运行；不污染项目根的 logs/audit.jsonl / output/。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

from lab_report_explainer.api import create_app
from lab_report_explainer.report import render_json, render_markdown


# ---------------------------------------------------------------------------
# Fixtures: build isolated project root in tmp_path
# ---------------------------------------------------------------------------


def _build_project_root(tmp_path: Path) -> Path:
    """Build a self-contained project root in tmp_path by copying real fixtures."""
    proj = tmp_path / "proj"
    proj.mkdir(parents=True, exist_ok=True)

    # data/
    for sub, files in {
        "code_maps": ["loinc_zh.csv"],
        "rules": ["critical.yaml", "abnormal.yaml", "units.yaml"],
        "kg": ["lab_kg.csv"],
    }.items():
        (proj / "data" / sub).mkdir(parents=True, exist_ok=True)
        for fn in files:
            src = Path(__file__).resolve().parent.parent / "data" / sub / fn
            if src.exists():
                (proj / "data" / sub / fn).write_bytes(src.read_bytes())

    # data/lis_field_map.yaml（task 34 GET /field-map 需要）
    fm_src = Path(__file__).resolve().parent.parent / "data" / "lis_field_map.yaml"
    if fm_src.exists():
        (proj / "data" / "lis_field_map.yaml").write_bytes(fm_src.read_bytes())

    # samples/fixtures/
    samples = proj / "samples" / "fixtures"
    samples.mkdir(parents=True, exist_ok=True)
    for fn in ("lis_export.csv", "history_pool.csv"):
        src = Path(__file__).resolve().parent.parent / "samples" / "fixtures" / fn
        if src.exists():
            (samples / fn).write_bytes(src.read_bytes())

    # logs/
    (proj / "logs").mkdir(exist_ok=True)
    return proj


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    return _build_project_root(tmp_path)


@pytest.fixture
def client(project_root: Path) -> TestClient:
    """FastAPI TestClient with isolated project root + audit log."""
    audit_log = project_root / "logs" / "api_audit.jsonl"
    app = create_app(project_root=project_root, audit_log=audit_log)
    return TestClient(app)


@pytest.fixture
def explain_payload(project_root: Path) -> Dict[str, Any]:
    """A minimal valid POST /explain payload (paths relative to project_root)."""
    return {
        "input_path": "samples/fixtures/lis_export.csv",
        "output_dir": "output/api_run",
        "rule_version": "v4",
        "run_id": "test-run-api-001",
        "top_k": 5,
        "use_model": False,
    }


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


def test_health_returns_ok(client: TestClient) -> None:
    """GET /health → status=ok + version + project_root."""
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "version" in body
    assert "project_root" in body


# ---------------------------------------------------------------------------
# POST /explain
# ---------------------------------------------------------------------------


def test_explain_dry_run_creates_report(
    client: TestClient, explain_payload: Dict[str, Any]
) -> None:
    """POST /explain → 200 + ExplainResponse；state 初始为 draft。"""
    resp = client.post("/explain", json=explain_payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["run_id"] == explain_payload["run_id"]
    assert body["state"] == "draft"
    assert body["rule_version"] == "v4"
    assert body["summary_status"] in ("ok", "degraded")
    # rule_hits_count 应 ≥0（脱敏样例含危急 K → 通常 ≥1）
    assert isinstance(body["rule_hits_count"], int)
    assert body["rule_hits_count"] >= 0


def test_explain_missing_input_file_returns_400(client: TestClient) -> None:
    """POST /explain with non-existent input → 400."""
    resp = client.post(
        "/explain",
        json={
            "input_path": "samples/fixtures/missing.csv",
            "run_id": "test-missing",
        },
    )
    assert resp.status_code == 400
    assert "不存在" in resp.json()["detail"] or "缺失" in resp.json()["detail"]


def test_explain_run_id_auto_generated(client: TestClient) -> None:
    """不传 run_id → 自动生成。"""
    resp = client.post(
        "/explain",
        json={
            "input_path": "samples/fixtures/lis_export.csv",
            "use_model": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["run_id"].startswith("api-")
    assert len(body["run_id"]) > 4


# ---------------------------------------------------------------------------
# GET /report/{run_id}
# ---------------------------------------------------------------------------


def test_get_report_json_default(
    client: TestClient, explain_payload: Dict[str, Any]
) -> None:
    """GET /report/{run_id} 默认 → JSON。"""
    rid = explain_payload["run_id"]
    r1 = client.post("/explain", json=explain_payload)
    assert r1.status_code == 200
    resp = client.get(f"/report/{rid}")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/json")
    body = resp.json()
    assert body["run_id"] == rid
    assert body["state"] == "draft"
    assert body["rule_version"] == "v4"
    assert "rule_hits" in body
    assert "similar_cases" in body
    assert "kg_info" in body
    assert "warnings" in body
    assert "summary" in body


def test_get_report_markdown_accept(
    client: TestClient, explain_payload: Dict[str, Any]
) -> None:
    """Accept: text/markdown → 返回 Markdown 字符串。"""
    rid = explain_payload["run_id"]
    r1 = client.post("/explain", json=explain_payload)
    assert r1.status_code == 200
    resp = client.get(f"/report/{rid}", headers={"accept": "text/markdown"})
    assert resp.status_code == 200
    assert "text/markdown" in resp.headers["content-type"]
    body = resp.text
    assert f"run_id={rid}" in body
    assert "异常项 / 危急值命中" in body
    assert "相似病例" in body
    assert "处置综述" in body


def test_get_report_unknown_run_id_returns_404(client: TestClient) -> None:
    """GET /report/{run_id} 未跑过 explain → 404。"""
    resp = client.get("/report/never-existed")
    assert resp.status_code == 404
    assert "不存在" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# POST /confirm（state machine）
# ---------------------------------------------------------------------------


def test_confirm_requires_existing_run_id(client: TestClient) -> None:
    """POST /confirm 未跑过 explain 的 run_id → 404。"""
    resp = client.post(
        "/confirm",
        json={"run_id": "never-existed", "action": "submit_for_review"},
    )
    assert resp.status_code == 404
    assert "不存在" in resp.json()["detail"]


def test_confirm_happy_path_draft_to_confirmed(
    client: TestClient, explain_payload: Dict[str, Any]
) -> None:
    """完整生命周期：draft → submit_for_review → confirm。"""
    rid = explain_payload["run_id"]
    r1 = client.post("/explain", json=explain_payload)
    assert r1.status_code == 200
    assert r1.json()["state"] == "draft"

    # draft → awaiting_review
    r2 = client.post(
        "/confirm", json={"run_id": rid, "action": "submit_for_review"}
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["previous_state"] == "draft"
    assert body2["next_state"] == "awaiting_review"

    # awaiting_review → confirmed
    r3 = client.post(
        "/confirm", json={"run_id": rid, "action": "confirm"}
    )
    assert r3.status_code == 200
    body3 = r3.json()
    assert body3["previous_state"] == "awaiting_review"
    assert body3["next_state"] == "confirmed"

    # GET /report 应反映最新 state
    r4 = client.get(f"/report/{rid}")
    assert r4.status_code == 200
    assert r4.json()["state"] == "confirmed"


def test_confirm_reject_requires_reason(
    client: TestClient, explain_payload: Dict[str, Any]
) -> None:
    """reject 必填 reason；缺 reason → 409。"""
    rid = explain_payload["run_id"]
    client.post("/explain", json=explain_payload)
    # 先到 awaiting_review
    client.post("/confirm", json={"run_id": rid, "action": "submit_for_review"})

    # reject 不带 reason → 409
    resp = client.post(
        "/confirm", json={"run_id": rid, "action": "reject"}
    )
    assert resp.status_code == 409
    assert "reason" in resp.json()["detail"].lower() or "原因" in resp.json()["detail"]

    # reject 带 reason → 200
    resp2 = client.post(
        "/confirm",
        json={"run_id": rid, "action": "reject", "reason": "K=6.4 与临床不符"},
    )
    assert resp2.status_code == 200
    body = resp2.json()
    assert body["next_state"] == "rejected"
    assert body["reason"] == "K=6.4 与临床不符"


def test_confirm_rejects_skip_states(
    client: TestClient, explain_payload: Dict[str, Any]
) -> None:
    """draft 直接 confirm（跳级）→ 409。"""
    rid = explain_payload["run_id"]
    client.post("/explain", json=explain_payload)

    # draft → confirm 跳级禁止
    resp = client.post(
        "/confirm", json={"run_id": rid, "action": "confirm"}
    )
    assert resp.status_code == 409
    assert "非法状态迁移" in resp.json()["detail"] or "draft" in resp.json()["detail"]


def test_confirm_rejects_unknown_action(
    client: TestClient, explain_payload: Dict[str, Any]
) -> None:
    """未知 action → 409。"""
    rid = explain_payload["run_id"]
    client.post("/explain", json=explain_payload)
    resp = client.post(
        "/confirm", json={"run_id": rid, "action": "bogus_action"}
    )
    assert resp.status_code == 409


def test_confirm_writes_audit_log(
    client: TestClient, explain_payload: Dict[str, Any], project_root: Path
) -> None:
    """state_change 事件写入审计 JSONL。"""
    rid = explain_payload["run_id"]
    client.post("/explain", json=explain_payload)
    client.post("/confirm", json={"run_id": rid, "action": "submit_for_review"})

    # 审计文件应至少含 explain 4 条 + state_change 1 条
    audit_log = project_root / "logs" / "api_audit.jsonl"
    assert audit_log.exists()
    lines = [
        l for l in audit_log.read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    state_change_lines = [
        l for l in lines if '"state_change"' in l and '"submit_for_review"' in l
    ]
    assert len(state_change_lines) >= 1


# ---------------------------------------------------------------------------
# GET /state/{run_id}
# ---------------------------------------------------------------------------


def test_get_state_returns_history(
    client: TestClient, explain_payload: Dict[str, Any]
) -> None:
    """GET /state/{run_id} 返回 transition 历史。"""
    rid = explain_payload["run_id"]
    client.post("/explain", json=explain_payload)
    client.post("/confirm", json={"run_id": rid, "action": "submit_for_review"})
    client.post("/confirm", json={"run_id": rid, "action": "confirm"})

    resp = client.get(f"/state/{rid}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["state"] == "confirmed"
    assert len(body["transitions"]) == 2
    assert body["transitions"][0]["action"] == "submit_for_review"
    assert body["transitions"][1]["action"] == "confirm"


# ---------------------------------------------------------------------------
# render_json / render_markdown 单元测试
# ---------------------------------------------------------------------------


def test_render_json_shape_minimal() -> None:
    """render_json 用最小 dict 也能产出规范形状。"""
    report = {"run_id": "r1", "rule_hits": [], "warnings": []}
    out = render_json(report)
    assert out["run_id"] == "r1"
    assert out["state"] == "draft"
    assert isinstance(out["rule_hits"], list)
    assert isinstance(out["similar_cases"], dict)
    assert isinstance(out["warnings"], list)


def test_render_json_missing_run_id_raises() -> None:
    """render_json 缺 run_id → ValueError。"""
    with pytest.raises(ValueError):
        render_json({"rule_hits": []})


def test_render_markdown_includes_sections() -> None:
    """render_markdown 输出含异常项 / 相似病例 / 处置综述 / 警告。"""
    report = {
        "run_id": "r2",
        "input_path": "samples/fixtures/lis_export.csv",
        "rule_version": "v4",
        "state": "draft",
        "summary": {"summary_text": None, "summary_status": "degraded"},
        "rule_hits": [
            {
                "rule_id": "R-CRIT-K-001",
                "specimen_id": "SP-2025-0001",
                "severity": "critical",
                "evidence_text": "K=6.4 mmol/L",
                "evidence_line_no": 2,
            }
        ],
        "similar_cases": {
            "SP-2025-0001": [
                {
                    "specimen_id": "SP-H007",
                    "distance": 0.42,
                    "contributing_items": [
                        {"code": "K", "z_score": 2.5},
                    ],
                }
            ]
        },
        "kg_info": {
            "n_input": 1,
            "n_kept": 1,
            "subgraph_n_entities": 4,
            "subgraph_n_triples": 3,
        },
        "warnings": [],
    }
    md = render_markdown(report)
    assert "run_id=r2" in md
    assert "R-CRIT-K-001" in md
    assert "证据行号 2" in md
    assert "SP-H007" in md
    assert "distance=0.420" in md
    assert "知识图谱过滤" in md
    assert "处置综述" in md
    assert "未生成" in md  # summary_text=None


def test_render_markdown_includes_warning_section() -> None:
    """warnings 非空时输出「警告」章节。"""
    report = {
        "run_id": "r3",
        "warnings": [
            {
                "field": "similarity_data_sparse",
                "specimen_id": "SP-X",
                "rule_id": "",
                "message": "数据稀疏",
            }
        ],
        "rule_hits": [],
        "similar_cases": {},
    }
    md = render_markdown(report)
    assert "警告" in md
    assert "similarity_data_sparse" in md


# ---------------------------------------------------------------------------
# 闭环（end-to-end via TestClient）
# ---------------------------------------------------------------------------


def test_end_to_end_explain_get_report_confirm(
    client: TestClient, explain_payload: Dict[str, Any]
) -> None:
    """完整闭环：explain → get report JSON → submit_for_review → confirm → get state。"""
    rid = explain_payload["run_id"]

    # 1. explain
    r1 = client.post("/explain", json=explain_payload)
    assert r1.status_code == 200
    assert r1.json()["state"] == "draft"

    # 2. get report JSON
    r2 = client.get(f"/report/{rid}")
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["run_id"] == rid
    assert body2["state"] == "draft"
    assert "rule_hits" in body2

    # 3. submit_for_review
    r3 = client.post(
        "/confirm", json={"run_id": rid, "action": "submit_for_review"}
    )
    assert r3.status_code == 200
    assert r3.json()["next_state"] == "awaiting_review"

    # 4. confirm
    r4 = client.post(
        "/confirm", json={"run_id": rid, "action": "confirm"}
    )
    assert r4.status_code == 200
    assert r4.json()["next_state"] == "confirmed"

    # 5. get state
    r5 = client.get(f"/state/{rid}")
    assert r5.status_code == 200
    state = r5.json()
    assert state["state"] == "confirmed"
    assert len(state["transitions"]) == 2


# ---------------------------------------------------------------------------
# GET /rules · /field-map · /kg — 元数据查询（task 34）
# ---------------------------------------------------------------------------


def test_get_rules_returns_versioned_list(client: TestClient) -> None:
    """GET /rules → 规则版本 + 每条规则摘要（信息科不读 YAML 也能查）。"""
    resp = client.get("/rules")
    assert resp.status_code == 200, resp.text
    body = resp.json()

    # 版本信息
    assert body["version"], "主版本号不应为空"
    assert isinstance(body["versions"], list) and body["versions"]
    assert body["version"] in body["versions"]

    # 规则条目：critical + abnormal 各 ≥5 条
    assert body["n_rules"] >= 10, body["n_rules"]
    assert body["n_rules"] == len(body["rules"])

    # loaded_from 为相对项目根的短路径（不泄露本机绝对目录）
    assert body["loaded_from"]
    for p in body["loaded_from"]:
        assert not p.startswith("/"), p
        assert p.startswith("data/rules/"), p

    # 每条规则摘要字段齐全
    for rule in body["rules"]:
        assert rule["rule_id"]
        assert isinstance(rule["items"], list)
        assert rule["severity"] in ("critical", "abnormal", "info")
        assert rule["version"]
        assert "condition" in rule
        assert "evidence_template" in rule

    # severity_counts 与 rules 一致
    counted: Dict[str, int] = {}
    for rule in body["rules"]:
        counted[rule["severity"]] = counted.get(rule["severity"], 0) + 1
    assert body["severity_counts"] == counted

    # 至少含一条危急规则
    assert counted.get("critical", 0) >= 1


def test_get_rules_explicit_paths(client: TestClient) -> None:
    """GET /rules?paths=... → 只加载指定 YAML；条目数少于全量。"""
    full = client.get("/rules").json()
    only_critical = client.get("/rules", params={"paths": "data/rules/critical.yaml"})
    assert only_critical.status_code == 200
    body = only_critical.json()
    assert body["loaded_from"] == ["data/rules/critical.yaml"]
    assert 0 < body["n_rules"] < full["n_rules"]
    assert all(r["severity"] == "critical" for r in body["rules"])


def test_get_rules_missing_file_returns_404(client: TestClient) -> None:
    """指定不存在的规则文件 → 404，不静默返回空列表。"""
    resp = client.get("/rules", params={"paths": "data/rules/nope.yaml"})
    assert resp.status_code == 404
    assert "不存在" in resp.json()["detail"]


def test_get_field_map_returns_aliases(client: TestClient) -> None:
    """GET /field-map → 内部字段 ← LIS 别名清单（default 档）。"""
    resp = client.get("/field-map")
    assert resp.status_code == 200, resp.text
    body = resp.json()

    assert body["vendor"] == "default"
    assert body["loaded_from"] == "data/lis_field_map.yaml"
    assert body["n_aliases"] > 0

    # 六个内部必填字段全部有别名声明，且 required=True
    required = set(body["required_fields"])
    assert required == {
        "encounter_id",
        "patient_id",
        "specimen_id",
        "collect_time",
        "report_time",
        "items_json",
    }
    by_field = {m["internal_field"]: m for m in body["mappings"]}
    for f in required:
        assert f in by_field, f
        assert by_field[f]["required"] is True
        assert by_field[f]["lis_fields"], f

    # 别名总数与 n_aliases 一致（alias_index 反查表无遗漏）
    assert sum(len(m["lis_fields"]) for m in body["mappings"]) == body["n_aliases"]

    # 必填字段排在前（按 required_fields 顺序）
    assert [m["internal_field"] for m in body["mappings"]][: len(required)] == body[
        "required_fields"
    ]

    # 可选厂商列表可发现（供 ?vendor= 使用）
    assert body["available_vendors"], "应至少声明一个 vendor 节点"


def test_get_field_map_vendor_adds_aliases(client: TestClient) -> None:
    """GET /field-map?vendor=LIS-A → 厂商别名叠加在 default 之上。"""
    default_body = client.get("/field-map").json()
    vendors = default_body["available_vendors"]
    vendor = vendors[0]

    resp = client.get("/field-map", params={"vendor": vendor})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["vendor"] == vendor
    assert body["description"], "厂商节点应带人类可读描述"
    # 厂商别名是 default 的超集（field_aliases 覆盖 / 追加）
    assert body["n_aliases"] >= default_body["n_aliases"]


def test_get_field_map_unknown_vendor_returns_404(client: TestClient) -> None:
    """未声明的厂商 → 404，并提示可选值。"""
    resp = client.get("/field-map", params={"vendor": "LIS-NOPE"})
    assert resp.status_code == 404
    detail = resp.json()["detail"]
    assert "LIS-NOPE" in detail
    assert "default" in detail


def test_get_kg_returns_summary(client: TestClient) -> None:
    """GET /kg → 节点 / 边 / 关系统计 + 样例三元组。"""
    resp = client.get("/kg")
    assert resp.status_code == 200, resp.text
    body = resp.json()

    assert body["loaded_from"] == "data/kg/lab_kg.csv"
    assert body["n_edges"] >= 20, body["n_edges"]
    assert body["n_nodes"] >= 2
    assert body["n_relations"] >= 1

    # relation_counts 求和 == n_edges
    assert sum(body["relation_counts"].values()) == body["n_edges"]
    assert body["n_relations"] == len(body["relation_counts"])

    # 默认返回 5 条样例三元组，字段为 head/relation/tail
    assert len(body["sample_triples"]) == 5
    for t in body["sample_triples"]:
        assert set(t) == {"head", "relation", "tail"}
        assert t["head"] and t["relation"] and t["tail"]

    # 关系类型含临床语义（treat_with / has_finding 等）
    assert any(
        r in body["relation_counts"] for r in ("has_finding", "treat_with")
    ), body["relation_counts"]


def test_get_kg_sample_param_clamped(client: TestClient) -> None:
    """?sample= 控制样例条数；越界值被夹到 [1, 50]。"""
    total = client.get("/kg").json()["n_edges"]
    assert len(client.get("/kg", params={"sample": 2}).json()["sample_triples"]) == 2
    # 0 → 夹到 1
    assert len(client.get("/kg", params={"sample": 0}).json()["sample_triples"]) == 1
    # 超过总边数 → 返回全部（不报错）
    big = client.get("/kg", params={"sample": 999}).json()["sample_triples"]
    assert len(big) == min(total, 50)


def test_get_kg_missing_file_returns_404(client: TestClient) -> None:
    """指定不存在的 KG 文件 → 404，不返回空图。"""
    resp = client.get("/kg", params={"path": "data/kg/nope.csv"})
    assert resp.status_code == 404
    assert "不存在" in resp.json()["detail"]


def test_metadata_endpoints_do_not_touch_state(
    client: TestClient, explain_payload: Dict[str, Any]
) -> None:
    """元数据端点为只读：调用后 run 的 state 不变（不推进业务状态）。"""
    rid = explain_payload["run_id"]
    client.post("/explain", json=explain_payload)
    before = client.get(f"/state/{rid}").json()

    client.get("/rules")
    client.get("/field-map")
    client.get("/kg")

    after = client.get(f"/state/{rid}").json()
    assert after == before
    assert after["state"] == "draft"
