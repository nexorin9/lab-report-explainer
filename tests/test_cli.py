"""Tests for CLI entry (cli.py).

Phase 4 Task 13 — 覆盖:
- explain 默认 --dry-run 写 output/report.json + output/report.md
- explain 含危急 K 样本命中规则 R-CRIT-K-001
- replay 对照两版本规则命中差异
- audit-export 打包指定 run_id
- sample-init 生成两个 fixture
- Task 33 — doctor / rule-lint 子命令分级报告 + exit code
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import pytest
from typer.testing import CliRunner

from lab_report_explainer import cli
from lab_report_explainer.cli import app


runner = CliRunner()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _setup_project_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """把项目根解析强制指向 tmp_path 的子目录，并提供最小数据 fixtures。

    Returns
    -------
    Path
        实际项目根（tmp_path/proj）。
    """
    proj = tmp_path / "proj"
    proj.mkdir(parents=True, exist_ok=True)

    # 拷贝项目内置数据：只复制 cli.py 需要的关键文件，避免依赖整个工程
    src_root = Path(__file__).resolve().parent.parent
    # data/
    (proj / "data").mkdir(exist_ok=True)
    for sub, files in {
        "code_maps": ["loinc_zh.csv"],
        "rules": ["critical.yaml", "abnormal.yaml", "units.yaml"],
        "kg": ["lab_kg.csv"],
    }.items():
        (proj / "data" / sub).mkdir(exist_ok=True)
        for fn in files:
            src = src_root / "data" / sub / fn
            if src.exists():
                (proj / "data" / sub / fn).write_bytes(src.read_bytes())
    # 顶层 data/ 下的额外文件（lis_field_map.yaml）
    for top_fn in ("lis_field_map.yaml",):
        src = src_root / "data" / top_fn
        if src.exists():
            (proj / "data" / top_fn).write_bytes(src.read_bytes())
    # broken_examples/ —— task 33 rule-lint 反向测试依赖
    broken_src = src_root / "data" / "rules" / "broken_examples"
    if broken_src.exists() and broken_src.is_dir():
        broken_dst = proj / "data" / "rules" / "broken_examples"
        broken_dst.mkdir(exist_ok=True)
        for f in broken_src.iterdir():
            if f.is_file():
                (broken_dst / f.name).write_bytes(f.read_bytes())
    # samples/fixtures/
    samples = proj / "samples" / "fixtures"
    samples.mkdir(parents=True, exist_ok=True)
    for fn in ("lis_export.csv", "history_pool.csv"):
        src = src_root / "samples" / "fixtures" / fn
        if src.exists():
            (samples / fn).write_bytes(src.read_bytes())

    # 隔离 audit 日志：项目根 logs/audit.jsonl
    (proj / "logs").mkdir(exist_ok=True)
    # .env.example（task 33 doctor 自检依赖）
    env_example_src = src_root / ".env.example"
    if env_example_src.exists():
        (proj / ".env.example").write_bytes(env_example_src.read_bytes())
    monkeypatch.setenv("LABREPORT_PROJECT_ROOT", str(proj))
    return proj


# ---------------------------------------------------------------------------
# sample-init
# ---------------------------------------------------------------------------


def test_sample_init_creates_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``sample-init`` 写 lis_export.csv + history_pool.csv；history_n ≥50。"""
    proj = tmp_path / "proj"
    proj.mkdir(parents=True, exist_ok=True)
    # sample-init 不需要数据文件；只写到 --output-dir
    fixtures_dir = proj / "samples" / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LABREPORT_PROJECT_ROOT", str(proj))
    result = runner.invoke(
        app,
        ["sample-init", "--output-dir", str(fixtures_dir), "--history-n", "60"],
    )
    assert result.exit_code == 0, result.stdout + (result.stderr or "")
    lis_csv = fixtures_dir / "lis_export.csv"
    pool_csv = fixtures_dir / "history_pool.csv"
    assert lis_csv.exists()
    assert pool_csv.exists()
    lis_lines = lis_csv.read_text(encoding="utf-8").strip().splitlines()
    pool_lines = pool_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(lis_lines) >= 2
    assert len(pool_lines) >= 51  # header + ≥50
    # 至少包含危急 K（K=6.4）
    assert "K" in pool_csv.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# explain
# ---------------------------------------------------------------------------


def test_explain_dry_run_creates_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """explain 默认 --dry-run 写 report.json + report.md，含危急 K 命中。"""
    proj = _setup_project_root(tmp_path, monkeypatch)
    output_dir = proj / "output"
    monkeypatch.chdir(proj)
    result = runner.invoke(
        app,
        [
            "explain",
            "--input", str(proj / "samples" / "fixtures" / "lis_export.csv"),
            "--output-dir", str(output_dir),
            "--rule-version", "v4",
            "--top-k", "3",
            "--run-id", "test-explain-001",
        ],
    )
    assert result.exit_code == 0, (result.stdout or "") + (result.stderr or "")
    json_path = output_dir / "report.json"
    md_path = output_dir / "report.md"
    assert json_path.exists()
    assert md_path.exists()
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["run_id"] == "test-explain-001"
    assert report["state"] == "draft"
    assert report["rule_version"] == "v4"
    # 危急 K（SP-2025-0001, K=6.4）应命中 R-CRIT-K-001
    rule_ids = {h["rule_id"] for h in report["rule_hits"]}
    assert "R-CRIT-K-001" in rule_ids
    # 至少一条 rule_hit 来自 SP-2025-0001
    specimens = {h["specimen_id"] for h in report["rule_hits"]}
    assert "SP-2025-0001" in specimens
    # summary 状态默认规则模式（未配置模型网关）→ degraded
    assert report["summary"]["summary_status"] == "degraded"
    # markdown 包含命中说明
    md = md_path.read_text(encoding="utf-8")
    assert "R-CRIT-K-001" in md
    # audit 写入 logs/audit.jsonl
    audit_log = proj / "logs" / "audit.jsonl"
    assert audit_log.exists()
    audit_lines = [
        json.loads(line) for line in audit_log.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    events = {r["event"] for r in audit_lines}
    assert "pipeline_start" in events
    assert "rule_hit" in events
    assert "pipeline_end" in events


def test_explain_missing_input_no_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """输入文件不存在时 explain 不抛异常（仅报告 0 行命中）。"""
    proj = _setup_project_root(tmp_path, monkeypatch)
    output_dir = proj / "output"
    result = runner.invoke(
        app,
        [
            "explain",
            "--input", str(proj / "samples" / "fixtures" / "missing.csv"),
            "--output-dir", str(output_dir),
            "--run-id", "test-missing-001",
        ],
    )
    assert result.exit_code == 0
    report = json.loads((output_dir / "report.json").read_text(encoding="utf-8"))
    assert report["rule_hits"] == []


# ---------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------


def test_replay_diff_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``replay`` 输出 diff.json；两端报告同时生成；命中数差异聚合可量化。"""
    proj = _setup_project_root(tmp_path, monkeypatch)
    output_dir = proj / "output"
    monkeypatch.chdir(proj)
    result = runner.invoke(
        app,
        [
            "replay",
            "--input", str(proj / "samples" / "fixtures" / "lis_export.csv"),
            "--rule-version", "v3",
            "--baseline", "v4",
            "--output-dir", str(output_dir),
            "--top-k", "3",
        ],
    )
    assert result.exit_code == 0, (result.stdout or "") + (result.stderr or "")
    diff_path = output_dir / "diff.json"
    assert diff_path.exists()
    diff = json.loads(diff_path.read_text(encoding="utf-8"))
    assert diff["rule_version"] == "v3"
    assert diff["baseline_version"] == "v4"
    # 两个版本的命中数应都 ≥1（含 R-CRIT-K-001）
    assert diff["count_a"] >= 1
    assert diff["count_b"] >= 1
    # kept/added/removed 都是 list
    assert isinstance(diff["kept"], list)
    assert isinstance(diff["added"], list)
    assert isinstance(diff["removed"], list)
    # 两份报告都已写入
    assert (output_dir / "replay_v3" / "report.json").exists()
    assert (output_dir / "replay_v4" / "report.json").exists()


# ---------------------------------------------------------------------------
# audit-export
# ---------------------------------------------------------------------------


def test_audit_export_single_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """先跑一次 explain 让 logs/audit.jsonl 有内容，再 audit-export 导出指定 run。"""
    proj = _setup_project_root(tmp_path, monkeypatch)
    output_dir = proj / "output"
    monkeypatch.chdir(proj)

    # 先 explain 一次 → audit 落盘
    explain_result = runner.invoke(
        app,
        [
            "explain",
            "--input", str(proj / "samples" / "fixtures" / "lis_export.csv"),
            "--output-dir", str(output_dir),
            "--run-id", "test-audit-run-001",
        ],
    )
    assert explain_result.exit_code == 0

    # audit-export 导出指定 run_id
    pkg_root = proj / "output" / "audit_pkg"
    export_result = runner.invoke(
        app,
        [
            "audit-export",
            "--out", str(pkg_root),
            "--run-id", "test-audit-run-001",
        ],
    )
    assert export_result.exit_code == 0, (export_result.stdout or "") + (export_result.stderr or "")
    pkg_dir = pkg_root / "test-audit-run-001"
    assert (pkg_dir / "audit.jsonl").exists()
    assert (pkg_dir / "manifest.json").exists()
    manifest = json.loads((pkg_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == "test-audit-run-001"
    assert manifest["record_count"] >= 3  # start + rule_hit + end


def test_audit_export_empty_log_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """审计日志不存在时 exit_code=2。"""
    proj = _setup_project_root(tmp_path, monkeypatch)
    monkeypatch.chdir(proj)
    result = runner.invoke(
        app,
        [
            "audit-export",
            "--out", str(proj / "output" / "audit_pkg"),
        ],
    )
    # 缺 audit log 时 exit_code=2
    assert result.exit_code == 2


# ---------------------------------------------------------------------------
# version
# ---------------------------------------------------------------------------


def test_version_outputs_version_string() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "lab-report-explainer" in result.stdout
    assert cli.__version__ in result.stdout


# ---------------------------------------------------------------------------
# doctor (task 33)
# ---------------------------------------------------------------------------


def test_doctor_returns_clean_for_valid_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``doctor`` 在完整项目根（含 data + .env.example）下应 ok=0/warning/error。"""
    proj = _setup_project_root(tmp_path, monkeypatch)
    monkeypatch.chdir(proj)
    result = runner.invoke(
        app,
        ["doctor", "--project-root", str(proj), "--json"],
    )
    assert result.exit_code in (0, 1), (result.stdout or "") + (result.stderr or "")
    payload = json.loads(result.stdout)
    assert payload["project_root"] == str(proj)
    assert payload["overall"] in ("ok", "warning")
    names = {c["name"] for c in payload["checks"]}
    assert "python_version" in names
    assert "pip_packages" in names
    assert "env_example" in names
    assert "data_files" in names
    assert "logs_dir" in names
    # python_version 必过（CI 通常是 3.11+）
    py_check = next(c for c in payload["checks"] if c["name"] == "python_version")
    assert py_check["severity"] == "ok"
    # data_files 在 _setup_project_root 已 copy 应全部可读
    data_check = next(c for c in payload["checks"] if c["name"] == "data_files")
    assert data_check["severity"] == "ok"


def test_doctor_json_output_to_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``doctor --json --output`` 落盘结构化报告。"""
    proj = _setup_project_root(tmp_path, monkeypatch)
    out = proj / "doctor.json"
    result = runner.invoke(
        app,
        ["doctor", "--project-root", str(proj), "--json", "--output", str(out)],
    )
    assert result.exit_code in (0, 1)
    assert out.exists()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert "overall" in payload
    assert "checks" in payload


def test_doctor_missing_env_example_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``doctor`` 在缺 .env.example 时返回 warning。"""
    proj = _setup_project_root(tmp_path, monkeypatch)
    env_example = proj / ".env.example"
    if env_example.exists():
        env_example.unlink()
    monkeypatch.chdir(proj)
    result = runner.invoke(
        app,
        ["doctor", "--project-root", str(proj), "--json"],
    )
    # 缺 .env.example → error（exit 2）
    assert result.exit_code == 2, (result.stdout or "") + (result.stderr or "")
    payload = json.loads(result.stdout)
    env_check = next(c for c in payload["checks"] if c["name"] == "env_example")
    assert env_check["severity"] == "error"


def test_doctor_missing_data_files_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``doctor`` 在缺关键数据文件时返回 error。"""
    proj = _setup_project_root(tmp_path, monkeypatch)
    # 删除 LOINC 文件触发 error
    loinc = proj / "data" / "code_maps" / "loinc_zh.csv"
    if loinc.exists():
        loinc.unlink()
    monkeypatch.chdir(proj)
    result = runner.invoke(
        app,
        ["doctor", "--project-root", str(proj), "--json"],
    )
    assert result.exit_code == 2
    payload = json.loads(result.stdout)
    data_check = next(c for c in payload["checks"] if c["name"] == "data_files")
    assert data_check["severity"] == "error"
    assert "loinc_zh.csv" in data_check["message"]


# ---------------------------------------------------------------------------
# rule-lint (task 33)
# ---------------------------------------------------------------------------


def test_rule_lint_outputs_clean_for_valid_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``rule-lint`` 对 critical.yaml + abnormal.yaml 跑；默认应无 error。"""
    proj = _setup_project_root(tmp_path, monkeypatch)
    monkeypatch.chdir(proj)
    result = runner.invoke(
        app,
        [
            "rule-lint",
            "--rule", str(proj / "data" / "rules" / "critical.yaml"),
            "--rule", str(proj / "data" / "rules" / "abnormal.yaml"),
            "--code-map", str(proj / "data" / "code_maps" / "loinc_zh.csv"),
            "--json",
        ],
    )
    assert result.exit_code in (0, 1, 2, 3), (result.stdout or "") + (result.stderr or "")
    payload = json.loads(result.stdout)
    # 默认规则可能含 warning（description 空 / template 不完整），但不应 error
    assert payload["counts"]["error"] == 0, payload
    assert payload["overall_severity"] in ("ok", "warning", "info")


def test_rule_lint_detects_broken_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``rule-lint --include-broken`` 识别故意写错的规则（task 20 broken_examples）。"""
    proj = _setup_project_root(tmp_path, monkeypatch)
    monkeypatch.chdir(proj)
    result = runner.invoke(
        app,
        [
            "rule-lint",
            "--include-broken",
            "--code-map", str(proj / "data" / "code_maps" / "loinc_zh.csv"),
            "--json",
        ],
    )
    # 故意写错应触发 error → exit 3
    assert result.exit_code == 3, (result.stdout or "") + (result.stderr or "")
    payload = json.loads(result.stdout)
    codes = {i["code"] for i in payload["issues"]}
    # broken_examples 含 ITEM_NOT_IN_CODE_MAP / CONDITION_SYNTAX / ITEMS_EMPTY 等
    assert any(c.startswith("ITEM_") or c.startswith("CONDITION_") for c in codes)


def test_rule_lint_missing_rule_path_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``rule-lint --rule <不存在>`` 输出 warning 级 issue，不抛异常。"""
    proj = _setup_project_root(tmp_path, monkeypatch)
    monkeypatch.chdir(proj)
    result = runner.invoke(
        app,
        [
            "rule-lint",
            "--rule", str(proj / "data" / "rules" / "does_not_exist.yaml"),
            "--json",
        ],
    )
    # 仅 RULE_FILE_MISSING → warning → exit 2
    assert result.exit_code in (1, 2), (result.stdout or "") + (result.stderr or "")
    payload = json.loads(result.stdout)
    codes = {i["code"] for i in payload["issues"]}
    assert "RULE_FILE_MISSING" in codes


def test_rule_lint_human_readable_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``rule-lint`` 默认人类可读输出含 severity 分组。"""
    proj = _setup_project_root(tmp_path, monkeypatch)
    monkeypatch.chdir(proj)
    result = runner.invoke(
        app,
        [
            "rule-lint",
            "--include-broken",
            "--code-map", str(proj / "data" / "code_maps" / "loinc_zh.csv"),
        ],
    )
    assert result.exit_code == 3
    out = result.stdout
    assert "[rule-lint]" in out
    assert "error" in out


def test_rule_lint_output_to_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``rule-lint --output`` 落盘 JSON 报告。"""
    proj = _setup_project_root(tmp_path, monkeypatch)
    out = proj / "lint.json"
    result = runner.invoke(
        app,
        [
            "rule-lint",
            "--include-broken",
            "--code-map", str(proj / "data" / "code_maps" / "loinc_zh.csv"),
            "--output", str(out),
        ],
    )
    assert result.exit_code == 3
    assert out.exists()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["include_broken"] is True
    assert payload["counts"]["error"] > 0