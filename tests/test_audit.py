"""Audit log + audit package tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from lab_report_explainer.audit import (  # noqa: E402
    AuditManifest,
    AuditRecord,
    export_audit_pkg,
    filter_by_run_id,
    hash_input,
    read_audit_log,
    verify_audit_pkg,
    write_audit,
)


# ---------------------------------------------------------------------------
# hash_input
# ---------------------------------------------------------------------------


def test_hash_input_string_is_stable() -> None:
    """同一字符串两次 hash 一致；不同字符串 hash 不同。"""
    h1 = hash_input("hello world")
    h2 = hash_input("hello world")
    h3 = hash_input("hello WORLD")
    assert h1 == h2
    assert h1 != h3
    # SHA-256 → 64 位 hex
    assert len(h1) == 64


def test_hash_input_bytes_equivalent_to_string() -> None:
    """bytes 与对应字符串 hash 一致。"""
    assert hash_input(b"hello") == hash_input("hello")


def test_hash_input_dict_is_key_order_invariant() -> None:
    """dict 字段顺序无关（sort_keys=True 保证）。"""
    d1 = {"a": 1, "b": 2, "c": 3}
    d2 = {"c": 3, "b": 2, "a": 1}
    assert hash_input(d1) == hash_input(d2)


def test_hash_input_list_is_stable() -> None:
    """list 序列化稳定（按 list 顺序）。"""
    h1 = hash_input([1, 2, 3])
    h2 = hash_input([1, 2, 3])
    h3 = hash_input([3, 2, 1])
    assert h1 == h2
    assert h1 != h3


def test_hash_input_nested_dict() -> None:
    """嵌套 dict 仍 key-order-invariant。"""
    d1 = {"x": {"a": 1, "b": 2}}
    d2 = {"x": {"b": 2, "a": 1}}
    assert hash_input(d1) == hash_input(d2)


# ---------------------------------------------------------------------------
# write_audit
# ---------------------------------------------------------------------------


def test_write_audit_appends(tmp_path: Path) -> None:
    """多次 write_audit 应追加而非覆盖。"""
    log = tmp_path / "audit.jsonl"
    write_audit("pipeline_start", "run-001", {"input": "x"}, audit_log=log)
    write_audit("rule_hit", "run-001", {"rule_id": "R-CRIT-K-001"}, audit_log=log)

    lines = log.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2
    obj0 = json.loads(lines[0])
    obj1 = json.loads(lines[1])
    assert obj0["event"] == "pipeline_start"
    assert obj0["run_id"] == "run-001"
    assert obj1["event"] == "rule_hit"


def test_write_audit_creates_parent_dir(tmp_path: Path) -> None:
    """parent 目录不存在时应自动创建。"""
    log = tmp_path / "deep" / "nested" / "audit.jsonl"
    write_audit("test_event", "run-x", audit_log=log)
    assert log.exists()


def test_write_audit_full_record(tmp_path: Path) -> None:
    """全字段记录应正确序列化。"""
    log = tmp_path / "audit.jsonl"
    rec = write_audit(
        "state_change",
        "run-002",
        payload={"x": 1},
        input_hash="abc123",
        rule_version="v4",
        model_provider="openai-compatible",
        state_change={"previous": "draft", "next": "awaiting_review", "action": "submit_for_review", "reason": None},
        audit_log=log,
    )
    assert isinstance(rec, AuditRecord)
    obj = json.loads(log.read_text(encoding="utf-8").strip())
    assert obj["input_hash"] == "abc123"
    assert obj["rule_version"] == "v4"
    assert obj["model_provider"] == "openai-compatible"
    assert obj["state_change"]["next"] == "awaiting_review"


def test_write_audit_returns_audit_record(tmp_path: Path) -> None:
    """返回值应为 AuditRecord，含全部字段。"""
    log = tmp_path / "audit.jsonl"
    rec = write_audit(
        "model_call",
        "run-003",
        payload={"model": "gpt-4"},
        model_provider="openai-compatible",
        audit_log=log,
    )
    assert rec.event == "model_call"
    assert rec.run_id == "run-003"
    assert rec.payload == {"model": "gpt-4"}
    assert rec.model_provider == "openai-compatible"
    assert rec.timestamp  # ISO 字符串非空


# ---------------------------------------------------------------------------
# read_audit_log / filter_by_run_id
# ---------------------------------------------------------------------------


def test_read_audit_log_empty_file(tmp_path: Path) -> None:
    """空文件 / 不存在 → 返回空列表（不抛异常）。"""
    log = tmp_path / "audit.jsonl"
    assert read_audit_log(audit_log=log) == []
    assert read_audit_log(audit_log=tmp_path / "nonexistent.jsonl") == []


def test_read_audit_log_skips_blank_lines(tmp_path: Path) -> None:
    """空行应被跳过。"""
    log = tmp_path / "audit.jsonl"
    log.write_text(
        json.dumps({"timestamp": "t1", "run_id": "r1", "event": "e1"}) + "\n"
        + "\n"
        + json.dumps({"timestamp": "t2", "run_id": "r1", "event": "e2"}) + "\n",
        encoding="utf-8",
    )
    recs = read_audit_log(audit_log=log)
    assert len(recs) == 2


def test_read_audit_log_invalid_json_raises(tmp_path: Path) -> None:
    """非法 JSON 行应抛 ValueError（便于运维发现审计损坏）。"""
    log = tmp_path / "audit.jsonl"
    log.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_audit_log(audit_log=log)


def test_filter_by_run_id(tmp_path: Path) -> None:
    """按 run_id 过滤应只返回匹配记录。"""
    log = tmp_path / "audit.jsonl"
    write_audit("a", "run-A", audit_log=log)
    write_audit("a", "run-B", audit_log=log)
    write_audit("b", "run-A", audit_log=log)

    a_records = filter_by_run_id("run-A", audit_log=log)
    b_records = filter_by_run_id("run-B", audit_log=log)
    assert len(a_records) == 2
    assert len(b_records) == 1
    assert all(r.run_id == "run-A" for r in a_records)


# ---------------------------------------------------------------------------
# export_audit_pkg
# ---------------------------------------------------------------------------


def test_export_audit_pkg_contains_manifest(tmp_path: Path) -> None:
    """导出包应包含 audit.jsonl + manifest.json + rules_hash.txt。"""
    log = tmp_path / "audit.jsonl"
    pkg_root = tmp_path / "audit_pkg"

    write_audit(
        "pipeline_start", "run-export-1",
        input_hash="in-hash-1", rule_version="v4",
        model_provider="openai-compatible",
        audit_log=log,
    )
    write_audit(
        "rule_hit", "run-export-1",
        payload={"rule_id": "R-CRIT-K-001"},
        audit_log=log,
    )
    write_audit(
        "pipeline_end", "run-export-1",
        audit_log=log,
    )

    pkg_dir = export_audit_pkg(
        pkg_root, "run-export-1", audit_log=log,
        summary="ok",
    )
    assert pkg_dir == pkg_root / "run-export-1"
    assert (pkg_dir / "audit.jsonl").exists()
    assert (pkg_dir / "manifest.json").exists()
    assert (pkg_dir / "rules_hash.txt").exists()

    # manifest 内容校验
    manifest_obj = json.loads((pkg_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_obj["run_id"] == "run-export-1"
    assert manifest_obj["record_count"] == 3
    assert manifest_obj["input_hash"] == "in-hash-1"
    assert manifest_obj["rule_version"] == "v4"
    assert manifest_obj["model_provider"] == "openai-compatible"
    assert manifest_obj["summary"] == "ok"
    assert manifest_obj["start_time"]  # 非空
    assert manifest_obj["end_time"]    # 非空


def test_export_audit_pkg_only_includes_target_run(tmp_path: Path) -> None:
    """导出包只含目标 run_id 的记录；其它 run 不混入。"""
    log = tmp_path / "audit.jsonl"
    pkg_root = tmp_path / "audit_pkg"

    write_audit("a", "run-A", audit_log=log)
    write_audit("a", "run-B", audit_log=log)
    write_audit("b", "run-A", audit_log=log)

    pkg_dir = export_audit_pkg(pkg_root, "run-A", audit_log=log)

    pkg_audit_lines = (pkg_dir / "audit.jsonl").read_text(encoding="utf-8").strip().split("\n")
    assert len(pkg_audit_lines) == 2
    for line in pkg_audit_lines:
        obj = json.loads(line)
        assert obj["run_id"] == "run-A"


def test_export_audit_pkg_empty_log_raises(tmp_path: Path) -> None:
    """审计日志不存在时导出应抛 ValueError。"""
    log = tmp_path / "nonexistent.jsonl"
    pkg_root = tmp_path / "audit_pkg"
    with pytest.raises(ValueError):
        export_audit_pkg(pkg_root, "run-x", audit_log=log)


def test_export_audit_pkg_no_matching_run_raises(tmp_path: Path) -> None:
    """审计日志存在但无指定 run_id 时应抛 ValueError。"""
    log = tmp_path / "audit.jsonl"
    pkg_root = tmp_path / "audit_pkg"
    write_audit("a", "run-other", audit_log=log)
    with pytest.raises(ValueError):
        export_audit_pkg(pkg_root, "run-missing", audit_log=log)


def test_export_audit_pkg_manifest_is_typed(tmp_path: Path) -> None:
    """manifest.json 应能反序列化为 AuditManifest dataclass。"""
    log = tmp_path / "audit.jsonl"
    pkg_root = tmp_path / "audit_pkg"

    write_audit("pipeline_start", "run-mf", audit_log=log)
    write_audit("pipeline_end", "run-mf", audit_log=log)

    pkg_dir = export_audit_pkg(
        pkg_root, "run-mf", audit_log=log,
        summary="ok", extra={"source_path": "/tmp/lis.csv"},
    )
    manifest_obj = json.loads((pkg_dir / "manifest.json").read_text(encoding="utf-8"))
    mf = AuditManifest(**manifest_obj)
    assert mf.run_id == "run-mf"
    assert mf.record_count == 2
    assert mf.extra == {"source_path": "/tmp/lis.csv"}


# ---------------------------------------------------------------------------
# export_audit_pkg input.json / verify_audit_pkg（task 32 扩展）
# ---------------------------------------------------------------------------


def test_export_audit_pkg_includes_input_json(tmp_path: Path) -> None:
    """导出包应包含 input.json（至少含 run_id + input_hash）。"""
    log = tmp_path / "audit.jsonl"
    pkg_root = tmp_path / "audit_pkg"

    write_audit(
        "pipeline_start", "run-input-1",
        input_hash="in-hash-input-1", audit_log=log,
    )
    write_audit("pipeline_end", "run-input-1", audit_log=log)

    pkg_dir = export_audit_pkg(pkg_root, "run-input-1", audit_log=log)
    assert (pkg_dir / "input.json").exists()

    payload = json.loads((pkg_dir / "input.json").read_text(encoding="utf-8"))
    assert payload["run_id"] == "run-input-1"
    assert payload["input_hash"] == "in-hash-input-1"
    assert "original_input" not in payload  # 未传 input_data 时不带原始数据


def test_export_audit_pkg_input_json_with_original_input(tmp_path: Path) -> None:
    """传入 input_data 时 input.json 含 original_input 与 hash 自校。"""
    log = tmp_path / "audit.jsonl"
    pkg_root = tmp_path / "audit_pkg"
    lis_rows = [
        {"specimen_id": "SP-001", "items": {"K": 6.4, "Na": 140}},
        {"specimen_id": "SP-002", "items": {"Glu": 5.2}},
    ]
    expected_hash = hash_input(lis_rows)

    write_audit(
        "pipeline_start", "run-input-2",
        input_hash=expected_hash, audit_log=log,
    )
    write_audit("rule_hit", "run-input-2",
        payload={"rule_id": "R-CRIT-K-001"}, audit_log=log,
    )

    pkg_dir = export_audit_pkg(
        pkg_root, "run-input-2", audit_log=log,
        input_data=lis_rows,
        input_metadata={"source_path": "/tmp/lis.csv", "vendor": "LIS-A"},
    )
    payload = json.loads((pkg_dir / "input.json").read_text(encoding="utf-8"))
    assert payload["run_id"] == "run-input-2"
    assert payload["input_hash"] == expected_hash
    assert payload["original_input"] == lis_rows
    assert payload["original_input_hash"] == expected_hash
    assert payload["metadata"] == {"source_path": "/tmp/lis.csv", "vendor": "LIS-A"}


def test_export_audit_pkg_input_data_hash_mismatch_raises(tmp_path: Path) -> None:
    """input_data hash 与 manifest.input_hash 不一致 → 抛 ValueError。"""
    log = tmp_path / "audit.jsonl"
    pkg_root = tmp_path / "audit_pkg"

    write_audit(
        "pipeline_start", "run-bad-hash",
        input_hash="declared-hash-abc", audit_log=log,
    )
    write_audit("pipeline_end", "run-bad-hash", audit_log=log)

    with pytest.raises(ValueError, match="hash 与 manifest"):
        export_audit_pkg(
            pkg_root, "run-bad-hash", audit_log=log,
            input_data={"some": "different content"},
        )


def test_verify_audit_pkg_passes_for_valid(tmp_path: Path) -> None:
    """合法审计包应通过 verify_audit_pkg 校验。"""
    log = tmp_path / "audit.jsonl"
    pkg_root = tmp_path / "audit_pkg"
    lis_rows = [{"specimen_id": "SP-100", "items": {"K": 5.0}}]
    expected_hash = hash_input(lis_rows)

    write_audit(
        "pipeline_start", "run-verify-ok",
        input_hash=expected_hash, rule_version="v4",
        model_provider="openai-compatible", audit_log=log,
    )
    write_audit(
        "rule_hit", "run-verify-ok",
        payload={"rule_id": "R-CRIT-K-001"}, audit_log=log,
    )
    write_audit("pipeline_end", "run-verify-ok", audit_log=log)

    pkg_dir = export_audit_pkg(
        pkg_root, "run-verify-ok", audit_log=log,
        input_data=lis_rows,
        summary="ok",
    )
    assert verify_audit_pkg(pkg_dir) is True
    # 显式传 expected_run_id / expected_input_hash 也通过
    assert verify_audit_pkg(
        pkg_dir,
        expected_run_id="run-verify-ok",
        expected_input_hash=expected_hash,
    ) is True


def test_verify_audit_pkg_detects_tampered_input(tmp_path: Path) -> None:
    """input.json 被篡改（hash 不一致）→ verify 返回 False。"""
    log = tmp_path / "audit.jsonl"
    pkg_root = tmp_path / "audit_pkg"
    lis_rows = [{"specimen_id": "SP-200", "items": {"K": 6.4}}]
    expected_hash = hash_input(lis_rows)

    write_audit(
        "pipeline_start", "run-tamper",
        input_hash=expected_hash, audit_log=log,
    )
    write_audit("pipeline_end", "run-tamper", audit_log=log)

    pkg_dir = export_audit_pkg(
        pkg_root, "run-tamper", audit_log=log,
        input_data=lis_rows,
    )
    # 篡改 input.json：换 original_input 内容
    input_path = pkg_dir / "input.json"
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    payload["original_input"] = [{"specimen_id": "SP-HACKED", "items": {"K": 99.9}}]
    input_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
    )

    assert verify_audit_pkg(pkg_dir) is False


def test_verify_audit_pkg_detects_missing_manifest(tmp_path: Path) -> None:
    """缺 manifest.json → verify 返回 False。"""
    pkg_dir = tmp_path / "audit_pkg" / "run-empty"
    pkg_dir.mkdir(parents=True)
    assert verify_audit_pkg(pkg_dir) is False


def test_verify_audit_pkg_detects_tampered_audit_run_id(tmp_path: Path) -> None:
    """audit.jsonl 含异 run_id → verify 返回 False。"""
    log = tmp_path / "audit.jsonl"
    pkg_root = tmp_path / "audit_pkg"

    write_audit("pipeline_start", "run-mix", audit_log=log)
    write_audit("a", "run-INTRUDER", audit_log=log)  # 异 run 混入
    write_audit("pipeline_end", "run-mix", audit_log=log)

    pkg_dir = export_audit_pkg(pkg_root, "run-mix", audit_log=log)
    # filter_by_run_id 应已剔除 intruder；但手工追加更稳健
    audit_path = pkg_dir / "audit.jsonl"
    lines = audit_path.read_text(encoding="utf-8").strip().split("\n")
    # 强制注入异 run 记录到导出包
    intruder = json.dumps({"timestamp": "2026-09-08T00:00:00Z", "run_id": "run-INTRUDER", "event": "x"})
    audit_path.write_text("\n".join(lines + [intruder]) + "\n", encoding="utf-8")

    assert verify_audit_pkg(pkg_dir) is False


def test_verify_audit_pkg_detects_corrupt_manifest_json(tmp_path: Path) -> None:
    """manifest.json 损坏（非法 JSON）→ verify 返回 False。"""
    log = tmp_path / "audit.jsonl"
    pkg_root = tmp_path / "audit_pkg"

    write_audit("pipeline_start", "run-corrupt", audit_log=log)
    write_audit("pipeline_end", "run-corrupt", audit_log=log)
    pkg_dir = export_audit_pkg(pkg_root, "run-corrupt", audit_log=log)
    (pkg_dir / "manifest.json").write_text("not json", encoding="utf-8")

    assert verify_audit_pkg(pkg_dir) is False


def test_verify_audit_pkg_detects_missing_expected_run_id(tmp_path: Path) -> None:
    """显式传 expected_run_id 与 manifest.run_id 不一致 → False。"""
    log = tmp_path / "audit.jsonl"
    pkg_root = tmp_path / "audit_pkg"

    write_audit("pipeline_start", "run-real", audit_log=log)
    write_audit("pipeline_end", "run-real", audit_log=log)
    pkg_dir = export_audit_pkg(pkg_root, "run-real", audit_log=log)

    assert verify_audit_pkg(pkg_dir, expected_run_id="run-FAKE") is False


def test_verify_audit_pkg_returns_false_for_nonexistent_dir(tmp_path: Path) -> None:
    """审计包子目录不存在 → verify 返回 False。"""
    assert verify_audit_pkg(tmp_path / "nope") is False


def test_export_audit_pkg_full_layout(tmp_path: Path) -> None:
    """导出包完整目录：audit.jsonl + manifest.json + input.json + rules_hash.txt 四件齐全。"""
    log = tmp_path / "audit.jsonl"
    pkg_root = tmp_path / "audit_pkg"

    write_audit(
        "pipeline_start", "run-full",
        input_hash="in-hash-full", rule_version="v4",
        model_provider="openai-compatible",
        audit_log=log,
    )
    write_audit("rule_hit", "run-full",
        payload={"rule_id": "R-CRIT-K-001"}, audit_log=log,
    )
    write_audit("pipeline_end", "run-full", audit_log=log)

    pkg_dir = export_audit_pkg(pkg_root, "run-full", audit_log=log, summary="ok")
    expected_files = {"audit.jsonl", "manifest.json", "input.json", "rules_hash.txt"}
    actual_files = {p.name for p in pkg_dir.iterdir() if p.is_file()}
    assert expected_files <= actual_files
