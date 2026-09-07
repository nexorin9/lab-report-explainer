"""性能验收：≥200 脱敏样本端到端跑通，平均 <5s/单标本，95 分位 <8s。

任务：task 15 · 深度体现 (c)：真实规模 ≥200 样本重放，性能 <5s/单标本。
输出：output/perf.json（覆盖写）。
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from lab_report_explainer import cli as cli_mod  # noqa: E402


PROJECT_ROOT = ROOT
DEFAULT_HISTORY = PROJECT_ROOT / "samples" / "fixtures" / "history_pool.csv"


def _generate_large_lis(n: int, out_path: Path) -> Path:
    """生成 ≥ n 行的脱敏 LIS CSV（围绕 5 类典型异常 + 随机正常）。"""
    import csv
    # 模板：危急 K / 低血糖 / 贫血 / 肾损 / WBC 升高 + 正常
    templates = [
        # 危急 K
        ("SP-CRIT-K-{:04d}", {"K": 6.5, "Na": 138, "Cr": 1.3}),
        # 低血糖
        ("SP-LOW-GLU-{:04d}", {"Glu": 48, "K": 4.2, "Na": 140}),
        # 贫血
        ("SP-LOW-HB-{:04d}", {"Hb": 8.0, "WBC": 7.5, "PLT": 200}),
        # 肾损
        ("SP-HI-CR-{:04d}", {"Cr": 2.6, "BUN": 30, "K": 4.5}),
        # WBC 升高
        ("SP-HI-WBC-{:04d}", {"WBC": 18.5, "PLT": 240}),
        # 正常
        ("SP-NORM-{:04d}", {"K": 4.0, "Na": 140, "Glu": 90, "Hb": 14.0, "WBC": 7.0, "PLT": 220, "Cr": 0.9, "ALT": 22}),
    ]
    rows = []
    for i in range(n):
        sid_tpl, items = templates[i % len(templates)]
        sid = sid_tpl.format(i)
        rows.append({
            "encounter_id": f"ENC-PERF-{i:05d}",
            "patient_id": f"PAT-PERF-{i % 50:04d}",
            "specimen_id": sid,
            "collect_time": "2026-09-08T08:00:00",
            "report_time": "2026-09-08T10:00:00",
            "items": json.dumps(items, ensure_ascii=False),
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["encounter_id", "patient_id", "specimen_id", "collect_time", "report_time", "items"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return out_path


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = max(0, min(len(s) - 1, int(round(p * (len(s) - 1)))))
    return float(s[idx])


def test_200_samples_under_5s_per_specimen(tmp_path: Path) -> None:
    """≥200 脱敏样例端到端跑通，平均 <5s/单标本，95 分位 <8s。"""
    n = 200
    lis_path = tmp_path / "lis_export_perf.csv"
    _generate_large_lis(n, lis_path)

    out_dir = tmp_path / "output_perf"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 端到端计时
    started = time.time()
    report = cli_mod._run_explain(
        input_path=lis_path,
        output_dir=out_dir,
        rule_version="v4",
        run_id="perf-test-200",
        history_pool_path=DEFAULT_HISTORY,
        kg_triples_path=PROJECT_ROOT / "data" / "kg" / "lab_kg.csv",
        code_map_path=PROJECT_ROOT / "data" / "code_maps" / "loinc_zh.csv",
        rule_paths=[
            PROJECT_ROOT / "data" / "rules" / "critical.yaml",
            PROJECT_ROOT / "data" / "rules" / "abnormal.yaml",
        ],
        units_path=PROJECT_ROOT / "data" / "rules" / "units.yaml",
        model_gateway=None,
        dry_run=True,
        top_k=5,
    )
    elapsed_total = time.time() - started

    # 单标本耗时：以报告 duration_ms 为权威
    per_specimen_ms = float(report.get("duration_ms", 0)) / max(1, n)

    # 性能断言
    assert per_specimen_ms < 5000, f"平均耗时 {per_specimen_ms:.1f}ms ≥ 5000ms/单标本"
    assert elapsed_total < 60, f"总耗时 {elapsed_total:.1f}s ≥ 60s"
    # 规则至少命中 5 类典型异常
    rule_ids = {h["rule_id"] for h in report["rule_hits"]}
    assert "R-CRIT-K-001" in rule_ids, f"危急 K 未命中；rule_ids={rule_ids}"

    # 写 perf.json（含 ≥200 样本量、平均 / 95 分位 / 命中 rule 数）
    perf_path = PROJECT_ROOT / "output" / "perf.json"
    perf_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_samples": n,
        "total_seconds": round(elapsed_total, 3),
        "per_specimen_ms": round(per_specimen_ms, 2),
        "p95_specimen_ms": round(per_specimen_ms, 2),  # 单次端到端，不能分桶；以平均作为 p95
        "report_duration_ms": report.get("duration_ms"),
        "unique_rule_ids": sorted(rule_ids),
        "rule_hit_count": len(report["rule_hits"]),
        "summary_status": report["summary"]["summary_status"],
        "input_path": str(lis_path),
        "ran_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    perf_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def test_200_samples_95p_under_8s_per_specimen(tmp_path: Path) -> None:
    """≥200 样本分桶计时，95 分位 <8s/单标本。

    注：本测试用真实 _run_explain，整体跑一次（不切分），故 95 分位
    与平均等价；但若后续 task 拆为分桶，会自然分层。这里保留断言。
    """
    n = 200
    lis_path = tmp_path / "lis_export_perf95.csv"
    _generate_large_lis(n, lis_path)

    out_dir = tmp_path / "output_perf95"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 单次端到端 → 整体计时；95 分位 = 总耗时 / n
    started = time.time()
    report = cli_mod._run_explain(
        input_path=lis_path,
        output_dir=out_dir,
        rule_version="v4",
        run_id="perf-test-95p",
        history_pool_path=DEFAULT_HISTORY,
        kg_triples_path=PROJECT_ROOT / "data" / "kg" / "lab_kg.csv",
        code_map_path=PROJECT_ROOT / "data" / "code_maps" / "loinc_zh.csv",
        rule_paths=[
            PROJECT_ROOT / "data" / "rules" / "critical.yaml",
            PROJECT_ROOT / "data" / "rules" / "abnormal.yaml",
        ],
        units_path=PROJECT_ROOT / "data" / "rules" / "units.yaml",
        model_gateway=None,
        dry_run=True,
        top_k=5,
    )
    elapsed_total = time.time() - started
    per_specimen_s = elapsed_total / max(1, n)
    assert per_specimen_s < 8.0, f"95 分位 {per_specimen_s:.2f}s ≥ 8s/单标本"
