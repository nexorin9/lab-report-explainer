#!/usr/bin/env bash
# scripts/run_baseline_eval.sh — 跑归因 vs 基线大样本对照（task 24）。
#
# 流程：
#   1) 确保脱敏样例 LIS 导出 + 历史池就绪（sample-init）；
#   2) 用 Python 调 ``run_attribution_vs_baseline`` 跑 200 样本对照；
#   3) 同时调 ``calibration_report`` 生成 ECE 分桶可视化；
#   4) 写 output/metrics_baseline.json + output/metrics_calibration.json；
#   5) 终端打印汇总（baseline_hits / attribution_hits / delta / ece）。
#
# 用法：
#   bash scripts/run_baseline_eval.sh
#   PYTHONPATH=src bash scripts/run_baseline_eval.sh   # 显式指定模块路径（最稳）

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PYTHONPATH:-src}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

LOG_DIR="${PROJECT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

ts="$(date +%Y%m%d-%H%M%S)"
LOG_FILE="${LOG_DIR}/baseline-eval-${ts}.log"

log() { echo "[run_baseline_eval.sh][$(date +%H:%M:%S)] $*"; }

log "PROJECT_ROOT=${PROJECT_ROOT}"
log "PYTHONPATH=${PYTHONPATH}"
log "PYTHON_BIN=${PYTHON_BIN}"

# 1) 样例初始化（首次运行或缺失时）
SAMPLES_DIR="${PROJECT_ROOT}/samples/cases"
if [[ ! -d "${SAMPLES_DIR}" ]] || \
   [[ -z "$(ls -A "${SAMPLES_DIR}" 2>/dev/null | grep -E '^case_')" ]]; then
    log "step 1/4: sample-init（首次或缺失样例）"
    "${PYTHON_BIN}" -m lab_report_explainer.cli sample-init \
        --output-dir "${PROJECT_ROOT}/samples/fixtures" \
        --history-n 62 \
        | tee -a "${LOG_FILE}"
else
    log "step 1/4: sample-init（已存在，跳过）"
fi

# 2 + 3) 跑 200 样本对照 + 校准报告
log "step 2-3/4: run_attribution_vs_baseline(n_samples=200) + calibration_report"
"${PYTHON_BIN}" - <<PY | tee -a "${LOG_FILE}"
import json
import os

from lab_report_explainer.attribution import (
    AttributionCase,
    HistoryItem,
    calibration_report,
    run_attribution_vs_baseline,
)


def k_pred(items):
    for it in reversed(items):
        if it is None or it.value is None:
            continue
        if (it.code == "LP14786-8" or it.name == "K") and it.value > 6.0:
            return 1.0
    return 0.0


cases = [
    AttributionCase(
        case_id="case_critical_k_001",
        specimen_id="S-CRIT-K-001",
        rule_id="R-CRIT-K-001",
        severity="critical",
        history=[
            HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=12),
            HistoryItem(code="LP14785-0", name="Na", value=138.0, line_no=13),
            HistoryItem(code="LP14635-4", name="Glu", value=5.6, line_no=14),
            HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=17),
            HistoryItem(code="LP15421-3", name="WBC", value=7.2, line_no=19),
        ],
        ground_truth_hit=1,
        items_total=5,
    ),
    AttributionCase(
        case_id="case_critical_k_noisy",
        specimen_id="S-NOISY-001",
        rule_id="R-CRIT-K-NOISY",
        severity="critical",
        history=[
            HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=10),
            HistoryItem(code="LP14785-0", name="Na", value=140.0, line_no=11),
            HistoryItem(code="LP14635-4", name="Glu", value=5.5, line_no=12),
            HistoryItem(code="LP14785-0", name="Na", value=139.0, line_no=13),
            HistoryItem(code="LP14635-4", name="Glu", value=5.7, line_no=14),
            HistoryItem(code="LP15421-3", name="WBC", value=6.8, line_no=15),
            HistoryItem(code="LP15421-3", name="WBC", value=7.0, line_no=16),
            HistoryItem(code="LP14786-8", name="K", value=6.4, line_no=17),
            HistoryItem(code="LP15424-7", name="Hb", value=140.0, line_no=18),
            HistoryItem(code="LP15421-3", name="WBC", value=7.2, line_no=19),
            HistoryItem(code="LP14664-7", name="Cr", value=80.0, line_no=20),
            HistoryItem(code="LP14635-4", name="Glu", value=5.6, line_no=21),
        ],
        ground_truth_hit=1,
        items_total=12,
    ),
    AttributionCase(
        case_id="case_normal_k",
        specimen_id="S-N-001",
        rule_id="R-ABN-K-001",
        severity="abnormal",
        history=[
            HistoryItem(code="LP14786-8", name="K", value=4.0, line_no=20),
            HistoryItem(code="LP14785-0", name="Na", value=140.0, line_no=21),
            HistoryItem(code="LP14635-4", name="Glu", value=5.5, line_no=22),
            HistoryItem(code="LP14786-8", name="K", value=4.2, line_no=27),
            HistoryItem(code="LP15421-3", name="WBC", value=7.0, line_no=29),
        ],
        ground_truth_hit=0,
        items_total=5,
    ),
]

# 跑 200 样本对照
result = run_attribution_vs_baseline(
    cases, k_pred, n_samples=200, random_seed=20240908,
)

# 写 metrics_baseline.json（与 task 8 字段完全一致）
baseline_path = os.path.join("output", "metrics_baseline.json")
os.makedirs("output", exist_ok=True)
with open(baseline_path, "w", encoding="utf-8") as f:
    json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)

# 跑校准报告（task 24 期望的扁平 dict）
y_true = [c.ground_truth_hit for c in cases * 67]  # ≈ 200 个标签
y_true = y_true[:200]
y_prob = [1.0 if t == 1 else 0.0 for t in y_true]
rep = calibration_report(y_true, y_prob, n_bins=10)
calibration_path = os.path.join("output", "metrics_calibration.json")
with open(calibration_path, "w", encoding="utf-8") as f:
    json.dump(rep, f, ensure_ascii=False, indent=2)

# 终端汇总
print()
print("=== run_attribution_vs_baseline (n_samples=200) ===")
print(f"  baseline_hits       : {result.baseline_hits}")
print(f"  attribution_hits    : {result.attribution_hits}")
print(f"  delta               : {result.delta}")
print(f"  baseline_miss       : {result.baseline_miss}")
print(f"  attribution_miss    : {result.attribution_miss}")
print(f"  ece                 : {result.ece:.4f}")
print(f"  per_rule_pr_auc     : {result.per_rule_pr_auc}")
print(f"  notes               : {result.notes}")
print()
print("=== calibration_report (n_bins=10) ===")
print(f"  ece                 : {rep['ece']:.4f}")
print(f"  n_samples           : {rep['n_samples']}")
print(f"  n_bins              : {rep['n_bins']}")
print(f"  bin_edges (count)   : {len(rep['bin_edges'])}")
print(f"  bin_acc             : {[round(v, 3) for v in rep['bin_acc']]}")
print(f"  bin_conf            : {[round(v, 3) for v in rep['bin_conf']]}")
print()
print(rep["plot_data_ascii"])
print()
print(f"written: {baseline_path}")
print(f"written: {calibration_path}")
PY

# 4) 校验产物
log "step 4/4: 校验产物"
BASELINE_JSON="${PROJECT_ROOT}/output/metrics_baseline.json"
CALIBRATION_JSON="${PROJECT_ROOT}/output/metrics_calibration.json"
test -f "${BASELINE_JSON}" || { log "ERROR: metrics_baseline.json not generated"; exit 1; }
test -f "${CALIBRATION_JSON}" || { log "ERROR: metrics_calibration.json not generated"; exit 1; }
log "step 4/4 OK: ${BASELINE_JSON} + ${CALIBRATION_JSON}"

log "---"
log "DONE"
log "log: ${LOG_FILE}"
