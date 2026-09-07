#!/usr/bin/env bash
# scripts/demo.sh — 一键端到端可重复验证脚本。
#
# 流程：
#   1) 确保脱敏样例 LIS 导出 + 历史池就绪（sample-init）；
#   2) 跑 explain samples/fixtures/lis_export.csv → 写 output/report.{json,md}；
#   3) 断言 report.json 含 R-CRIT-K-001 危急 K 命中；
#   4) replay --rule-version v3 vs v4 → 写 output/diff.json；
#   5) audit-export → 写 output/audit_pkg/<run_id>/{audit.jsonl, manifest.json}。
#
# 用法：
#   bash scripts/demo.sh
#   PYTHONPATH=src bash scripts/demo.sh   # 显式指定模块路径（最稳）

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PYTHON_ROOT:-src}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

LOG_DIR="${PROJECT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

ts="$(date +%Y%m%d-%H%M%S)"
LOG_FILE="${LOG_DIR}/demo-${ts}.log"

log() { echo "[demo.sh][$(date +%H:%M:%S)] $*"; }

log "PROJECT_ROOT=${PROJECT_ROOT}"
log "PYTHONPATH=${PYTHONPATH}"
log "PYTHON_BIN=${PYTHON_BIN}"

# 1) 样例初始化（首次运行或缺失时）
LIS_CSV="${PROJECT_ROOT}/samples/fixtures/lis_export.csv"
HISTORY_CSV="${PROJECT_ROOT}/samples/fixtures/history_pool.csv"
if [[ ! -f "${LIS_CSV}" || ! -f "${HISTORY_CSV}" ]]; then
    log "step 1/5: sample-init（首次或缺失样例）"
    "${PYTHON_BIN}" -m lab_report_explainer.cli sample-init \
        --output-dir "${PROJECT_ROOT}/samples/fixtures" \
        --history-n 62 \
        | tee -a "${LOG_FILE}"
else
    log "step 1/5: sample-init（已存在，跳过）"
fi

# 2) explain 端到端
log "step 2/5: explain samples/fixtures/lis_export.csv"
"${PYTHON_BIN}" -m lab_report_explainer.cli explain \
    --input "${LIS_CSV}" \
    --output-dir "${PROJECT_ROOT}/output" \
    --rule-version v4 \
    --dry-run \
    | tee -a "${LOG_FILE}"

REPORT_JSON="${PROJECT_ROOT}/output/report.json"
REPORT_MD="${PROJECT_ROOT}/output/report.md"
test -f "${REPORT_JSON}" || { log "ERROR: report.json not generated"; exit 1; }
test -f "${REPORT_MD}" || { log "ERROR: report.md not generated"; exit 1; }

# 3) 断言：危急 K 命中 + 证据行号 + 处置综述状态
log "step 3/5: 断言 report.json 含 R-CRIT-K-001 与 evidence_line_no"
HIT_COUNT="$("${PYTHON_BIN}" - <<PY
import json, sys
with open("${REPORT_JSON}", encoding="utf-8") as f:
    rep = json.load(f)
hits = rep.get("rule_hits") or []
k_hits = [h for h in hits if h.get("rule_id") == "R-CRIT-K-001"]
if not k_hits:
    print("0")
    sys.exit(0)
ev = k_hits[0].get("evidence_line_no")
print(f"{len(k_hits)}|{ev}")
PY
)"
HIT_K="$(echo "${HIT_COUNT}" | cut -d'|' -f1)"
HIT_EVIDENCE="$(echo "${HIT_COUNT}" | cut -d'|' -f2)"
if [[ "${HIT_K}" == "0" ]]; then
    log "ERROR: R-CRIT-K-001 未命中"
    exit 2
fi
if [[ -z "${HIT_EVIDENCE}" || "${HIT_EVIDENCE}" == "None" ]]; then
    log "ERROR: 危急 K 命中缺少 evidence_line_no"
    exit 2
fi
log "step 3/5 OK: ${HIT_K} 条 R-CRIT-K-001 命中，evidence_line_no=${HIT_EVIDENCE}"

# 4) replay：v3 ↔ v4 重放（rule_version 标签仅用于审计差异）
log "step 4/5: replay --rule-version v3（与 baseline v4 对照）"
"${PYTHON_BIN}" -m lab_report_explainer.cli replay \
    --input "${LIS_CSV}" \
    --rule-version v3 \
    --baseline v4 \
    --output-dir "${PROJECT_ROOT}/output" \
    | tee -a "${LOG_FILE}"

DIFF_JSON="${PROJECT_ROOT}/output/diff.json"
test -f "${DIFF_JSON}" || { log "ERROR: diff.json not generated"; exit 3; }

# 5) audit-export：打包审计 JSONL + manifest
log "step 5/5: audit-export output/audit_pkg"
"${PYTHON_BIN}" -m lab_report_explainer.cli audit-export \
    --out "${PROJECT_ROOT}/output/audit_pkg" \
    | tee -a "${LOG_FILE}"

# 6) 汇总输出
log "---"
log "DONE"
log "report.json: ${REPORT_JSON}"
log "report.md:   ${REPORT_MD}"
log "diff.json:   ${DIFF_JSON}"
log "audit_pkg:   ${PROJECT_ROOT}/output/audit_pkg"
log "log:         ${LOG_FILE}"
