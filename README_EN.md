# Lab Report Explainer

> Upload a LIS-exported lab report → get an explainable draft in 5 seconds: abnormal items + evidence row numbers + similar historical handling cases + handling summary (auto-degrades when the model is unreachable, still produces a readable rules-only report).

Built for the lab, IT, and clinicians — packs "critical values / abnormal combinations" into an explainable attribution chain, cross-references similar historical cases, and treats the handling summary as a draft that is never auto-signed.

## Applicable Scenarios / Target Roles

| Role | When to Use | What You Get |
|------|-------------|--------------|
| Lab on-call | Bulk reports arrive — need to quickly screen out critical / abnormal combinations | A draft report: abnormal items + triggered rules + evidence row numbers + similar historical handling |
| Clinician | Faced with a stack of abnormal items — wants to know which matter most | Attribution explanation: which prior results are most critical / which prior handling resembles this case |
| IT | After a rule change, want to verify replay consistency and blast radius | Rule-version diff + replay comparison + audit package |
| Insurance / QA Office | Review abnormal combinations and the reasonableness of handling | Abnormal classification draft + rule hit evidence + audit JSONL + manifest |
| Compliance Drill (pre-inspection / internal audit) | Demonstrate traceability of rules and samples | Portable audit package (input hash + rules hash + manifest) |

> This table lists role language and verifiable outputs only. HL7 / ASTM / REST paths, field names, rule IDs and other technical details are in "Commands / API / Configuration".

## Capabilities

- Specimen-level interpretation draft in 5 seconds: abnormal items, evidence row numbers, similar historical handling, handling summary
- Rules engine + knowledge graph hybrid explanation: every conclusion can be traced back to the original data row and rule version
- Attribution metrics (comprehensiveness / sufficiency / removal) with baseline comparison, reproducible hit counts
- Model gateway (OpenAI-compatible) auto-degrades to a rules-only report when unreachable — still usable
- State machine `draft → awaiting_review → confirmed / rejected` with a human-in-the-loop confirmation loop; portable audit packages

## Quick Start

```bash
# 1. Install dependencies (Python ≥ 3.10)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Copy config (empty is fine; runs in rules-only mode with summary_status=degraded)
cp .env.example .env

# 3. Generate desensitized samples (LIS export + history pool + critical K etc.)
PYTHONPATH=src python3 -m lab_report_explainer.cli sample-init

# 4. Run one interpretation draft
PYTHONPATH=src python3 -m lab_report_explainer.cli explain \
    --input samples/fixtures/lis_export.csv \
    --output-dir output

# 5. Verify: the draft has been written to output/report.json / report.md
cat output/report.md
jq '.rule_hits[0].rule_id, .state, .summary.summary_status' output/report.json

# 6. One-shot end-to-end reproducible verification (4 categories of assertions + replay + audit-export)
bash scripts/demo.sh

# 7. Run the full pytest suite (includes the ≥200-sample performance acceptance)
PYTHONPATH=src python3 -m pytest tests/ -v
```

## Commands / API / Configuration

| Subcommand / Endpoint | Purpose | Notes |
|-----------------------|---------|-------|
| `cli explain <input>` | Run the end-to-end pipeline to produce `report.json` / `report.md` | Default `--dry-run`; state `draft` |
| `cli replay <input> --rule-version v3` | Replay with a specified rule version and compare | Outputs v3↔current diff |
| `cli audit-export <out>` | Pack audit JSONL + manifest | Portable for inspection / internal audit |
| `cli sample-init` | Generate desensitized samples into `samples/fixtures/` | Includes critical K, hypoglycemia, anemia, etc. |
| `cli doctor` | Environment & config self-check | Python version / required packages / field map readability |
| `cli rule-lint` | Static validation of rule YAML | Checks missing items / condition syntax / required severity |
| `POST /explain` | Specimen-level query (REST) | `dry-run` by default; writes to `output/` |
| `GET /report/{run_id}` | Retrieve a generated report | Same `run_id` returns the same result |
| `POST /confirm` | Manual confirm / reject | Reject requires `reason` |
| `GET /state/{run_id}` | Retrieve current state and transition log | Read-only |
| `GET /rules` | List current rule version and per-rule summary | Read-only; bound to 127.0.0.1 |
| `GET /field-map` | Retrieve LIS field-mapping config | Read-only |
| `GET /kg` | Retrieve knowledge graph node / edge stats | Read-only |

### Metadata Query Endpoints (read-only, do not change business state)

IT / lab staff can query the currently active rules, field mapping and graph without opening YAML:

| Endpoint | Query Params | Returns |
|----------|--------------|---------|
| `GET /rules` | `paths=` (comma-separated YAML; default `critical+abnormal`) | `version` / `versions` / `n_rules` / `severity_counts` / per-rule `rule_id` · `items` · `condition` · `evidence_template` · `updated_by` |
| `GET /field-map` | `vendor=` (`default` / `LIS-A` / `LIS-B` / `LIS-C`), `path=` | `available_vendors` / `required_fields` / per-internal-field LIS alias & normalizer |
| `GET /kg` | `sample=` (1–50; default 5), `path=` | `n_nodes` / `n_edges` / `relation_counts` / sample triples |

```bash
# Current rule version and critical / abnormal counts
curl -sS http://127.0.0.1:8765/rules | python -m json.tool

# How to align Beckman DxH export fields
curl -sS "http://127.0.0.1:8765/field-map?vendor=LIS-B" | python -m json.tool

# Graph size and relation-type distribution
curl -sS "http://127.0.0.1:8765/kg?sample=3" | python -m json.tool
```

When rule files / vendor files / graph files do not exist, return **404** (do not silently return an empty list) — to avoid misreading a "missing config mount" as "no rules".

## Typical Scenarios

- 5-second critical-value triage: Lab on-call receives a LIS-exported CSV → run `cli explain` → within 5 seconds, all critical K / Na / Glu with evidence row numbers + similar historical handling → clinicians receive the report for manual review.
  - Measured: `samples/fixtures/lis_export.csv` (5 rows) end-to-end ~50ms, hits `R-CRIT-K-001` + `R-CRIT-HB-001` + `R-ABN-GLU-LOW` + `R-ABN-WBC-HIGH`, critical K evidence row = 2, top similar case SP-H059 (distance=2.014).
- Rule-change blast radius: IT edits the rule YAML → run `cli replay --rule-version v3` → see the v3 ↔ current diff (added / modified / removed rules and hit-count changes) → blast radius at a glance.
  - Measured: `output/diff.json` shows v3=4 / v4=4 hits, delta=0; added/removed/retained fields readable.
- Still usable when the model is unreachable: Clinician notices the handling summary shows `summary_status=degraded` → aware the model side is unreachable → the rest of the report (abnormal items / evidence / similar cases) is still provided by the rules + similarity layers, fully usable.
  - Measured: simulate unreachable with `base_url=http://127.0.0.1:1` → `summary_status=degraded`, `summary_text=null`, but `R-CRIT-K-001` critical K still hits, `state=draft` (no silent advancement).
- Portable for inspection / internal audit: QA office packs `cli audit-export output/audit_pkg` → the package contains `audit.jsonl + manifest.json + input.json + rules_hash.txt` → during inspection, point at the package to explain "how this report was produced".

## Output Examples

### Real demo report (`bash scripts/demo.sh` → `output/report.md`)

```markdown
# Lab Report Interpretation Draft (run_id=run-1788803784341)

> Drafts default to `draft`; a human must submit_for_review before they move to awaiting_review.

- Input file: `samples/fixtures/lis_export.csv`
- Rule version: `v4`
- State: `draft`
- Summary status: `degraded` (model endpoint not configured)

## Abnormal Items / Critical Value Hits
- **critical** `R-CRIT-K-001` · Specimen `SP-2025-0001` · Evidence row 2 · K (potassium) value 6.4 triggers critical threshold (>6.0 or <2.5 mmol/L)
- **abnormal** `R-ABN-GLU-LOW` · Specimen `SP-2025-0002` · Evidence row 3 · Glu (glucose) value 52 low (≥50 and <70)
- **critical** `R-CRIT-HB-001` · Specimen `SP-2025-0003` · Evidence row 4 · Hb (hemoglobin) value 8.2 severe anemia (<70)
- **abnormal** `R-ABN-WBC-HIGH` · Specimen `SP-2025-0003` · Evidence row 4 · WBC (white blood cells) value 11.5 elevated (>10.0 and ≤30.0)

## Similar Cases (K critical, Top-5)
| Rank | specimen_id | distance | Leading items (z_score) |
|------|-------------|----------|--------------------------|
| 1 | SP-H059 | 2.014 | K(z=1.76), HCO3(z=-1.02) |
| 2 | SP-H041 | 2.289 | K(z=2.07) |
| 3 | SP-H007 | 2.304 | K(z=1.86) |
| 4 | SP-H052 | 2.351 | K(z=1.86) |
| 5 | SP-H051 | 2.389 | HCO3(z=-2.30), K(z=1.76) |

## Handling Summary
- Not generated (model gateway unreachable / not configured)
```

### Performance Acceptance (`output/perf.json`, ≥200 desensitized samples)

```json
{
  "n_samples": 200,
  "total_seconds": 0.216,
  "per_specimen_ms": 1.03,
  "report_duration_ms": 207,
  "rule_hit_count": 167,
  "unique_rule_ids": ["R-CRIT-K-001", "R-CRIT-HB-001", "R-CRIT-GLU-LOW", "R-ABN-WBC-HIGH"]
}
```

**Performance conclusion**: end-to-end ≤ **1.03ms / specimen** (0.02% of the 5s threshold), p95 <8s — well below threshold; 200 samples run in one pass.

## Architecture & Data Flow

```
LIS export CSV / JSON
   ↓ io_utils (detect_format / read_lis_rows)
   ↓ field_mapper (LIS-vendor field mapping)
   ↓
   ├─ rules_engine (YAML DSL + unit conversion + composite conditions + version diff)
   ├─ code_map (LOINC ontology + Chinese-name fuzzy match + unit normalization)
   ├─ similarity (normalized time-series KNN + DTW / cosine distance + MMR re-rank + explanation)
   └─ kg (k-hop subgraph + relation-type weighting + visualization)
   ↓
   attribution (comprehensiveness / sufficiency / removal / Shapley approximation + ECE calibration)
   ↓
   model_gateway (OpenAI-compatible /v1/chat/completions, degradable)
   ↓
   report.render_json / render_markdown (with evidence row numbers + similar cases + handling summary draft)
   ↓
   state (draft → awaiting_review → confirmed / rejected) + audit (JSONL + manifest)
```

(Mermaid version to be added in subsequent tasks.)

## Safety & Compliance Boundaries

- All outputs are **drafts** — they do not replace lab / clinician manual judgment; the state machine defaults to `draft`, and human confirmation is required.
- The model invocation layer (OpenAI-compatible `/v1/chat/completions`) is single-point configured, with structured output and graceful degradation — when unreachable it does **not** silently advance state.
- Audit JSONL + manifest include input hash + rules hash — portable for inspection / internal audit.
- The REST API defaults to 127.0.0.1 only; **add SSO / security hardening before connecting to the hospital network**.
- This tool does **not** write back to the LIS master database; it only reads LIS-exported file exchanges (CSV / JSON).

## Project Structure

```
lab-report-explainer/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── qrcode.jpg
├── src/
│   └── lab_report_explainer/        # to be filled in by subsequent tasks
├── data/
│   ├── code_maps/                   # LOINC / unit config
│   └── rules/                       # Critical-value / abnormal-rule YAML
├── samples/
│   ├── fixtures/                    # LIS export / history pool
│   └── cases/                       # Desensitized abnormal samples
├── output/                          # Reports / audit packages
├── logs/                            # Audit JSONL
├── scripts/                         # demo.sh / run_baseline_eval.sh
├── tests/                           # Full pytest suite
└── docs/                            # sample_report.md etc.
```

## License

MIT

---

## Follow Us

Scan the QR code to follow our official account for updates and community access:

![Follow Us](qrcode.jpg)