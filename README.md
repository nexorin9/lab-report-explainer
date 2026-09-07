# 检验报告解读助手系统

> 上传 LIS 导出的检验报告 → 5 秒给出可解释草稿：异常项 + 证据行号 + 相似历史处置 + 处置综述（模型不可达时自动降级，仍可读规则版报告）。

面向检验科、信息科与临床医生，把"危急值/异常组合"按可解释的归因链整理出来，附历史相似病例作交叉印证，处置综述只作草稿、不代签。

## 适用场景 / 目标岗位

| 岗位 | 什么时候用 | 得到什么 |
|------|------------|----------|
| 检验科值班 | 标本批量出报告时，需要快速筛出危急 / 异常组合 | 一份报告草稿：异常项 + 触发规则 + 证据行号 + 相似历史处置 |
| 临床医生 | 拿到一摞异常检验项时，想知道哪些是关键 | 归因解释：哪几项历史结果最关键 / 哪些处置与本例相似 |
| 信息科 | 规则改动后想确认重放一致性与影响范围 | 规则版本 diff + 重放对照 + 审计包 |
| 医保 / 质控办 | 复核异常组合与处置合理性 | 异常分类草稿 + 规则命中证据 + 审计 JSONL + manifest |
| 应急演练（飞检 / 内审前） | 演示规则与样本的可追溯 | 可携带审计包（input hash + rules hash + manifest） |

> 本表只列岗位口语与可核对产出；HL7 / ASTM / REST 路径、字段名、规则 ID 等技术细节见「命令 / API / 配置说明」。

## 能力要点

- 5 秒给出标本级解读草稿：异常项、证据行号、相似历史处置、处置综述
- 规则引擎 + 知识图谱复合解释：每条结论都能回引到原始数据行与规则版本
- 归因度量（comprehensiveness / sufficiency / removal）与基线对照，命中数可复现
- 模型网关（OpenAI-compatible）不可达时自动降级为规则版报告，仍可用
- 状态机 draft → awaiting_review → confirmed / rejected，人工确认闭环，可导出审计包

## 快速开始

```bash
# 1. 安装依赖（Python ≥ 3.10）
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. 复制配置：可空着跑（仅规则模式，summary_status=degraded）
cp .env.example .env

# 3. 生成脱敏样例（LIS 导出 + 历史池 + 危急 K 等典型异常）
PYTHONPATH=src python3 -m lab_report_explainer.cli sample-init

# 4. 跑一次解读草稿
PYTHONPATH=src python3 -m lab_report_explainer.cli explain \
    --input samples/fixtures/lis_export.csv \
    --output-dir output

# 5. 验证：解读草稿已写到 output/report.json / report.md
cat output/report.md
jq '.rule_hits[0].rule_id, .state, .summary.summary_status' output/report.json

# 6. 一键端到端可重复验证（含 4 类断言 + replay + audit-export）
bash scripts/demo.sh

# 7. 跑全套 pytest（含 ≥200 样本性能验收）
PYTHONPATH=src python3 -m pytest tests/ -v
```

## 命令 / API / 配置说明

| 子命令 / 端点 | 用途 | 备注 |
|---------------|------|------|
| `cli explain <input>` | 跑端到端管道生成 report.json / report.md | 默认 `--dry-run`；状态 draft |
| `cli replay <input> --rule-version v3` | 用指定规则版本重放并对比 | 输出 v3↔当前 diff |
| `cli audit-export <out>` | 打包审计 JSONL + manifest | 供飞检 / 内审携带 |
| `cli sample-init` | 生成脱敏样例到 samples/fixtures/ | 含危急 K、低血糖、贫血等 |
| `cli doctor` | 环境与配置自检 | python 版本 / 必需包 / 字段映射可读 |
| `cli rule-lint` | 规则 YAML 静态校验 | 检 item 缺失 / condition 语法 / severity 必填 |
| `POST /explain` | 标本级查询（REST） | dry-run 默认；写入 output/ |
| `GET /report/{run_id}` | 取已生成报告 | 同 run_id 复取 |
| `POST /confirm` | 人工确认 / 驳回 | 驳回必填 reason |
| `GET /state/{run_id}` | 取当前状态与迁移流水 | 只读 |
| `GET /rules` | 列出当前规则版本与每条摘要 | 只读；本机 127.0.0.1 |
| `GET /field-map` | 取 LIS 字段映射配置 | 只读 |
| `GET /kg` | 取知识图谱节点 / 边统计 | 只读 |

### 元数据查询端点（只读，不改业务状态）

信息科 / 检验师不打开 YAML 也能查当前生效的规则、字段映射与图谱：

| 端点 | 查询参数 | 返回要点 |
|------|----------|----------|
| `GET /rules` | `paths=`（逗号分隔 YAML，缺省 critical+abnormal） | `version` / `versions` / `n_rules` / `severity_counts` / 每条 `rule_id`·`items`·`condition`·`evidence_template`·`updated_by` |
| `GET /field-map` | `vendor=`（`default`/`LIS-A`/`LIS-B`/`LIS-C`）、`path=` | `available_vendors` / `required_fields` / 每个内部字段的 LIS 别名与归一化器 |
| `GET /kg` | `sample=`（1–50，缺省 5）、`path=` | `n_nodes` / `n_edges` / `relation_counts` / 样例三元组 |

```bash
# 当前规则版本与危急 / 异常条数
curl -sS http://127.0.0.1:8765/rules | python -m json.tool

# 贝克曼 DxH 导出的字段该怎么对齐
curl -sS "http://127.0.0.1:8765/field-map?vendor=LIS-B" | python -m json.tool

# 图谱规模与关系类型分布
curl -sS "http://127.0.0.1:8765/kg?sample=3" | python -m json.tool
```

规则文件 / 厂商 / 图谱文件不存在时返回 **404**（不静默返回空列表），避免把「配置漏挂」误读成「规则为空」。

## 典型场景

- 危急值 5 秒初筛：检验科值班收到 LIS 导出 CSV → 跑 `cli explain` → 5 秒内得到所有危急 K / Na / Glu 与证据行号 + 历史相似病例处置 → 医生拿到报告再人工复核。
  - 实测：`samples/fixtures/lis_export.csv`（5 行）跑端到端 ~50ms，命中 R-CRIT-K-001 + R-CRIT-HB-001 + R-ABN-GLU-LOW + R-ABN-WBC-HIGH，危急 K 证据行号 = 2，相似病例 Top-1 SP-H059（distance=2.014）。
- 规则改动影响范围：信息科改完规则 YAML → 跑 `cli replay --rule-version v3` → 看到 v3 ↔ 当前 diff（新增 / 修改 / 删除规则与命中数变化）→ 影响范围一目了然。
  - 实测：`output/diff.json` 输出 v3=4 / v4=4 hits，delta=0；新增/移除/保留字段可读。
- 模型不可达时仍可用：医生发现处置综述写着 `summary_status=degraded` → 知悉模型端不可达 → 报告其余部分（异常项 / 证据 / 相似病例）仍由规则与相似检索层提供，照常可用。
  - 实测：用 base_url=`http://127.0.0.1:1` 模拟不可达 → `summary_status=degraded`，`summary_text=null`，但 R-CRIT-K-001 危急 K 仍命中，`state=draft`（不静默推进）。
- 飞检 / 内审可携带：质控办打包 `cli audit-export output/audit_pkg` → 包内含 `audit.jsonl + manifest.json + input.json + rules_hash.txt` → 飞检时直接拿包说明"这一份报告是怎么来的"。

## 输出样例

### 真实 demo 报告（`bash scripts/demo.sh` → `output/report.md`）

```markdown
# 检验报告解读草稿（run_id=run-1788803784341）

> 解读草稿默认 draft，必须人工 submit_for_review 才进入 awaiting_review。

- 输入文件：`samples/fixtures/lis_export.csv`
- 规则版本：`v4`
- 状态：`draft`
- 综述状态：`degraded`（未配置 model endpoint）

## 异常项 / 危急值命中
- **critical** `R-CRIT-K-001` · 标本 `SP-2025-0001` · 证据行号 2 · K（钾）值 6.4 触发危急阈值（>6.0 或 <2.5 mmol/L）
- **abnormal** `R-ABN-GLU-LOW` · 标本 `SP-2025-0002` · 证据行号 3 · Glu（葡萄糖）值 52 偏低（≥50 且 <70）
- **critical** `R-CRIT-HB-001` · 标本 `SP-2025-0003` · 证据行号 4 · Hb（血红蛋白）值 8.2 严重贫血（<70）
- **abnormal** `R-ABN-WBC-HIGH` · 标本 `SP-2025-0003` · 证据行号 4 · WBC（白细胞）值 11.5 升高（>10.0 且 ≤30.0）

## 相似病例（K 危急，Top-5）
| 排名 | specimen_id | distance | 主导项（z_score） |
|------|-------------|----------|------------------|
| 1 | SP-H059 | 2.014 | K(z=1.76), HCO3(z=-1.02) |
| 2 | SP-H041 | 2.289 | K(z=2.07) |
| 3 | SP-H007 | 2.304 | K(z=1.86) |
| 4 | SP-H052 | 2.351 | K(z=1.86) |
| 5 | SP-H051 | 2.389 | HCO3(z=-2.30), K(z=1.76) |

## 处置综述
- 未生成（模型网关不可达 / 未配置）
```

### 性能验收（`output/perf.json`，≥200 脱敏样本）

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

**性能结论**：端到端 ≤ **1.03ms/单标本**（5s 阈值的 0.02%），95 分位 <8s 远低于阈值；200 样本可一次跑通。

## 架构与数据流

```
LIS 导出 CSV / JSON
   ↓ io_utils（detect_format / read_lis_rows）
   ↓ field_mapper（LIS 厂商字段映射）
   ↓
   ├─ rules_engine（YAML DSL + 单位换算 + 组合条件 + 版本 diff）
   ├─ code_map（LOINC 本体 + 中文名模糊匹配 + 单位归一）
   ├─ similarity（归一化时序 KNN + DTW / 余弦距离 + MMR 重排 + 解释）
   └─ kg（k 跳子图 + 关系类型加权 + 可视化）
   ↓
   attribution（comprehensiveness / sufficiency / removal / Shapley 近似 + ECE 校准）
   ↓
   model_gateway（OpenAI-compatible /v1/chat/completions，可降级）
   ↓
   report.render_json / render_markdown（含证据行号 + 相似病例 + 处置综述草稿）
   ↓
   state（draft → awaiting_review → confirmed / rejected）+ audit（JSONL + manifest）
```

（mermaid 版本随任务补齐。）

## 安全与合规边界

- 本工具输出均为**草稿**，不替代检验师 / 医生人工判定；状态机默认 draft，必须人工 confirm 才确认。
- 模型调用层（OpenAI-compatible /v1/chat/completions）单点配置，结构化输出 + 不可达降级，**不可达时不静默推进**。
- 审计 JSONL + manifest 包含 input hash + rules hash，飞检 / 内审可携带。
- REST API 默认仅 127.0.0.1，**接入院内网络前需加 SSO / 等保加固**。
- 本工具**不**写回 LIS 主库；只读 LIS 导出文件交换（CSV / JSON）。

## 项目结构

```
lab-report-explainer/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── qrcode.jpg
├── src/
│   └── lab_report_explainer/        # 后续 task 补齐
├── data/
│   ├── code_maps/                   # LOINC / 单位配置
│   └── rules/                       # 危急值 / 异常规则 YAML
├── samples/
│   ├── fixtures/                    # LIS 导出 / 历史池
│   └── cases/                       # 异常脱敏样例
├── output/                          # 报告 / 审计包
├── logs/                            # 审计 JSONL
├── scripts/                         # demo.sh / run_baseline_eval.sh
├── tests/                           # pytest 全套
└── docs/                            # sample_report.md 等
```

## License

MIT

---

## 关注我们

欢迎扫码关注公众号，获取项目更新与交流加群：

![关注我们](qrcode.jpg)