# 检验报告解读草稿（脱敏示例 · run_id=run-demo-sample-001）

> 本文档为**最小可复现脱敏示例**——所有病人标识（住院号 / 标本号 / 日期 / 路径）已脱敏处理。
> 真实部署请通过 `cli explain <input>` 或 `POST /explain` 生成 `output/report.md`。

- 输入文件：`samples/fixtures/lis_export.csv`
- 规则版本：`v4`
- 状态：`draft`（默认 draft，需人工 submit_for_review）
- 综述状态：`degraded`（示例未配置模型网关）

## 异常项 / 危急值命中

- **critical** `R-CRIT-K-001` · 标本 `SP-2025-0001` · 证据行号 2 · K（钾）值 6.4 触发危急阈值（>6.0 或 <2.5 mmol/L）
- **abnormal** `R-ABN-GLU-LOW` · 标本 `SP-2025-0002` · 证据行号 3 · Glu（葡萄糖）值 52 偏低（≥50 且 <70）
- **critical** `R-CRIT-HB-001` · 标本 `SP-2025-0003` · 证据行号 4 · Hb（血红蛋白）值 8.2 严重贫血（<70）
- **abnormal** `R-ABN-WBC-HIGH` · 标本 `SP-2025-0003` · 证据行号 4 · WBC（白细胞）值 11.5 升高（>10.0 且 ≤30.0）

## 相似病例（按标本 · Top-5 KNN · K=6.4 危急样本）

| Rank | specimen_id | distance | contributing_items |
|------|-------------|----------|---------------------|
| 1 | `SP-H059` | 2.014 | K(z=1.76), HCO3(z=-1.02) |
| 2 | `SP-H041` | 2.289 | K(z=2.07) |
| 3 | `SP-H007` | 2.304 | K(z=1.86) |
| 4 | `SP-H052` | 2.351 | K(z=1.86) |
| 5 | `SP-H051` | 2.389 | HCO3(z=-2.30), K(z=1.76) |

## 知识图谱过滤（以 K 为 seed，2 跳子图）

- 实体数：5（K / hyperkalemia / calcium_gluconate / insulin_glucose / sodium_polystyrene）
- 三元组数：4（has_finding / treat_with）
- 过滤掉与"高钾处置"无关的候选（如贫血 / 心梗 / WBC 升高样本）

## 归因度量（comprehensiveness + sufficiency + removal）

- **comprehensiveness_score**：0.95（移除 K=6.4 后预测翻转概率大幅下降）
- **sufficiency_score**：0.88（仅 K=6.4 即可独立支撑危急判断）
- **removal_contributing_items**：[K=6.4（line_no=2）]（移除后预测**完全翻转**）

## 处置综述

- 未生成（示例未配置模型网关；可访问 base_url 时由 `model_gateway.summarize_treatment()` 生成 ≤120 字草稿）

## 草稿声明

- 本报告为解读**草稿**，由规则引擎 + 相似检索 + 知识图谱 + 归因度量自动生成
- **不包含**诊断建议或治疗推荐
- 所有命中需由检验师 / 临床医生人工复核（`POST /confirm` 推进状态）