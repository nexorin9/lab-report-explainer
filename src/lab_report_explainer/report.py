"""Report rendering — JSON + Markdown formatters for the lab-report-explainer.

设计原则：
- render_json / render_markdown 是**纯函数**：输入 report dict，输出序列化产物。
- 与 cli._run_explain() 的输出形状对齐（run_id / rule_hits / similar_cases /
  kg_info / warnings / summary / state）。
- 不耦合 FastAPI / CLI；可被 api.py、cli.py、tests 共用。
- 不静默推进业务状态（spec §4）：渲染层只读，不写 audit / 不动 state。

融合证据（PyHealth chat-assistant/main.py MainChain.run()）：
- 原项目把 chain 末端的 result_dict 直接喂给前端；本项目把 explain 末端的
  report dict 喂给 render_json + render_markdown 两套渲染器（API JSON /
  检验师 Markdown 两种消费形态）。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# JSON 渲染（render_json）
# ---------------------------------------------------------------------------


def render_json(report: Dict[str, Any]) -> Dict[str, Any]:
    """构造规范的 JSON 报告 dict。

    输入 ``report`` 是 cli._run_explain() 的返回 dict；本函数做形状校验
    与字段对齐，输出可被 FastAPI Response(content=...) 直接序列化的 dict。

    字段规范：
        run_id:        str  （非空）
        input_path:    str
        rule_version:  str
        state:         str  （draft / awaiting_review / confirmed / rejected）
        summary:       dict {summary_text / summary_status /
                              summary_provider / summary_latency_ms}
        rule_hits:     list[dict]
        similar_cases: dict[str, list[dict]]  （per-specimen）
        kg_info:       dict
        warnings:      list[dict]
        duration_ms:   int

    返回的 dict 与输入 ``report`` 同结构；若 ``run_id`` 缺失则抛 ValueError。
    """
    if not isinstance(report, dict):
        raise ValueError(f"render_json 需要 dict 输入，实际收到 {type(report).__name__}")
    run_id = report.get("run_id")
    if not run_id:
        raise ValueError("render_json 失败：report 缺少 run_id")
    # 防御性 copy + 默认字段
    out: Dict[str, Any] = {
        "run_id": str(run_id),
        "input_path": str(report.get("input_path", "")),
        "rule_version": str(report.get("rule_version", "")),
        "state": str(report.get("state", "draft")),
        "summary": dict(report.get("summary") or {}),
        "rule_hits": list(report.get("rule_hits") or []),
        "similar_cases": dict(report.get("similar_cases") or {}),
        "kg_info": dict(report.get("kg_info") or {}),
        "warnings": list(report.get("warnings") or []),
        "duration_ms": int(report.get("duration_ms", 0) or 0),
    }
    return out


def to_json_string(report: Dict[str, Any], indent: int = 2) -> str:
    """render_json 的 JSON 字符串快捷版（供 API / 文件写入）。"""
    return json.dumps(
        render_json(report), ensure_ascii=False, indent=indent, default=str
    )


# ---------------------------------------------------------------------------
# Markdown 渲染（render_markdown）
# ---------------------------------------------------------------------------


def _render_warnings_lines(warnings: List[Dict[str, Any]], max_lines: int = 20) -> List[str]:
    """把 warnings 列表渲染为 markdown 行（截断到 max_lines）。"""
    if not warnings:
        return []
    lines: List[str] = [f"## 警告（{len(warnings)} 条）"]
    for w in warnings[:max_lines]:
        lines.append(
            f"- {w.get('field', '?')} · 标本 `{w.get('specimen_id', '?')}` · "
            f"规则 `{w.get('rule_id', '?')}` · {w.get('message', '')}"
        )
    return lines


def _render_rule_hits_lines(rule_hits: List[Dict[str, Any]]) -> List[str]:
    """把 rule_hits 渲染为 markdown 行（含证据行号）。"""
    if not rule_hits:
        return ["## 异常项 / 危急值命中", "- 无"]
    lines: List[str] = ["## 异常项 / 危急值命中"]
    for h in rule_hits:
        lines.append(
            f"- **{h.get('severity', '?')}** `{h.get('rule_id', '?')}` · "
            f"标本 `{h.get('specimen_id', '?')}` · "
            f"证据行号 {h.get('evidence_line_no', '?')} · "
            f"{h.get('evidence_text', '')}"
        )
    return lines


def _render_similar_lines(similar_cases: Dict[str, List[Dict[str, Any]]]) -> List[str]:
    """把 similar_cases 渲染为 markdown 行（按标本分组）。"""
    if not similar_cases:
        return ["## 相似病例（按标本）", "- 无（pool 为空或 data_sparse）"]
    lines: List[str] = ["## 相似病例（按标本）"]
    for sid, cases in similar_cases.items():
        if not cases:
            lines.append(f"- 标本 `{sid}`：无相似病例")
            continue
        lines.append(f"- 标本 `{sid}`（{len(cases)} 例）：")
        for c in cases:
            contribs = c.get("contributing_items") or []
            top = ", ".join(
                f"{it.get('code', '?')}(z={it.get('z_score', 0):.2f})"
                for it in contribs[:3]
            )
            lines.append(
                f"  - `{c.get('specimen_id', '?')}` · "
                f"distance={c.get('distance', 0):.3f} · "
                f"contributing=[{top}]"
            )
    return lines


def _render_kg_lines(kg_info: Dict[str, Any]) -> List[str]:
    """把 kg_info 渲染为 markdown 行（含 n_input/n_kept）。"""
    if not kg_info:
        return []
    return [
        "## 知识图谱过滤",
        (
            f"- 子图实体 {kg_info.get('subgraph_n_entities', 0)} · "
            f"三元组 {kg_info.get('subgraph_n_triples', 0)} · "
            f"保留 {kg_info.get('n_kept', 0)} / 输入 {kg_info.get('n_input', 0)}"
        ),
    ]


def _render_summary_lines(summary: Dict[str, Any]) -> List[str]:
    """把 summary 渲染为 markdown 行（含 summary_status / provider / latency）。"""
    text = summary.get("summary_text")
    status = summary.get("summary_status", "unknown")
    provider = summary.get("summary_provider")
    latency_ms = summary.get("summary_latency_ms")
    lines: List[str] = ["## 处置综述"]
    meta_parts = [f"状态：`{status}`"]
    if provider:
        meta_parts.append(f"provider：`{provider}`")
    if latency_ms is not None:
        meta_parts.append(f"latency：{latency_ms} ms")
    lines.append(f"- {' · '.join(meta_parts)}")
    if text:
        lines.append("")
        lines.append(text)
    else:
        lines.append("- 未生成（模型网关不可达 / 未配置）")
    return lines


def render_markdown(report: Dict[str, Any]) -> str:
    """构造人类可读的 Markdown 报告。

    章节顺序：
        # 标题（run_id）
        元信息（输入 / 规则版本 / state / summary status）
        ## 异常项 / 危急值命中（含证据行号）
        ## 相似病例（按标本）
        ## 知识图谱过滤
        ## 处置综述
        ## 警告（若有）
        > 草稿声明 + 落款
    """
    if not isinstance(report, dict):
        raise ValueError(f"render_markdown 需要 dict 输入，实际收到 {type(report).__name__}")
    run_id = report.get("run_id") or "unknown"
    lines: List[str] = [f"# 检验报告解读草稿（run_id={run_id}）", ""]
    lines.append(f"- 输入文件：`{report.get('input_path', '?')}`")
    lines.append(f"- 规则版本：`{report.get('rule_version', '?')}`")
    lines.append(
        f"- 状态：`{report.get('state', 'draft')}`（默认 draft，需人工 submit_for_review）"
    )
    summary = report.get("summary") or {}
    status = summary.get("summary_status", "unknown")
    lines.append(f"- 综述状态：`{status}`")
    lines.append("")
    lines.extend(_render_rule_hits_lines(list(report.get("rule_hits") or [])))
    lines.append("")
    lines.extend(_render_similar_lines(dict(report.get("similar_cases") or {})))
    lines.append("")
    lines.extend(_render_kg_lines(dict(report.get("kg_info") or {})))
    if report.get("kg_info"):
        lines.append("")
    lines.extend(_render_summary_lines(dict(summary)))
    lines.append("")
    warnings_lines = _render_warnings_lines(list(report.get("warnings") or []))
    if warnings_lines:
        lines.extend(warnings_lines)
        lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(
        "> **本报告为草稿（draft），需由人工 submit_for_review 才能进入 awaiting_review；"
    )
    lines.append(
        "> confirm / reject 必须由持证检验师或信息科执行；模型输出不直接推进业务状态。**"
    )
    return "\n".join(lines) + "\n"


__all__ = [
    "render_json",
    "render_markdown",
    "to_json_string",
]


def _unused_marker(report: Dict[str, Any]) -> Optional[str]:  # pragma: no cover
    """保留：未来可加 render_html / render_pdf 时的占位。"""
    return None
