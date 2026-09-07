"""Rule engine (YAML DSL + safe eval + evidence line numbers).

融合证据：
- 数据契约（``rule_id / items / condition / severity / evidence_template``）来自
  spec §2 + research.md「规则命中与证据回引」。
- 安全求值器自建：解析 ``condition`` 字符串为 AST，仅允许白名单节点
  （``Compare`` / ``BoolOp(And/Or)`` / ``UnaryOp(Not/USub)`` / ``Name`` /
  ``Constant`` / 数值比较算子 ``Gt/Lt/GtE/LtE/Eq/NotEq``），字段名仅
  ``value / unit / ref_low / ref_high``。**禁止** ``exec``/``eval`` 任意代码。
- 借鉴 ``pyhealth/metrics.assign_bin`` 的「可审计 + 版本号」语义，
  但完全本地改写，不依赖 torch；这是新建模块（spec §7 开源对照）。

落地位置：
- ``data/rules/*.yaml``：规则数据源（critical / abnormal 两类）。
- ``evaluate()`` 返回 ``(rule_hits, no_match_specimen_ids)``，直接喂给
  ``pipeline.TaskResult``（pipeline.py 已预留 ``rule_hits`` 字段）。
- ``RuleHit.evidence_line_no`` = LIS 源文件原始行号（CSV header=1，
  首条数据=2），便于人工复核时回溯。

Phase 4 任务对应：
- Task 5  本文件 + tests/test_rules_engine.py
- Task 6  单位换算 + 空值降级
- Task 19 RuleRegistry + diff_rule_versions（多版本注册 + 命中差异聚合）
- Task 20 lint_rules 静态校验
- Task 21 多条件 AND/OR/NOT + 组合项 + delta
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


# ---------------------------------------------------------------------------
# 安全求值：AST 白名单
# ---------------------------------------------------------------------------


# 允许出现在 condition 字符串中的 AST 节点类型
_ALLOWED_NODES: Tuple[type, ...] = (
    ast.Expression,
    ast.BoolOp, ast.And, ast.Or,
    ast.UnaryOp, ast.Not, ast.USub,
    ast.Compare,
    ast.Name, ast.Load,
    ast.Constant,
    ast.Gt, ast.Lt, ast.GtE, ast.LtE, ast.Eq, ast.NotEq,
)

# 允许的字段名（rule 上下文）
# task 21 扩展：新增 ``delta`` —— 与该 item 最近一次历史值之差。
# safe_eval_condition 收到不含 delta 的 ctx 时 ``delta = None``，任何
# ``delta < -2`` 类比较自然返回 False（与缺失字段语义一致）。
_ALLOWED_NAMES: frozenset = frozenset(
    {"value", "unit", "ref_low", "ref_high", "delta"}
)

# 允许的 severity 取值
_ALLOWED_SEVERITY: frozenset = frozenset({"critical", "abnormal", "info"})


class RuleConditionError(ValueError):
    """rule condition 不合法（白名单未通过 / 字段名不允许 / 字段缺失）。"""


def safe_eval_condition(condition: str, ctx: Dict[str, Any]) -> bool:
    """白名单 AST 安全求值：仅允许数值比较 / AND / OR / NOT / USub。

    Parameters
    ----------
    condition:
        形如 ``"value > 6.0 OR value < 2.5"`` 的表达式。
    ctx:
        字段值字典，须至少含 ``value``；其他字段可缺省（视为 ``None``）。

    Returns
    -------
    bool
        表达式求值结果；缺字段 / 异常一律视为 ``False``（**不**抛错，
        由 ``evaluate`` 在 ``try/except`` 中捕获以保护业务流）。

    Raises
    ------
    RuleConditionError
        当 AST 节点 / 字段名不在白名单时抛错（让规则作者在加载期发现问题）。
    """
    if condition is None or not str(condition).strip():
        raise RuleConditionError("empty condition")

    try:
        tree = ast.parse(str(condition), mode="eval")
    except SyntaxError as e:
        raise RuleConditionError(f"invalid condition syntax: {condition!r}") from e

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise RuleConditionError(
                f"disallowed AST node in condition: {type(node).__name__} "
                f"(allowed: Compare / BoolOp / UnaryOp / Name / Constant)"
            )
        if isinstance(node, ast.Name) and node.id not in _ALLOWED_NAMES:
            raise RuleConditionError(
                f"disallowed field reference: {node.id} "
                f"(allowed: {sorted(_ALLOWED_NAMES)})"
            )

    # 用空 __builtins__ 跑编译后的 AST；字段值直接注入 locals。
    safe_globals: Dict[str, Any] = {"__builtins__": {}}
    safe_locals: Dict[str, Any] = {k: ctx.get(k) for k in _ALLOWED_NAMES}
    try:
        result = eval(compile(tree, "<rule>", "eval"), safe_globals, safe_locals)
    except (KeyError, TypeError, ZeroDivisionError):
        # 字段缺失 / 类型不匹配（如 value=None 与数字比较）→ 视为未命中。
        return False
    return bool(result)


# ---------------------------------------------------------------------------
# 多条件 DSL 解析 + 求值（task 21）
# ---------------------------------------------------------------------------
#
# 扩展点（plan §3「规则引擎 ~4 tasks」；spec §2 规则格式可扩展）：
# - **AND / OR / NOT 复合**：condition 字符串支持 Python 布尔表达式
#   （兼容 task 5/20 既有 AST 白名单）。
# - **算术运算**：``value * 1.5 + 1`` 等基础算式在 lint 与求值两端都允许。
# - **组合项** ``items: [K, Cr]``：condition **对 items 中的每一项都需成立**
#   才视为命中；任一项缺失或不满足 → 不命中。
# - **delta 关键字**：与同 item 最近一次历史值之差
#   （``delta = current - previous``）；history 为空 / 未找到上一次 →
#   ``delta = None``，涉及 delta 的比较视为不命中。
#
# 安全约束：
# - 解析阶段 ``ast.parse`` + 节点白名单（与 ``validate_condition_syntax``
#   共享同一份 ``_LINT_ALLOWED_NODES``）。
# - 求值阶段 ``_eval_ast`` 自实现（**不**调用 ``eval`` 任意代码；与
#   ``safe_eval_condition`` 行为一致）。
#
# 公开入口：
# - :func:`parse_condition` —— 把 condition 字符串解析为 AST；白名单不通过抛
#   ``RuleConditionError``。
# - :func:`evaluate_rule` —— 单条 Rule 对单条 ``parsed_items`` 的求值；返回
#   ``(hit: bool, matched: matched_item | list[matched_item] | None)``。
# - ``evaluate()`` 内置规则路由：单 item 走 ``safe_eval_condition`` 旧路径
#   （向后兼容）；多 item 或 condition 含 ``delta`` 关键字走 ``evaluate_rule``。

# 算术运算符（task 21 新增）允许出现在 condition 中。
_ARITH_NODES: Tuple[type, ...] = (
    ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.FloorDiv,
    ast.UAdd,
)

# parse_condition 与 evaluate_rule 共享的 AST 白名单（与 lint 一致）。
_DSL_ALLOWED_NODES: Tuple[type, ...] = (
    ast.Expression,
    ast.BoolOp, ast.And, ast.Or,
    ast.UnaryOp, ast.Not, ast.USub, ast.UAdd,
    ast.Compare,
    ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.FloorDiv,
    ast.Name, ast.Load,
    ast.Constant,
    ast.Gt, ast.Lt, ast.GtE, ast.LtE, ast.Eq, ast.NotEq,
)

# evaluate_rule 允许出现在 ctx 中的变量名（基础 + delta）。
_EVAL_ALLOWED_NAMES: frozenset = frozenset(
    {"value", "unit", "ref_low", "ref_high", "delta"}
)


def parse_condition(expr: str) -> ast.AST:
    """把 condition 字符串解析为 AST（task 21）。

    仅做语法解析 + 白名单校验，**不**求值；调用方拿到 AST 后用
    :func:`_eval_ast` 自实现求值（避免 ``eval`` 任意代码）。

    Raises
    ------
    RuleConditionError
        空字符串 / 语法错误 / 白名单未通过。
    """
    if expr is None or not str(expr).strip():
        raise RuleConditionError("empty condition")
    cond_str = str(expr)
    try:
        tree = ast.parse(cond_str, mode="eval")
    except SyntaxError as e:
        raise RuleConditionError(f"invalid condition syntax: {cond_str!r} ({e.msg})") from e

    for node in ast.walk(tree):
        if not isinstance(node, _DSL_ALLOWED_NODES):
            raise RuleConditionError(
                f"disallowed AST node in condition: {type(node).__name__} "
                f"(allowed: Compare / BoolOp / UnaryOp / BinOp / Name / Constant)"
            )
        if isinstance(node, ast.Name) and node.id not in _EVAL_ALLOWED_NAMES:
            raise RuleConditionError(
                f"disallowed field reference: {node.id!r} "
                f"(allowed: {sorted(_EVAL_ALLOWED_NAMES)})"
            )
    return tree


def _eval_ast(node: ast.AST, ctx: Dict[str, Any]) -> Any:
    """白名单 AST 求值器（task 21 自实现，避免 ``eval`` 任意代码）。

    支持：
    - 比较：``>`` / ``<`` / ``>=`` / ``<=`` / ``==`` / ``!=``
    - 布尔：``and`` / ``or`` / ``not``
    - 一元：``-x`` / ``+x``
    - 二元：``+`` / ``-`` / ``*`` / ``/`` / ``%`` / ``//``
    - 名称：``value`` / ``unit`` / ``ref_low`` / ``ref_high`` / ``delta``

    求值失败（节点类型不在白名单 / 字段缺失 / 类型不匹配 / 除零）→
    返回 ``None``（由上层 ``evaluate_rule`` 视为不命中）。
    """
    if not isinstance(node, _DSL_ALLOWED_NODES):
        raise RuleConditionError(
            f"disallowed AST node: {type(node).__name__}"
        )

    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, ctx)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in _EVAL_ALLOWED_NAMES:
            raise RuleConditionError(f"unknown variable: {node.id!r}")
        return ctx.get(node.id)  # 缺失 → None
    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast(node.operand, ctx)
        if operand is None:
            return None
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.Not):
            return not operand
        raise RuleConditionError(f"unsupported unary op: {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        left = _eval_ast(node.left, ctx)
        right = _eval_ast(node.right, ctx)
        if left is None or right is None:
            return None
        try:
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right if right != 0 else None
            if isinstance(node.op, ast.Mod):
                return left % right if right != 0 else None
            if isinstance(node.op, ast.FloorDiv):
                return left // right if right != 0 else None
        except (TypeError, ZeroDivisionError, ValueError):
            return None
        raise RuleConditionError(f"unsupported bin op: {type(node.op).__name__}")
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            for v in node.values:
                r = _eval_ast(v, ctx)
                if not r:
                    return False
            return True
        if isinstance(node.op, ast.Or):
            for v in node.values:
                r = _eval_ast(v, ctx)
                if r:
                    return True
            return False
        raise RuleConditionError(f"unsupported bool op: {type(node.op).__name__}")
    if isinstance(node, ast.Compare):
        left = _eval_ast(node.left, ctx)
        if left is None:
            return None
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_ast(comp, ctx)
            if right is None:
                return None
            try:
                ok = False
                if isinstance(op, ast.Gt):
                    ok = left > right
                elif isinstance(op, ast.Lt):
                    ok = left < right
                elif isinstance(op, ast.GtE):
                    ok = left >= right
                elif isinstance(op, ast.LtE):
                    ok = left <= right
                elif isinstance(op, ast.Eq):
                    ok = left == right
                elif isinstance(op, ast.NotEq):
                    ok = left != right
                else:
                    raise RuleConditionError(
                        f"unsupported compare op: {type(op).__name__}"
                    )
            except TypeError:
                return None
            if not ok:
                return False
            left = right
        return True
    raise RuleConditionError(f"unsupported node: {type(node).__name__}")


def _build_eval_ctx(
    item: Dict[str, Any],
    history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """构造 evaluate_rule 的评估上下文（task 21）。

    Parameters
    ----------
    item:
        ``parsed_items`` 单条 item（dict，含 code / name / value / unit / ...）。
    history:
        可选历史样本列表（每条 dict 含 ``items_json`` 或 ``items`` 字段）。
        提供时尝试查找与当前 item 同 code 的**最近一次**取值并计算
        ``delta = current - previous``（失败 → delta = None）。

    Returns
    -------
    dict
        含 ``value / unit / ref_low / ref_high / delta / prev_value / code``
        的 ctx；evidence 模板可用 ``{K_value} {Cr_value} {abs_delta}`` 等
        占位符渲染。
    """
    cur = item.get("value")
    ctx: Dict[str, Any] = {
        "value": cur,
        "unit": item.get("unit") or "",
        "ref_low": item.get("ref_low"),
        "ref_high": item.get("ref_high"),
        "delta": None,
        "prev_value": None,
        "code": item.get("code") or "",
        "name": item.get("name") or "",
    }
    if not history:
        return ctx

    item_code = str(item.get("code") or item.get("name") or "").strip()
    if not item_code:
        return ctx

    prev_val: Any = None
    # history 通常按时间升序，从尾到头找最近一次匹配
    for h in reversed(history):
        if not isinstance(h, dict):
            continue
        # 支持 items_json 字符串 / items list[dict] / items dict 三种形态
        h_items_raw = h.get("items_json") or h.get("items")
        h_items: List[Dict[str, Any]] = []
        if isinstance(h_items_raw, str):
            h_items = parse_items(h_items_raw)
        elif isinstance(h_items_raw, list):
            for pi in h_items_raw:
                if isinstance(pi, dict):
                    h_items.append(pi)
        elif isinstance(h_items_raw, dict):
            h_items = parse_items(json.dumps(h_items_raw, ensure_ascii=False))
        for pi in h_items:
            code_match = (
                pi.get("code") == item_code
                or pi.get("name") == item_code
            )
            if code_match:
                prev_val = pi.get("value")
                break
        if prev_val is not None:
            break

    if cur is not None and prev_val is not None:
        try:
            ctx["delta"] = float(cur) - float(prev_val)
            ctx["prev_value"] = prev_val
        except (TypeError, ValueError):
            ctx["delta"] = None
            ctx["prev_value"] = None
    return ctx


def _find_all_matching_items(
    rule_items: List[str],
    parsed: List[Dict[str, Any]],
    code_map: Any = None,
) -> List[Dict[str, Any]]:
    """对组合项 rule.items 顺序查找全部匹配项（task 21）。

    每条 rule_item 单独调 :func:`find_matching_item`，跳过缺失的项。
    返回顺序与 ``rule_items`` 一致；任一缺失 → 返回 None（由调用方决定
    整条规则不命中）。
    """
    if not rule_items or not parsed:
        return []
    out: List[Dict[str, Any]] = []
    for ri in rule_items:
        m = find_matching_item([ri], parsed, code_map=code_map)
        if m is None:
            return []
        out.append(m)
    return out


def evaluate_rule(
    rule: Rule,
    parsed_items: List[Dict[str, Any]],
    history: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[bool, Any]:
    """单条 Rule 对单行 LIS（parsed_items + history）的求值（task 21）。

    Parameters
    ----------
    rule:
        ``Rule`` 实例。``rule.items`` 长度 > 1 → 视为「组合项」，condition
        需对每项都成立；condition 含 ``delta`` 关键字 → 需要 history。
    parsed_items:
        该行 LIS 的全部检验项目列表（``parse_items`` 返回值）。
    history:
        可选历史样本列表（一般按时间升序；从尾到头找最近一次匹配）。

    Returns
    -------
    (hit, matched)
        - ``hit=False``：规则不命中；``matched=None``。
        - ``hit=True`` 且 ``len(rule.items)==1``：``matched`` 是该 item dict。
        - ``hit=True`` 且 ``len(rule.items)>1``：``matched`` 是所有匹配 item
          的 list（顺序与 ``rule.items`` 一致），便于 evidence_template 用
          ``{K_value} {Cr_value}`` 分别渲染。

    失败行为：
    - 缺值 / 字段缺失 / delta 不可用 → 视为不命中（不抛异常）。
    - condition 含 ``delta`` 但 history 为空 / 找不到上一次 → delta=None →
      比较视为不命中。
    """
    if not rule.items or not parsed_items:
        return False, None

    uses_delta = "delta" in (rule.condition or "")

    matched_items = _find_all_matching_items(rule.items, parsed_items, code_map=None)
    if not matched_items:
        return False, None

    try:
        tree = parse_condition(rule.condition)
    except RuleConditionError:
        return False, None

    ctx_history = history if uses_delta else None

    if len(matched_items) == 1:
        ctx = _build_eval_ctx(matched_items[0], history=ctx_history)
        try:
            result = _eval_ast(tree, ctx)
        except (RuleConditionError, Exception):
            return False, None
        if result is True:
            return True, matched_items[0]
        return False, None

    # 组合项：condition 需对每项都成立（"全满足"）
    for item in matched_items:
        ctx = _build_eval_ctx(item, history=ctx_history)
        try:
            result = _eval_ast(tree, ctx)
        except (RuleConditionError, Exception):
            return False, None
        if result is not True:
            return False, None
    return True, matched_items


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class Rule:
    """单条规则（来自 YAML）。

    Task 19 扩展字段：
    - ``version``：所属规则版本（YAML 可显式带；load 时回填）。
    - ``updated_at`` / ``updated_by``：版本变更元数据（ISO 日期字符串 +
      操作人 / 系统名），便于人工追溯「这条规则谁在什么时候改过」。
    """

    rule_id: str
    items: List[str] = field(default_factory=list)
    condition: str = ""
    severity: str = "info"
    evidence_template: str = ""
    source: str = ""                # YAML 文件路径（load 时回填）
    version: str = "v4"             # task 19 启用 registry 时升级
    description: str = ""           # 业务说明（可选；YAML 可带 description）
    updated_at: str = ""            # task 19；ISO 日期 / datetime 字符串
    updated_by: str = ""            # task 19；操作人或系统名（如 "zhang.lin"）

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def signature(self) -> Tuple[str, ...]:
        """规则的可比对签名：除元数据外的业务字段。

        用于 ``diff_rule_versions`` 判断两条 rule_id 相同的规则是否**有变化**
        （变了 → 进 ``changed`` 列表）。元数据（version / source /
        updated_at / updated_by）不参与签名。
        """
        return (
            ",".join(sorted(self.items)),
            self.condition,
            self.severity,
            self.evidence_template,
            self.description,
        )


@dataclass
class RuleHit:
    """单条规则命中（供 TaskResult.rule_hits 序列化）。"""

    rule_id: str
    specimen_id: str
    severity: str
    evidence_text: str
    evidence_line_no: int            # LIS 源文件原始行号（header=1）
    matched_item_name: str           # 命中的检验项目名 / 代码
    matched_item_value: Any = None   # 命中时的原始 value
    matched_item_unit: str = ""      # 单位（缺失为空字符串）
    matched_item_code: Optional[str] = None  # 标准化后的代码（LOINC）
    rule_version: str = "v4"
    evidence_template: str = ""     # 原始模板，便于报告回显

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 加载 / 评估
# ---------------------------------------------------------------------------


def load_rules(paths: List[Path | str]) -> List[Rule]:
    """从 YAML 文件列表加载规则；忽略空文件 / 缺 rule_id 的条目。

    Parameters
    ----------
    paths:
        YAML 路径列表（绝对或相对 ``Path``）；不存在的路径直接跳过。
    """
    rules: List[Rule] = []
    for path in paths:
        p = Path(path)
        if not p.exists():
            continue
        try:
            with p.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh)
        except (OSError, yaml.YAMLError):
            continue
        if not data or not isinstance(data, list):
            continue
        for entry in data:
            if not isinstance(entry, dict):
                continue
            rule_id = str(entry.get("rule_id", "")).strip()
            if not rule_id:
                continue
            severity = str(entry.get("severity", "info")).strip() or "info"
            if severity not in _ALLOWED_SEVERITY:
                # 不抛错：把异常 severity 强制降级为 info 并保留原值于 description。
                description = str(entry.get("description", "")).strip()
                if description:
                    description = f"{description}; invalid_severity={severity!r}"
                else:
                    description = f"invalid_severity={severity!r}"
                entry["description"] = description
                severity = "info"
            rules.append(
                Rule(
                    rule_id=rule_id,
                    items=list(entry.get("items") or []),
                    condition=str(entry.get("condition", "")).strip(),
                    severity=severity,
                    evidence_template=str(entry.get("evidence_template", "")).strip(),
                    source=str(p),
                    version=str(entry.get("version", "v4")).strip() or "v4",
                    description=str(entry.get("description", "")).strip(),
                    updated_at=str(entry.get("updated_at", "")).strip(),
                    updated_by=str(entry.get("updated_by", "")).strip(),
                )
            )
    return rules


# ---------------------------------------------------------------------------
# items_json 解析（spec §2 字段格式）
# ---------------------------------------------------------------------------


def parse_items(items_json: str) -> List[Dict[str, Any]]:
    """把 ``items_json`` 字符串解析为标准化项目列表。

    支持三种形态（spec §2 + 实际 LIS 导出常混杂）：
    1. 扁平 dict ``{"K": 6.4, "Na": 138}`` —— value 取 dict 值。
    2. 嵌套 dict ``{"K": {"value": 6.4, "unit": "mmol/L"}}`` —— 扁平化。
    3. list-of-dict ``[{"code": "K", "value": 6.4, ...}, ...]`` —— 直接映射。

    任何解析失败 / 非预期结构 → 返回空列表（不抛异常）。
    """
    if not items_json or not isinstance(items_json, str):
        return []
    try:
        data = json.loads(items_json)
    except (json.JSONDecodeError, TypeError):
        return []
    return _normalize_items(data)


def _normalize_items(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, list):
        out: List[Dict[str, Any]] = []
        for item in data:
            if isinstance(item, dict):
                out.append(
                    {
                        "code": item.get("code") or item.get("loinc_code"),
                        "name": item.get("name") or item.get("name_zh") or item.get("code"),
                        "value": item.get("value"),
                        "unit": item.get("unit"),
                        "ref_low": item.get("ref_low"),
                        "ref_high": item.get("ref_high"),
                        "abnormal_flag": item.get("abnormal_flag"),
                    }
                )
        return out

    if not isinstance(data, dict):
        return []

    out = []
    # 判断是扁平 dict（value 为 primitive）还是嵌套 dict（value 为 dict）。
    sample_vals = list(data.values())[:3]
    is_flat = bool(sample_vals) and all(
        not isinstance(v, (dict, list)) for v in sample_vals
    )

    for code, value in data.items():
        if is_flat:
            out.append(
                {
                    "code": code,
                    "name": code,
                    "value": value,
                    "unit": None,
                    "ref_low": None,
                    "ref_high": None,
                    "abnormal_flag": None,
                }
            )
        elif isinstance(value, dict):
            out.append(
                {
                    "code": code,
                    "name": code,
                    "value": value.get("value"),
                    "unit": value.get("unit"),
                    "ref_low": value.get("ref_low"),
                    "ref_high": value.get("ref_high"),
                    "abnormal_flag": value.get("abnormal_flag"),
                }
            )
        else:
            # 嵌套但 value 不是 dict —— 与扁平等价。
            out.append(
                {
                    "code": code,
                    "name": code,
                    "value": value,
                    "unit": None,
                    "ref_low": None,
                    "ref_high": None,
                    "abnormal_flag": None,
                }
            )
    return out


# ---------------------------------------------------------------------------
# 命中项匹配（rule.items → items_json 中的某项）
# ---------------------------------------------------------------------------


def _entry_aliases(entry: Any) -> List[str]:
    """把 CodeMap entry 摊成候选别名列表（含括号前短名）。

    例：``LP14786-8`` entry (name_zh="钾", name_en="K (Potassium)") →
    ``["LP14786-8", "钾", "K (Potassium)", "K"]``。
    """
    if entry is None:
        return []
    aliases: List[str] = []
    for attr in ("loinc_code", "name_zh", "name_en"):
        val = getattr(entry, attr, None)
        if val:
            aliases.append(val)
    name_en = getattr(entry, "name_en", None) or ""
    if "(" in name_en:
        short = name_en.split("(", 1)[0].strip()
        if short and short not in aliases:
            aliases.append(short)
    return aliases


def find_matching_item(
    rule_items: List[str],
    parsed: List[Dict[str, Any]],
    code_map: Any = None,
) -> Optional[Dict[str, Any]]:
    """从 ``parsed`` 中找到第一条匹配 ``rule_items`` 的项目。

    匹配优先级（与 spec §2 / §5 LOINC 缺失降级路径一致）：
    1. ``item["code"]`` 在 ``rule_items`` 内（精确）；
    2. ``item["name"]`` 在 ``rule_items`` 内（精确）；
    3. 通过 ``code_map.find_by_name_zh`` 把 ``rule_items`` 解析为 LOINC code，
       再匹配 ``item["code"]``（中文名模糊降级，task 18 升级）；
    4. 子串兜底（rule_item 在 item.name 或 item.code 中）。

    返回 ``None`` 表示未匹配（规则不应触发）。
    """
    if not rule_items or not parsed:
        return None
    targets = set(rule_items)

    # 1 + 2: 直接命中
    for item in parsed:
        code = item.get("code") or ""
        name = item.get("name") or ""
        if code in targets or name in targets:
            return item

    # 3: code_map 模糊降级（仅在提供了 code_map 时启用）。
    #    桥接 LOINC code ↔ LIS 实际项目名：解析 LOINC entry 后，把
    #    ``loinc_code / name_zh / name_en / name_en 括号前的短名`` 一并加入
    #    候选别名。LIS 导出 items_json 多用 ``K`` / ``Na`` 这类短名作为 key，
    #    而规则可能引用 ``LP14786-8``（LOINC code）或 ``钾``（中文名）。
    if code_map is not None:
        for rule_item in rule_items:
            entry = getattr(code_map, "get_entry", lambda _x: None)(rule_item)
            aliases = _entry_aliases(entry)
            if aliases:
                for item in parsed:
                    code = item.get("code") or ""
                    name = item.get("name") or ""
                    if code in aliases or name in aliases:
                        return item

            find = getattr(code_map, "find_by_name_zh", None)
            if find is not None:
                loinc_code = find(rule_item, threshold=0.6)
                if loinc_code:
                    entry2 = getattr(code_map, "get_entry", lambda _x: None)(loinc_code)
                    aliases2 = _entry_aliases(entry2)
                    if aliases2:
                        for item in parsed:
                            code = item.get("code") or ""
                            name = item.get("name") or ""
                            if code in aliases2 or name in aliases2:
                                return item

    # 4: 子串兜底
    for rule_item in rule_items:
        if not rule_item:
            continue
        for item in parsed:
            code = item.get("code") or ""
            name = item.get("name") or ""
            if rule_item in name or rule_item in code:
                return item

    return None


# ---------------------------------------------------------------------------
# 评估入口
# ---------------------------------------------------------------------------


def render_evidence(template: str, item: Dict[str, Any]) -> str:
    """把 ``evidence_template`` 用 item 字段渲染。

    渲染失败（KeyError 等）回退原始模板；``value``/``ref_low``/``ref_high``
    为 ``None`` 时显式渲染为 ``"?"``。
    """
    if not template:
        return ""
    ctx = {
        "value": item.get("value") if item.get("value") is not None else "?",
        "unit": item.get("unit") or "",
        "ref_low": item.get("ref_low") if item.get("ref_low") is not None else "?",
        "ref_high": item.get("ref_high") if item.get("ref_high") is not None else "?",
        "code": item.get("code") or "",
        "name": item.get("name") or "",
    }
    try:
        return str(template).format(**ctx)
    except (KeyError, IndexError, ValueError):
        return template


def _render_multi_evidence(
    template: str,
    primary_item: Dict[str, Any],
    multi_ctx: Dict[str, Any],
) -> str:
    """组合项 / delta 规则的 evidence 渲染（task 21）。

    在 :func:`render_evidence` 的 ctx 基础上叠加 ``multi_ctx``（含
    ``{K_value} {Cr_value} {abs_delta} {prev_value}`` 等占位符）。
    渲染失败 → 回退到只用 primary item 的单 item 渲染；再失败 → 原模板。
    """
    base = render_evidence(template, primary_item)
    if not multi_ctx:
        return base
    try:
        return str(template).format(**{**multi_ctx, "value": primary_item.get("value")})
    except (KeyError, IndexError, ValueError):
        return base


def evaluate(
    rows: List[Dict[str, Any]],
    rules: List[Rule],
    code_map: Any = None,
    line_no_offset: int = 2,
    unit_conversions: Optional[List["UnitConversion"]] = None,
    target_units: Optional[Dict[str, str]] = None,
    warnings: Optional[List["EvaluateWarning"]] = None,
    history: Optional[List[List[Dict[str, Any]]]] = None,
) -> Tuple[List[RuleHit], List[str]]:
    """逐条 LIS 行评估规则；返回 ``(rule_hits, no_match_specimen_ids)``。

    Parameters
    ----------
    rows:
        :func:`io_utils.read_lis_rows` 标准化后的行表（含 specimen_id、
        items_json 等 6 字段）。允许外部预先填充 ``_line_no`` 字段以
        覆盖默认 offset。
    rules:
        已加载的规则列表。
    code_map:
        可选 :class:`code_map.CodeMap` 实例；为 ``None`` 时退化为纯字符串匹配。
    line_no_offset:
        默认行号偏移（header=1 行 + 1-indexed → 数据行从 2 开始）。
        当 ``row`` 中已有 ``_line_no`` 时使用行内值，否则 ``row_idx + offset``。
    unit_conversions:
        已加载的 :class:`UnitConversion` 列表（task 6）。用于单位换算。
    target_units:
        ``{item_code → target_unit}``（task 6）；规则评估前把
        ``matched_item.value`` 按 ``unit`` → ``target_unit`` 换算后再比较。
        未配置时不做换算，保留旧行为。
    warnings:
        可选 warning 收集列表（task 6）；evaluate 内部追加
        :class:`EvaluateWarning`。传 ``None`` 时内部创建但不暴露。
    history:
        可选历史样本列表（task 21）；与 ``rows`` 按下标一一对应。
        当某条规则 ``len(items) > 1`` 或 condition 含 ``delta`` 关键字时，
        取出对应行的 history 喂给 :func:`evaluate_rule`。

    Returns
    -------
    rule_hits:
        所有命中的 RuleHit 列表（不排序；按遍历顺序）。
    no_match_specimen_ids:
        **任何规则都未命中** 的 specimen_id 列表（去重排序）。
        用途：供 pipeline.TaskResult.no_match_specimen_ids 喂给相似检索层兜底。

    Notes
    -----
    失败行为（task 6 / task 21 边界）：

    - 缺 value / unit 时**不抛异常**；当未配置 ``target_units`` 时仍走
      旧 ``safe_eval_condition`` 路径自然返回 False；当配置了
      ``target_units`` 且 unit 与 target 不一致时调用
      :func:`normalize_value`，**失败时记录 warning 并跳过该规则对该行**。
    - **多条件 / 组合项 / delta**（task 21）：路由到 :func:`evaluate_rule`
      处理；命中时 ``evidence_template`` 用 ``{K_value} {Cr_value}`` 等
      占位符渲染（缺失字段渲染为 ``?``）。
    - 任一规则对一行任一项目命中 → 该行不进 no_match；否则进 no_match
      供相似检索层兜底（spec §2）。
    """
    if warnings is None:
        # 内部列表：调用方不传时不暴露（保持 2-tuple 返回签名）。
        warnings = []

    hits: List[RuleHit] = []
    matched_specimens: set = set()
    no_match_specimens: set = set()

    for row_idx, row in enumerate(rows):
        specimen_id = (row.get("specimen_id") or "").strip()
        if not specimen_id:
            continue
        items_json = row.get("items_json") or ""
        parsed = parse_items(items_json)
        if not parsed:
            # items_json 不可解析 / 空 → 视为该行无任何可评估项目，
            # 记录为无命中（兜底路径）。
            no_match_specimens.add(specimen_id)
            continue

        line_no = row.get("_line_no") if isinstance(row, dict) else None
        if not isinstance(line_no, int) or line_no <= 0:
            line_no = row_idx + line_no_offset

        row_matched = False
        for rule in rules:
            uses_delta = "delta" in (rule.condition or "")
            is_combo = len(rule.items) > 1

            if is_combo or uses_delta:
                # 多条件 / 组合项 / delta → 走 evaluate_rule 新路径（task 21）
                row_history: Optional[List[Dict[str, Any]]] = None
                if uses_delta and history is not None and row_idx < len(history):
                    row_history = history[row_idx]
                hit, matched = evaluate_rule(
                    rule, parsed, history=row_history,
                )
                if not hit or matched is None:
                    continue
                # evidence 渲染：组合项 → 用多 item 的字段分别填占位符
                if isinstance(matched, list):
                    multi_ctx: Dict[str, Any] = {}
                    for item in matched:
                        code = str(item.get("code") or item.get("name") or "")
                        if code:
                            multi_ctx[f"{code}_value"] = item.get("value")
                            multi_ctx[f"{code}_unit"] = item.get("unit") or ""
                    # 单 item 也保留 value/unit 占位符
                    primary = matched[0]
                    evidence_text = _render_multi_evidence(
                        rule.evidence_template, primary, multi_ctx,
                    )
                    hit_match_item = primary  # 报告展示用首个 item
                else:
                    multi_ctx = {}
                    ctx = _build_eval_ctx(matched, history=row_history)
                    multi_ctx["value"] = ctx.get("value")
                    multi_ctx["prev_value"] = ctx.get("prev_value")
                    multi_ctx["delta"] = ctx.get("delta")
                    try:
                        abs_delta = abs(ctx["delta"]) if ctx.get("delta") is not None else None
                    except (TypeError, ValueError):
                        abs_delta = None
                    multi_ctx["abs_delta"] = abs_delta
                    evidence_text = render_evidence(rule.evidence_template, matched)
                    hit_match_item = matched
                hits.append(
                    RuleHit(
                        rule_id=rule.rule_id,
                        specimen_id=specimen_id,
                        severity=rule.severity,
                        evidence_text=evidence_text,
                        evidence_line_no=line_no,
                        matched_item_name=str(hit_match_item.get("name") or hit_match_item.get("code") or ""),
                        matched_item_value=hit_match_item.get("value"),
                        matched_item_unit=str(hit_match_item.get("unit") or ""),
                        matched_item_code=hit_match_item.get("code"),
                        rule_version=rule.version,
                        evidence_template=rule.evidence_template,
                    )
                )
                row_matched = True
                continue

            # 单 item 走原路径（向后兼容 task 5/6 全部测试）
            matched_item = find_matching_item(rule.items, parsed, code_map)
            if matched_item is None:
                continue

            item_code = str(matched_item.get("code") or "")
            raw_value = matched_item.get("value")
            raw_unit = matched_item.get("unit")
            raw_unit_str = str(raw_unit).strip() if raw_unit else ""

            eval_value = raw_value
            eval_unit = raw_unit_str

            # 单位归一化（task 6）：当 target_units 配置某 item 的
            # target_unit 且 LIS 给出的 unit 与 target 不一致时，先
            # 转换再求值；转换失败 → warning + 跳过该规则对该行。
            target_unit = target_units.get(item_code) if target_units else None
            if target_unit and target_unit != eval_unit:
                converted = normalize_value(
                    raw_value,
                    raw_unit_str,
                    target_unit,
                    conversions=unit_conversions,
                    item_code=item_code or None,
                )
                if converted is None:
                    warnings.append(EvaluateWarning(
                        specimen_id=specimen_id,
                        rule_id=rule.rule_id,
                        field="unit_convert_failed",
                        code=item_code,
                        message=(
                            f"cannot convert value={raw_value!r} "
                            f"unit={raw_unit_str!r} → target={target_unit!r}; "
                            f"rule skipped (row {line_no})"
                        ),
                    ))
                    continue  # skip this rule for this row
                warnings.append(EvaluateWarning(
                    specimen_id=specimen_id,
                    rule_id=rule.rule_id,
                    field="unit_convert",
                    code=item_code,
                    message=(
                        f"converted {raw_value} {raw_unit_str} → "
                        f"{converted} {target_unit}"
                    ),
                ))
                eval_value = converted
                eval_unit = target_unit

            ctx = {
                "value": eval_value,
                "unit": eval_unit,
                "ref_low": matched_item.get("ref_low"),
                "ref_high": matched_item.get("ref_high"),
            }
            try:
                triggered = safe_eval_condition(rule.condition, ctx)
            except RuleConditionError:
                # 规则本身不合法 → 跳过该条（不静默：可由 lint 在加载期发现）。
                triggered = False
            except Exception:
                # 任何运行时异常 → 不影响业务流。
                triggered = False

            if not triggered:
                continue

            evidence_text = render_evidence(rule.evidence_template, matched_item)
            hits.append(
                RuleHit(
                    rule_id=rule.rule_id,
                    specimen_id=specimen_id,
                    severity=rule.severity,
                    evidence_text=evidence_text,
                    evidence_line_no=line_no,
                    matched_item_name=str(matched_item.get("name") or matched_item.get("code") or ""),
                    matched_item_value=matched_item.get("value"),
                    matched_item_unit=str(matched_item.get("unit") or ""),
                    matched_item_code=matched_item.get("code"),
                    rule_version=rule.version,
                    evidence_template=rule.evidence_template,
                )
            )
            row_matched = True

        if row_matched:
            matched_specimens.add(specimen_id)
        else:
            no_match_specimens.add(specimen_id)

    return hits, sorted(no_match_specimens - matched_specimens)


# ---------------------------------------------------------------------------
# 入口便捷函数
# ---------------------------------------------------------------------------


def evaluate_with_files(
    rows: List[Dict[str, Any]],
    rule_paths: List[Path | str],
    code_map: Any = None,
    unit_conversions: Optional[List["UnitConversion"]] = None,
    target_units: Optional[Dict[str, str]] = None,
    warnings: Optional[List["EvaluateWarning"]] = None,
) -> Tuple[List[RuleHit], List[str]]:
    """``load_rules`` + ``evaluate`` 一站式接口（CLI / pipeline 友好）。

    task 6 增加 ``unit_conversions`` / ``target_units`` / ``warnings`` 透传。
    """
    rules = load_rules(rule_paths)
    return evaluate(
        rows,
        rules,
        code_map=code_map,
        unit_conversions=unit_conversions,
        target_units=target_units,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 单位换算（task 6）
# ---------------------------------------------------------------------------
#
# 数据契约（``data/rules/units.yaml``）::
#
#     conversions:
#       - item_code: K
#         src_unit: mmol/L
#         dst_unit: mEq/L
#         factor: 1.0
#         offset: 0.0
#
# 调用入口：
# - :func:`load_unit_conversions` 加载 YAML；
# - :func:`normalize_value`  做单值换算（缺失 value/unit 返回 None 而不抛异常）；
# - :func:`evaluate`  的 ``target_units`` + ``unit_conversions`` 参数在评估
#   前自动归一；转换失败写 warning + 跳过该规则对该行（task 6 边界）。
#
# 临床常用换算（节选自 units.yaml）：
# - 电解质（K/Na/Cl）mmol/L ↔ mEq/L：factor=1.0
# - Glu mg/dL → mmol/L：factor=0.0555
# - Cr mg/dL → μmol/L：factor=88.4
# - BUN mg/dL → mmol/L：factor=0.357
# - Hb g/dL → g/L：factor=10.0


@dataclass
class UnitConversion:
    """单条单位换算条目（task 6）。

    公式：``dst_value = src_value * factor + offset``
    """

    item_code: str       # 检验项目代码（与 LIS 导出 items_json 中 code 一致）
    src_unit: str        # 源单位
    dst_unit: str        # 目标单位
    factor: float = 1.0
    offset: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvaluateWarning:
    """evaluate() 收集的运行时 warning（task 6）。

    字段：
    - specimen_id: 触发 warning 的标本。
    - rule_id: 关联的规则（缺失字段类 warning 时填 ``rule.rule_id``）。
    - field: 触发 warning 的字段名（``unit_convert`` / ``unit_convert_failed``）。
    - code: 关联的检验项目代码（缺失字段时为 ``matched_item.code``）。
    - message: 人类可读的描述。
    """

    specimen_id: str
    rule_id: str
    field: str
    message: str
    code: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_unit_conversions(path: Path | str) -> List[UnitConversion]:
    """从 YAML 文件加载单位换算表（task 6）。

    期望结构::

        conversions:
          - item_code: K
            src_unit: mmol/L
            dst_unit: mEq/L
            factor: 1.0
            offset: 0.0

    不存在 / 解析失败 → 返回空列表（与 :func:`load_rules` 行为一致）。
    """
    p = Path(path)
    if not p.exists():
        return []
    try:
        with p.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except (OSError, yaml.YAMLError):
        return []
    if not data or not isinstance(data, dict):
        return []
    raw = data.get("conversions", [])
    if not isinstance(raw, list):
        return []
    out: List[UnitConversion] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        item_code = str(entry.get("item_code", "")).strip()
        src_unit = str(entry.get("src_unit", "")).strip()
        dst_unit = str(entry.get("dst_unit", "")).strip()
        if not item_code or not src_unit or not dst_unit:
            continue
        try:
            factor = float(entry.get("factor", 1.0))
        except (TypeError, ValueError):
            factor = 1.0
        try:
            offset = float(entry.get("offset", 0.0))
        except (TypeError, ValueError):
            offset = 0.0
        out.append(UnitConversion(
            item_code=item_code,
            src_unit=src_unit,
            dst_unit=dst_unit,
            factor=factor,
            offset=offset,
        ))
    return out


def normalize_value(
    value: Any,
    unit: str | None,
    target_unit: str,
    conversions: Optional[List[UnitConversion]] = None,
    item_code: Optional[str] = None,
) -> Optional[float]:
    """把 ``value`` 从 ``unit`` 换算到 ``target_unit``（task 6）。

    返回 ``float`` 或 ``None``（**不抛异常**）：

    - ``value`` 为 ``None`` 或不可转 ``float`` → ``None``
    - ``unit`` 为空 / ``None`` → ``None``
    - ``src_unit == dst_unit`` → ``float(value)``
    - 在 ``conversions`` 中找到 ``(item_code?, src_unit, dst_unit)``
      → ``value * factor + offset``
    - 未找到换算 → ``None``

    Parameters
    ----------
    conversions:
        已加载的 :class:`UnitConversion` 列表。
    item_code:
        检验项目代码；优先按 ``(item_code, src_unit, dst_unit)`` 精确匹配，
        未命中再退化为按 ``(src_unit, dst_unit)`` 全局匹配。
    """
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if unit is None or not str(unit).strip():
        return None
    src = str(unit).strip()
    dst = str(target_unit).strip()
    if src == dst:
        return v
    if conversions:
        match: Optional[UnitConversion] = None
        if item_code:
            # 提供 item_code 时只精确匹配 (item_code, src, dst)；
            # **不**退化为全局 (src, dst) 匹配 —— 不同 item 即使单位对
            # 相同，换算系数也可能不同（K mg/dL→mmol/L ≠ Glu mg/dL→mmol/L），
            # 用错 item 的因子会得到错误的换算结果。
            for c in conversions:
                if c.item_code == item_code and c.src_unit == src and c.dst_unit == dst:
                    match = c
                    break
        else:
            # 未提供 item_code 时按 (src_unit, dst_unit) 全局匹配（兜底）。
            for c in conversions:
                if c.src_unit == src and c.dst_unit == dst:
                    match = c
                    break
        if match is not None:
            return v * match.factor + match.offset
    return None


# ---------------------------------------------------------------------------
# 规则版本注册 + diff 工具（task 19）
# ---------------------------------------------------------------------------
#
# 数据契约：
# - 每条 Rule 带 ``version`` 字段（YAML 可显式声明；load 时回填）。
# - ``RuleRegistry.add_version(rules, version=None)`` 把一组规则注册到一个
#   版本号下；同一 rule_id 重复注册同版本 → 后者覆盖前者（最终态一致）。
# - ``diff_rule_versions(rules_old, rules_new, rows=None, ...)`` 输出
#   :class:`DiffReport`：added / removed / changed 规则列表 +
#   （可选）对一组样本 rows 跑两次 evaluate 得到的命中数差异聚合。
#
# 业务背景（spec §3 故事 B + research.md「干系人与子系统」备注）：
# - 信息科周五对齐规则时改 critical.yaml → 周一上班前用 ``replay
#   --rule-version v3 / v4`` 重放上周样本，对比 DiffReport。
# - 「命中数差异聚合」是关键：规则变化后**不应让上周的危急漏报**——
#   DiffReport.hit_delta > 0 时配合 ``per_specimen_diff`` 定位新规对哪些
#   标本多报 / 漏报。
#
# 复用 PyHealth 哪里：
# - 不依赖 torch；纯 dict / dataclass 实现。
# - 借鉴 ``pyhealth/datasets`` 多版本数据集管理思路，但**不依赖**外部
#   dataset 对象；registry 只管理「一组 Rule ↔ 一个 version 字符串」映射。

from typing import Dict as _Dict, Tuple as _Tuple, Iterable as _Iterable


class RuleRegistry:
    """多版本规则注册表（task 19）。

    用法::

        registry = RuleRegistry()
        registry.add_version(load_rules([critical_v3_yaml]), version="v3")
        registry.add_version(load_rules([critical_v4_yaml]), version="v4")
        rules_v3 = registry.get_version("v3")
        report = diff_rule_versions(rules_v3, registry.get_version("v4"))
    """

    def __init__(self) -> None:
        self._versions: _Dict[str, List[Rule]] = {}
        # 后插入优先（默认按调用顺序排序）；暴露 ``insertion_order`` 便于
        # ``latest_version`` 选择「最后注册的版本」作为当前默认。
        self._order: List[str] = []

    def add_version(
        self,
        rules: List[Rule],
        version: Optional[str] = None,
        overwrite: bool = True,
    ) -> str:
        """注册一组规则到指定 ``version``。

        Parameters
        ----------
        rules:
            规则列表（一般是 ``load_rules`` 返回值）。
        version:
            版本号字符串（例 ``"v3"`` / ``"v4"``）。缺省时尝试从规则自身
            ``rule.version`` 推断：若全部规则 version 一致 → 用该值；否则
            抛 ``ValueError``（避免沉默错配）。
        overwrite:
            已存在同版本时是否覆盖。``False`` 时返回已有版本号 + 不写入。

        Returns
        -------
        str
            实际注册的版本号。
        """
        if version is None:
            versions_in_rules = {r.version for r in rules if r.version}
            if len(versions_in_rules) == 1:
                version = next(iter(versions_in_rules))
            else:
                raise ValueError(
                    "add_version 需要显式 version 参数（规则 version 不一致或全空）"
                )

        version = str(version).strip()
        if not version:
            raise ValueError("version 不能为空")

        # 给每条规则回填 version（若其自身 version 为空）。
        normalized: List[Rule] = []
        for r in rules:
            if not r.version:
                # 不修改原 dataclass（frozen=False 但为了外部观察一致新建）
                r.version = version
            normalized.append(r)

        if version in self._versions and not overwrite:
            return version

        self._versions[version] = list(normalized)
        if version not in self._order:
            self._order.append(version)
        return version

    def get_version(self, version: str) -> List[Rule]:
        """获取指定版本的规则列表；不存在 → 空列表（不抛错）。"""
        return list(self._versions.get(str(version), []))

    def has_version(self, version: str) -> bool:
        return str(version) in self._versions

    def versions(self) -> List[str]:
        """返回已注册的所有版本号，按插入顺序。"""
        return list(self._order)

    def latest_version(self) -> Optional[str]:
        """最近一次注册（add_version 调用）的版本号；空注册表 → None。"""
        return self._order[-1] if self._order else None

    def all_rules(self) -> List[Rule]:
        """返回所有版本的规则（不去重；含每个版本的元数据）。"""
        out: List[Rule] = []
        for v in self._order:
            out.extend(self._versions[v])
        return out

    def __len__(self) -> int:
        return len(self._order)


@dataclass
class DiffReport:
    """两版本规则的差异报告（task 19）。

    字段语义：
    - ``version_old`` / ``version_new``：对比的版本号（便于审计追溯）。
    - ``added``：仅在新版本出现的 Rule 列表。
    - ``removed``：仅在旧版本出现的 Rule 列表。
    - ``changed``：rule_id 相同但业务字段不同的 ``(old, new)`` 元组列表。
    - ``unchanged_rule_ids``：业务字段完全一致的 rule_id 列表。
    - ``hit_diff_old`` / ``hit_diff_new``：若 ``diff_rule_versions`` 收到
      ``rows`` 则对每版跑 :func:`evaluate` 得到总命中数；否则为 ``0``。
    - ``hit_delta`` = ``hit_diff_new - hit_diff_old``。
    - ``per_specimen_diff``：按 specimen 维度聚合 ``{old_hits, new_hits}``；
      正值表示新版本对该标本多命中，负值表示少命中。

    说明：
    - ``hit_diff_*`` 仅作辅助诊断：规则变化不应让「上周危急漏报」—
      但**不**自动拒绝发布，仍由人工（信息科 / 检验师）核对 report 后
      决定是否推送新版本。
    """

    version_old: str
    version_new: str
    added: List[Rule] = field(default_factory=list)
    removed: List[Rule] = field(default_factory=list)
    changed: List[_Tuple[Rule, Rule]] = field(default_factory=list)
    unchanged_rule_ids: List[str] = field(default_factory=list)
    hit_diff_old: int = 0
    hit_diff_new: int = 0
    hit_delta: int = 0
    per_specimen_diff: _Dict[str, _Tuple[int, int]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version_old": self.version_old,
            "version_new": self.version_new,
            "added": [r.to_dict() for r in self.added],
            "removed": [r.to_dict() for r in self.removed],
            "changed": [
                {"old": old.to_dict(), "new": new.to_dict()}
                for old, new in self.changed
            ],
            "unchanged_rule_ids": list(self.unchanged_rule_ids),
            "hit_diff_old": self.hit_diff_old,
            "hit_diff_new": self.hit_diff_new,
            "hit_delta": self.hit_delta,
            "per_specimen_diff": {
                k: {"old_hits": v[0], "new_hits": v[1]}
                for k, v in self.per_specimen_diff.items()
            },
        }

    @property
    def n_added(self) -> int:
        return len(self.added)

    @property
    def n_removed(self) -> int:
        return len(self.removed)

    @property
    def n_changed(self) -> int:
        return len(self.changed)

    @property
    def has_diff(self) -> bool:
        return bool(self.added or self.removed or self.changed or self.hit_delta)


def diff_rule_versions(
    rules_old: List[Rule],
    rules_new: List[Rule],
    rows: Optional[List[Dict[str, Any]]] = None,
    code_map: Any = None,
    version_old: str = "",
    version_new: str = "",
    unit_conversions: Optional[List["UnitConversion"]] = None,
    target_units: Optional[Dict[str, str]] = None,
) -> DiffReport:
    """对比两版本规则的差异（task 19）。

    Parameters
    ----------
    rules_old / rules_new:
        旧 / 新版本规则列表（一般由 :func:`load_rules` 或
        :meth:`RuleRegistry.get_version` 提供）。
    rows:
        可选 LIS 样本行列表；提供时跑两次 :func:`evaluate` 累计每版的
        命中数与每 specimen 命中数差异。
    code_map:
        透传给 :func:`evaluate`（中文名 → LOINC code 解析）。
    version_old / version_new:
        版本号字符串，仅写入 ``DiffReport`` 用于审计追溯；缺省时从
        规则自身的 ``rule.version`` 推断（全一致则用，否则留空）。
    unit_conversions / target_units:
        透传给 :func:`evaluate`（task 6 单位换算参数）。

    Returns
    -------
    :class:`DiffReport`

    失败模式（task 6 / spec §5 一致）：
    - ``rows`` 给出但 :func:`evaluate` 抛错 → 捕获异常并把 ``hit_*``
      置 ``0``，DiffReport 仍产出（不阻塞业务流）。
    - ``rules_old`` / ``rules_new`` 含重复 rule_id → 按首次出现计；
      :class:`RuleRegistry` 已通过覆盖语义避免重复。
    """
    # 1) 版本号推断
    if not version_old and rules_old:
        vs = {r.version for r in rules_old if r.version}
        version_old = next(iter(vs)) if len(vs) == 1 else ""
    if not version_new and rules_new:
        vs = {r.version for r in rules_new if r.version}
        version_new = next(iter(vs)) if len(vs) == 1 else ""

    old_by_id: _Dict[str, Rule] = {r.rule_id: r for r in rules_old}
    new_by_id: _Dict[str, Rule] = {r.rule_id: r for r in rules_new}

    added: List[Rule] = []
    removed: List[Rule] = []
    changed: List[_Tuple[Rule, Rule]] = []
    unchanged: List[str] = []

    for rid, new_rule in new_by_id.items():
        if rid not in old_by_id:
            added.append(new_rule)
        elif old_by_id[rid].signature() != new_rule.signature():
            changed.append((old_by_id[rid], new_rule))
        else:
            unchanged.append(rid)

    for rid, old_rule in old_by_id.items():
        if rid not in new_by_id:
            removed.append(old_rule)

    report = DiffReport(
        version_old=version_old,
        version_new=version_new,
        added=added,
        removed=removed,
        changed=changed,
        unchanged_rule_ids=sorted(unchanged),
    )

    # 2) 可选：跑两次 evaluate 计算命中数差异
    if rows:
        try:
            old_hits, _ = evaluate(
                rows,
                rules_old,
                code_map=code_map,
                unit_conversions=unit_conversions,
                target_units=target_units,
            )
            new_hits, _ = evaluate(
                rows,
                rules_new,
                code_map=code_map,
                unit_conversions=unit_conversions,
                target_units=target_units,
            )
            report.hit_diff_old = len(old_hits)
            report.hit_diff_new = len(new_hits)
            report.hit_delta = len(new_hits) - len(old_hits)

            # 按 specimen 聚合：含 rows 中所有 specimen（包括双版本都未命中
            # 的 0,0 行）—— 审计追溯需要「这份 rows 跑了、什么也没变」证据。
            from collections import Counter as _Counter
            old_per_spec = _Counter(h.specimen_id for h in old_hits)
            new_per_spec = _Counter(h.specimen_id for h in new_hits)
            all_specs: set = set(old_per_spec) | set(new_per_spec)
            for row in rows:
                if isinstance(row, dict):
                    sid = row.get("specimen_id")
                    if sid:
                        all_specs.add(sid)
            per_spec: _Dict[str, _Tuple[int, int]] = {}
            for spec in sorted(all_specs):
                per_spec[spec] = (old_per_spec.get(spec, 0), new_per_spec.get(spec, 0))
            report.per_specimen_diff = per_spec
        except Exception:
            # 不阻塞业务流：report 仍有结构化差异；命中差异为 0。
            report.hit_diff_old = 0
            report.hit_diff_new = 0
            report.hit_delta = 0
            report.per_specimen_diff = {}

    return report


# ---------------------------------------------------------------------------
# 静态校验（lint）：信息科周五对齐需求前的自查入口
# ---------------------------------------------------------------------------


# lint 严重度等级（独立于 Rule.severity「临床分级」critical/abnormal/info）
# - error:   阻断加载 / 评估，必修
# - warning: 可加载但行为可疑（item 不在 code_map / 字段缺失等）
# - info:    业务建议（description 缺失、模板占位不完整等）
_LINT_SEVERITY_LEVELS: frozenset = frozenset({"error", "warning", "info"})

# lint 问题代码（便于程序化消费 / 文档化）
_LINT_CODE_RULE_ID_MISSING = "RULE_ID_MISSING"
_LINT_CODE_RULE_ID_DUPLICATE = "RULE_ID_DUPLICATE"
_LINT_CODE_ITEMS_EMPTY = "ITEMS_EMPTY"
_LINT_CODE_ITEM_NOT_IN_CODE_MAP = "ITEM_NOT_IN_CODE_MAP"
_LINT_CODE_CONDITION_EMPTY = "CONDITION_EMPTY"
_LINT_CODE_CONDITION_SYNTAX = "CONDITION_SYNTAX"
_LINT_CODE_CONDITION_DISALLOWED_NODE = "CONDITION_DISALLOWED_NODE"
_LINT_CODE_CONDITION_DISALLOWED_NAME = "CONDITION_DISALLOWED_NAME"
_LINT_CODE_SEVERITY_INVALID = "SEVERITY_INVALID"
_LINT_CODE_EVIDENCE_TEMPLATE_EMPTY = "EVIDENCE_TEMPLATE_EMPTY"
_LINT_CODE_DESCRIPTION_EMPTY = "DESCRIPTION_EMPTY"


@dataclass
class RuleIssue:
    """单条 lint 问题（供规则改动前的自查清单 + CLI `rule-lint` 子命令）。

    Task 20 设计要点：
    - ``severity`` 与 ``Rule.severity``（临床分级）解耦，避免命名冲突；
      lint 用 error/warning/info。
    - ``rule_id`` 为问题归属规则的 ID；全局问题（如重复 rule_id）→ ""。
    - ``code`` 稳定字符串，便于 CLI / 飞检报告消费；
      ``message`` 人类可读，``fix_hint`` 给出修复建议。
    """

    severity: str            # "error" / "warning" / "info"
    code: str                # _LINT_CODE_* 之一
    rule_id: str = ""
    message: str = ""
    fix_hint: str = ""
    source: str = ""         # YAML 文件路径（rule.source），便于定位

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _issue(
    severity: str,
    code: str,
    rule_id: str = "",
    message: str = "",
    fix_hint: str = "",
    source: str = "",
) -> RuleIssue:
    """构造 RuleIssue 的便捷工厂；自动校验 severity 合法。"""
    if severity not in _LINT_SEVERITY_LEVELS:
        # lint 自身不应出错；防御性降级。
        severity = "warning"
    return RuleIssue(
        severity=severity,
        code=code,
        rule_id=rule_id,
        message=message,
        fix_hint=fix_hint,
        source=source,
    )


# lint 时 AST 白名单（比 safe_eval_condition 更宽，允许 BinOp；
# task 21 才会真正实现 BinOp 评估，但 lint 接受其语法以减少噪音）
_LINT_ALLOWED_NODES: Tuple[type, ...] = (
    ast.Expression,
    ast.BoolOp, ast.And, ast.Or,
    ast.UnaryOp, ast.Not, ast.USub, ast.UAdd,
    ast.Compare,
    ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.FloorDiv,
    ast.Name, ast.Load,
    ast.Constant,
    ast.Gt, ast.Lt, ast.GtE, ast.LtE, ast.Eq, ast.NotEq,
)


def validate_condition_syntax(condition: Any) -> Optional[str]:
    """条件字符串静态语法校验（不求值，仅检查 AST 是否合法）。

    支持的语法元素：
    - 比较算子：``>`` / ``<`` / ``==`` / ``>=`` / ``<=`` / ``!=``
    - 布尔算子：``and`` / ``or`` / ``not``
    - 算术算子：``+`` / ``-`` / ``*`` / ``/`` / ``%`` / ``//``
    - 一元算子：``-x`` / ``+x`` / ``not x``
    - 字段引用：``value`` / ``unit`` / ``ref_low`` / ``ref_high``
    - 字面量：数字 / 字符串

    Returns
    -------
    Optional[str]
        - ``None`` —— 语法合法
        - 字符串 —— 错误描述（人类可读，含字段 / 算子定位）
    """
    if condition is None:
        return "empty condition"
    cond_str = str(condition)
    if not cond_str.strip():
        return "empty condition"

    try:
        tree = ast.parse(cond_str, mode="eval")
    except SyntaxError as e:
        return f"invalid condition syntax: {cond_str!r} ({e.msg})"

    for node in ast.walk(tree):
        if not isinstance(node, _LINT_ALLOWED_NODES):
            return (
                f"disallowed AST node: {type(node).__name__} "
                f"(allowed: Compare / BoolOp / UnaryOp / BinOp / Name / Constant)"
            )
        if isinstance(node, ast.Name) and node.id not in _ALLOWED_NAMES:
            return (
                f"disallowed field reference: {node.id!r} "
                f"(allowed: {sorted(_ALLOWED_NAMES)})"
            )
    return None


def _code_map_known_items(code_map: Any) -> set:
    """从 code_map 抽取所有已知 item 名（LOINC code / name_zh / 括号前短名）。

    code_map 为 None / 缺方法时返回空集（lint 退化为不校验 item）。
    """
    if code_map is None:
        return set()
    items: set = set()
    # CodeMap 暴露 ``_entries``（dict）或 ``get_entry``；优先用前者批量。
    entries = getattr(code_map, "_entries", None)
    if isinstance(entries, dict):
        for entry in entries.values():
            for alias in _entry_aliases(entry):
                if alias:
                    items.add(alias)
        return items
    # 回退：逐 alias 调用 get_entry
    if hasattr(code_map, "get_entry"):
        # 无索引可用时返回空集（lint 报告 item 未知，但不强校验）
        return set()
    return set()


def lint_rules(
    rules: List[Rule],
    code_map: Any = None,
) -> List[RuleIssue]:
    """对一组 ``Rule`` 做静态校验（加载前 / 加载后均可调用）。

    Parameters
    ----------
    rules:
        ``Rule`` 列表（通常来自 ``load_rules(...)``）。
    code_map:
        可选；提供时校验 ``rule.items`` 是否在 code_map 中存在。
        未提供 → 不校验 item（仅校验 condition / severity / 必填字段）。

    Returns
    -------
    List[RuleIssue]
        问题列表。**不抛异常**（lint 永远返回结构化结果）。
        调用方可按 severity 过滤或写报告。

    Notes
    -----
    校验内容：
    - rule_id 非空（error）
    - rule_id 唯一（error）
    - items 非空（error）
    - items 中每个 code 在 code_map 中存在（warning；code_map=None 跳过）
    - condition 非空 + 语法合法（error）
    - severity 在 _ALLOWED_SEVERITY 中（warning）
    - evidence_template 非空（warning）
    - description 非空（info；纯建议）
    """
    issues: List[RuleIssue] = []
    seen_ids: Dict[str, int] = {}  # rule_id → 首次出现 index

    known_items = _code_map_known_items(code_map)

    for idx, rule in enumerate(rules):
        rid = (rule.rule_id or "").strip()
        src = rule.source or ""

        # 1. rule_id 缺失
        if not rid:
            issues.append(_issue(
                severity="error",
                code=_LINT_CODE_RULE_ID_MISSING,
                rule_id="",
                message="rule_id 缺失或为空",
                fix_hint="在 YAML 条目里显式写 rule_id: 'R-...'",
                source=src,
            ))

        # 2. rule_id 重复
        if rid:
            if rid in seen_ids:
                issues.append(_issue(
                    severity="error",
                    code=_LINT_CODE_RULE_ID_DUPLICATE,
                    rule_id=rid,
                    message=f"rule_id 重复：第 {seen_ids[rid] + 1} 条与第 {idx + 1} 条 rule_id 相同",
                    fix_hint="为重复 rule_id 加上版本后缀（如 R-CRIT-K-001-v2）或合并规则",
                    source=src,
                ))
            else:
                seen_ids[rid] = idx

        # 3. items 为空
        if not rule.items:
            issues.append(_issue(
                severity="error",
                code=_LINT_CODE_ITEMS_EMPTY,
                rule_id=rid,
                message="items 为空；规则不会命中任何项目",
                fix_hint="在 items 列表里填至少一个 LOINC code / 中文名 / 短名",
                source=src,
            ))
        elif known_items:
            for item in rule.items:
                if item not in known_items:
                    issues.append(_issue(
                        severity="warning",
                        code=_LINT_CODE_ITEM_NOT_IN_CODE_MAP,
                        rule_id=rid,
                        message=(
                            f"item {item!r} 不在 code_map 中（code_map 含 "
                            f"{len(known_items)} 个别名）"
                        ),
                        fix_hint=(
                            "检查 LOINC code 拼写 / 确认 data/code_maps/"
                            "loinc_zh.csv 已收录 / 或在 YAML 用 name_zh"
                        ),
                        source=src,
                    ))

        # 4. condition 校验
        cond_err = validate_condition_syntax(rule.condition)
        if cond_err is not None:
            # 区分"空条件"与"语法错误"
            if "empty" in cond_err:
                issues.append(_issue(
                    severity="error",
                    code=_LINT_CODE_CONDITION_EMPTY,
                    rule_id=rid,
                    message=f"condition 为空：{cond_err}",
                    fix_hint="在 condition 字段写形如 'value > 6.0 or value < 2.5' 的表达式",
                    source=src,
                ))
            elif "disallowed field reference" in cond_err:
                issues.append(_issue(
                    severity="error",
                    code=_LINT_CODE_CONDITION_DISALLOWED_NAME,
                    rule_id=rid,
                    message=cond_err,
                    fix_hint=f"字段名仅允许 {sorted(_ALLOWED_NAMES)}",
                    source=src,
                ))
            elif "disallowed AST node" in cond_err:
                issues.append(_issue(
                    severity="error",
                    code=_LINT_CODE_CONDITION_DISALLOWED_NODE,
                    rule_id=rid,
                    message=cond_err,
                    fix_hint="仅允许数值比较 / 布尔算子 / 算术算子 / 字段引用",
                    source=src,
                ))
            else:
                issues.append(_issue(
                    severity="error",
                    code=_LINT_CODE_CONDITION_SYNTAX,
                    rule_id=rid,
                    message=cond_err,
                    fix_hint="检查 condition 的 Python 语法（and / or / not / 比较算子）",
                    source=src,
                ))

        # 5. severity 校验（注意：load_rules 已自动降级非法 severity；
        # 这里再 lint 一遍，给规则作者显式提示）
        #    - 直接判定 rule.severity 不在白名单（用户绕过 load_rules 时）；
        #    - 或 description 含 ``invalid_severity=...`` 标记（load_rules 写入的，
        #      表明原始 severity 被自动降级为 info）。
        desc = (rule.description or "")
        invalid_sev_match = None
        if "invalid_severity=" in desc:
            # 提取形如 "invalid_severity='urgent'" 的原始值
            try:
                after = desc.split("invalid_severity=", 1)[1]
                invalid_sev_match = after.split(";", 1)[0].strip()
            except (IndexError, AttributeError):
                invalid_sev_match = None
        if rule.severity not in _ALLOWED_SEVERITY:
            issues.append(_issue(
                severity="warning",
                code=_LINT_CODE_SEVERITY_INVALID,
                rule_id=rid,
                message=(
                    f"severity {rule.severity!r} 不在 {_ALLOWED_SEVERITY} 内"
                    f"（load_rules 已自动降级为 info）"
                ),
                fix_hint=f"severity 取 critical / abnormal / info 三者之一",
                source=src,
            ))
        elif invalid_sev_match is not None:
            issues.append(_issue(
                severity="warning",
                code=_LINT_CODE_SEVERITY_INVALID,
                rule_id=rid,
                message=(
                    f"severity 原始值 {invalid_sev_match!r} 不在白名单；"
                    f"load_rules 已自动降级为 {rule.severity!r}"
                ),
                fix_hint=f"severity 取 critical / abnormal / info 三者之一",
                source=src,
            ))

        # 6. evidence_template 缺失（warning）
        if not (rule.evidence_template or "").strip():
            issues.append(_issue(
                severity="warning",
                code=_LINT_CODE_EVIDENCE_TEMPLATE_EMPTY,
                rule_id=rid,
                message="evidence_template 为空；报告输出会缺少证据描述",
                fix_hint="在 evidence_template 写形如 'K 值 {value} {unit} 触发危急' 的模板",
                source=src,
            ))

        # 7. description 缺失（info；纯建议）
        if not (rule.description or "").strip():
            issues.append(_issue(
                severity="info",
                code=_LINT_CODE_DESCRIPTION_EMPTY,
                rule_id=rid,
                message="description 为空；信息科 / 检验师难以快速理解规则意图",
                fix_hint="在 description 字段加 1-2 句业务说明（如：'钾 >6.0 需立即通知临床）",
                source=src,
            ))

    return issues


def lint_rules_with_files(
    rule_paths: List[Path | str],
    code_map: Any = None,
) -> List[RuleIssue]:
    """CLI / 一站式入口：load + lint。"""
    rules = load_rules(list(rule_paths))
    return lint_rules(rules, code_map=code_map)


__all__ = [
    "Rule",
    "RuleHit",
    "RuleRegistry",
    "DiffReport",
    "UnitConversion",
    "EvaluateWarning",
    "RuleConditionError",
    "RuleIssue",
    "safe_eval_condition",
    "parse_condition",
    "load_rules",
    "load_unit_conversions",
    "normalize_value",
    "parse_items",
    "find_matching_item",
    "render_evidence",
    "validate_condition_syntax",
    "lint_rules",
    "lint_rules_with_files",
    "evaluate",
    "evaluate_rule",
    "evaluate_with_files",
    "diff_rule_versions",
]