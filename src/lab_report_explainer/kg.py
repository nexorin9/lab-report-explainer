"""kg.py — knowledge graph filtering for similar-case retrieval.

仿 PyHealth/pyhealth/graph/knowledge_graph.py 的 ``KnowledgeGraph`` /
``subgraph`` 接口（同构，但本项目不依赖 torch / torch_geometric）：

- 加载 ``(head, relation, tail)`` 三元组，支持 list 或 CSV/TSV 文件路径。
- ``k_hop_subgraph(seed_codes, k)`` 用 BFS 在邻接表上展开 k 跳子图。
- ``filter_similar_by_kg(candidates, kg, seed_codes, k)`` 让相似检索结果
  与「k 跳知识图谱子图」交叉印证：候选病例的 contributing_items 必须
  至少与子图实体有 min_overlap 个共同节点，否则被过滤掉。
- ``k_hop_subgraph(seed_codes, k, relation_weights)`` 关系类型加权
  （task 28）：treating/contraindicates 等关键关系权重更高，便于过滤
  「相关诊断」vs「关键处置」时区分优先级。
- ``score_subgraph_relevance(subgraph, similar_case_codes, relation_weights)``
  输出子图与候选病例的相关性分数（task 28）。

设计要点：
- **不依赖 torch**：纯 dict + set 的 BFS，便于在信息科工作机 / 容器化
  环境（无 GPU）跑通。
- **失败模式可观测**（spec §5）：缺失 seed / 不可解析 CSV / 字段缺失
  均不抛异常，分别走"空子图 / 空过滤结果 / 跳过该三元组"路径，并写
  warning。
- **不静默推进**（spec §4）：本模块只读计算，不写 audit / 不推进
  业务状态；过滤后的相似病例由调用方决定是否回写到 report。

边界：
- 当 seed_codes 全部不在 KG 中时，返回空子图 + 空过滤结果；调用方
  据此决定相似检索降级路径（仅 KNN，不做 KG 过滤）。
"""
from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------


@dataclass
class Triple:
    """一条 (head, relation, tail) 三元组。"""

    head: str
    relation: str
    tail: str

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


@dataclass
class Subgraph:
    """k 跳子图（本地 dataclass 版，不依赖 torch_geometric）。

    字段：
      - seed_codes: 入参种子节点（去重保序）
      - entities: 子图内全部实体（去重保序；seed 在前，邻居在后）
      - triples: 子图内全部三元组（顺序与加载顺序一致；非 seed → seed 也保留）
      - seed_mask: 与 entities 一一对应的 bool 列表，True 表示该实体是 seed
      - n_hops: 子图扩展跳数
      - relation_set: 子图中出现的关系类型集合（去重）
      - relation_weights: 关系类型加权表（task 28；默认空 dict 即等权 1.0）
      - total_weight: 子图三元组加权总权重（关系权重 × 该关系出现次数）
      - per_relation_weight: 各关系类型在子图内的加权汇总（dict）
    """

    seed_codes: List[str] = field(default_factory=list)
    entities: List[str] = field(default_factory=list)
    triples: List[Triple] = field(default_factory=list)
    seed_mask: List[bool] = field(default_factory=list)
    n_hops: int = 0
    relation_set: List[str] = field(default_factory=list)
    relation_weights: Dict[str, float] = field(default_factory=dict)
    total_weight: float = 0.0
    per_relation_weight: Dict[str, float] = field(default_factory=dict)

    @property
    def n_entities(self) -> int:
        return len(self.entities)

    @property
    def n_triples(self) -> int:
        return len(self.triples)

    def entity_set(self) -> Set[str]:
        return set(self.entities)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed_codes": list(self.seed_codes),
            "entities": list(self.entities),
            "triples": [t.to_dict() for t in self.triples],
            "seed_mask": list(self.seed_mask),
            "n_hops": int(self.n_hops),
            "relation_set": sorted(self.relation_set),
            "n_entities": self.n_entities,
            "n_triples": self.n_triples,
            "relation_weights": {k: float(v) for k, v in self.relation_weights.items()},
            "total_weight": float(self.total_weight),
            "per_relation_weight": {k: float(v) for k, v in self.per_relation_weight.items()},
        }


# ---------------------------------------------------------------------------
# 加载
# ---------------------------------------------------------------------------


def load_triples(
    source: Union[List[Tuple[str, str, str]], str, Path],
) -> List[Triple]:
    """从 list 或 CSV 文件加载三元组。

    CSV 期望列 ``head / relation_type / tail``（task 28 起将 ``relation``
    重命名为 ``relation_type`` 以表达语义）；同时兼容旧版 ``relation``
    列名（取首个非空值）。缺失前 3 列自动兜底使用前 3 列。空单元格 /
    行空 → 跳过 + warning；不抛异常。
    """
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            log.warning("kg file not found: %s", source)
            return []
        triples: List[Triple] = []
        try:
            with open(p, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for line_no, row in enumerate(reader, start=2):
                    head = (row.get("head") or "").strip()
                    # 兼容 relation / relation_type 两种列名
                    relation = (
                        row.get("relation_type")
                        or row.get("relation")
                        or ""
                    ).strip()
                    tail = (row.get("tail") or "").strip()
                    if not (head and relation and tail):
                        log.warning(
                            "kg line %d: missing head/relation/tail, skipped", line_no
                        )
                        continue
                    triples.append(Triple(head=head, relation=relation, tail=tail))
        except (OSError, UnicodeDecodeError) as e:
            log.warning("kg file read failed: %s (%s)", source, e)
            return []
        return triples

    # 列表 / 可迭代路径
    triples: List[Triple] = []
    for idx, item in enumerate(source):
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            log.warning("kg item %d: not a 3-tuple, skipped", idx)
            continue
        h, r, t = item
        if not (h and r and t):
            log.warning("kg item %d: empty field, skipped", idx)
            continue
        triples.append(Triple(head=str(h), relation=str(r), tail=str(t)))
    return triples


# ---------------------------------------------------------------------------
# KnowledgeGraph
# ---------------------------------------------------------------------------


class KnowledgeGraph:
    """本地（non-torch）知识图谱。

    仿 PyHealth ``KnowledgeGraph`` 接口：
    - ``load_triples`` / ``num_entities`` / ``num_relations`` / ``num_triples``
    - ``has_entity`` / ``neighbors(entity, num_hops)``
    - ``k_hop_subgraph(seed_codes, k)`` 返回本地 ``Subgraph`` dataclass
    """

    def __init__(self, triples: Union[List[Tuple[str, str, str]], List[Triple], str, Path]):
        loaded = load_triples(triples) if not isinstance(triples, list) else []
        if not loaded and isinstance(triples, list):
            loaded = load_triples(triples)
        self._triples: List[Triple] = loaded

        # entity / relation 字典（保序，便于审计回溯）
        self._entities: List[str] = []
        self._entity_index: Dict[str, int] = {}
        self._relations: List[str] = []
        self._relation_index: Dict[str, int] = {}
        self._adjacency: Dict[str, Set[str]] = {}
        self._triples_by_node: Dict[str, List[Triple]] = {}

        for t in self._triples:
            for ent in (t.head, t.tail):
                if ent not in self._entity_index:
                    self._entity_index[ent] = len(self._entities)
                    self._entities.append(ent)
                    self._adjacency.setdefault(ent, set())
                    self._triples_by_node.setdefault(ent, [])
            if t.relation not in self._relation_index:
                self._relation_index[t.relation] = len(self._relations)
                self._relations.append(t.relation)
            self._adjacency[t.head].add(t.tail)
            self._adjacency[t.tail].add(t.head)  # 无向，便于 BFS 双向展开
            self._triples_by_node[t.head].append(t)
            self._triples_by_node[t.tail].append(t)

    # ----- 基础信息 -----------------------------------------------------

    @property
    def entities(self) -> List[str]:
        return list(self._entities)

    @property
    def relations(self) -> List[str]:
        return list(self._relations)

    @property
    def triples(self) -> List[Triple]:
        return list(self._triples)

    @property
    def num_entities(self) -> int:
        return len(self._entities)

    @property
    def num_relations(self) -> int:
        return len(self._relations)

    @property
    def num_triples(self) -> int:
        return len(self._triples)

    def has_entity(self, entity: str) -> bool:
        return entity in self._entity_index

    def has_relation(self, relation: str) -> bool:
        return relation in self._relation_index

    # ----- 邻居 / k 跳 ---------------------------------------------------

    def neighbors(self, entity: str, num_hops: int = 1) -> List[str]:
        """BFS 展开 entity 的 num_hops 跳邻居（不含 entity 自身）。"""
        if entity not in self._entity_index or num_hops <= 0:
            return []
        visited: Set[str] = set()
        frontier: Set[str] = {entity}
        for _ in range(num_hops):
            nxt: Set[str] = set()
            for n in frontier:
                for nb in self._adjacency.get(n, set()):
                    if nb not in visited and nb != entity:
                        nxt.add(nb)
            visited.update(frontier)
            frontier = nxt
            if not frontier:
                break
        visited.update(frontier)
        visited.discard(entity)
        # 保序：按 entity 注册顺序输出，便于审计回溯
        return [e for e in self._entities if e in visited]

    # ----- k 跳子图 -----------------------------------------------------

    def k_hop_subgraph(
        self,
        seed_codes: List[str],
        k: int = 2,
        relation_weights: Optional[Dict[str, float]] = None,
        min_weight: float = 0.0,
    ) -> Subgraph:
        """以 seed_codes 为种子做 k 跳 BFS，返回包含这些节点及其关联
        三元组的子图（本地 dataclass 版）。

        task 28 扩展（关系类型加权）：
          - ``relation_weights``: dict[关系名 → 权重]，未声明的关系使用
            DEFAULT_RELATION_WEIGHTS 中的权重，仍未声明则 1.0。等价
            于"全部三元组按关系名加权"。
          - ``min_weight``: 子图构建时仅保留 weight >= min_weight 的
            边（用于过滤"非关键"关系如 measured_by）。

        已知不在 KG 中的 seed 静默跳过；若全部 seed 都不在 KG，返回
        空子图（n_entities=0 / n_triples=0）。
        """
        # 去重保序
        seen: Set[str] = set()
        ordered_seeds: List[str] = []
        for s in seed_codes or []:
            if not s:
                continue
            if s in seen:
                continue
            seen.add(s)
            ordered_seeds.append(s)

        weights = resolve_relation_weights(relation_weights)

        in_kg_seeds = [s for s in ordered_seeds if s in self._entity_index]
        if not in_kg_seeds:
            return Subgraph(
                seed_codes=ordered_seeds,
                entities=[],
                triples=[],
                seed_mask=[],
                n_hops=int(k),
                relation_set=[],
                relation_weights=dict(weights),
                total_weight=0.0,
                per_relation_weight={},
            )

        # BFS 收集 k 跳节点（无向）
        if k <= 0:
            # k=0 仅保留 seed 本身
            collected: Set[str] = set(in_kg_seeds)
        else:
            collected: Set[str] = set(in_kg_seeds)
            frontier: Set[str] = set(in_kg_seeds)
            for _ in range(k):
                nxt: Set[str] = set()
                for n in frontier:
                    for nb in self._adjacency.get(n, set()):
                        if nb not in collected:
                            nxt.add(nb)
                if not nxt:
                    break
                collected.update(nxt)
                frontier = nxt

        # 实体按"seed 在前 + 注册顺序"输出
        entities: List[str] = list(in_kg_seeds) + [
            e for e in self._entities if e in collected and e not in in_kg_seeds
        ]
        seed_mask = [e in set(in_kg_seeds) for e in entities]

        # 收集子图内的三元组（端点全部在 collected 内）；按 min_weight 过滤
        triples_in: List[Triple] = []
        for e in collected:
            for t in self._triples_by_node.get(e, []):
                if t.head in collected and t.tail in collected and t not in triples_in:
                    if weights.get(t.relation, 1.0) >= min_weight:
                        triples_in.append(t)

        relation_set: Set[str] = {t.relation for t in triples_in}
        per_relation_weight: Dict[str, float] = {}
        for t in triples_in:
            per_relation_weight[t.relation] = per_relation_weight.get(
                t.relation, 0.0
            ) + float(weights.get(t.relation, 1.0))
        total_weight = sum(per_relation_weight.values())

        return Subgraph(
            seed_codes=ordered_seeds,
            entities=entities,
            triples=triples_in,
            seed_mask=seed_mask,
            n_hops=int(k),
            relation_set=sorted(relation_set),
            relation_weights=dict(weights),
            total_weight=float(total_weight),
            per_relation_weight=dict(per_relation_weight),
        )


# ---------------------------------------------------------------------------
# 过滤相似候选
# ---------------------------------------------------------------------------


def filter_similar_by_kg(
    similar_cases: List[Any],  # List[SimilarCase]，避免循环依赖
    kg: KnowledgeGraph,
    seed_codes: List[str],
    k: int = 2,
    min_overlap: int = 1,
) -> Tuple[List[Any], List[Any], Dict[str, Any]]:
    """用 k 跳知识图谱子图过滤相似候选。

    思路（spec §5 相似检索兜底 + KG 过滤）：
      1) 取 ``kg.k_hop_subgraph(seed_codes, k)`` 得到与查询相关的实体集合；
      2) 遍历每个候选的 ``contributing_items``（List[(code, z_score)]），
         与子图实体集合求交集 → ``overlap_count``；
      3) ``overlap_count >= min_overlap`` 视为「与查询同源相关」，保留；
         否则归入 removed（KG 过滤掉的不相关候选）。

    边界：
      - ``similar_cases`` 为空 → 返回 ``([], [], info)``；
      - 子图实体为空（seed 全部不在 KG 中）→ 不做过滤，全部保留，info
        标注 ``kg_empty=True`` 供上游 pipeline 决定是否降级；
      - ``min_overlap <= 0`` → 全部保留。

    Returns
    -------
    (kept, removed, info)
        kept:    保留的相似候选（按入参顺序）
        removed: 被过滤掉的相似候选（按入参顺序）
        info:    {n_input, n_kept, n_removed, subgraph_n_entities,
                  subgraph_n_triples, kg_empty, seed_codes}
    """
    if min_overlap <= 0:
        return list(similar_cases), [], {
            "n_input": len(similar_cases),
            "n_kept": len(similar_cases),
            "n_removed": 0,
            "subgraph_n_entities": 0,
            "subgraph_n_triples": 0,
            "kg_empty": True,
            "seed_codes": list(seed_codes or []),
            "note": "min_overlap<=0, filter bypassed",
        }

    sub = kg.k_hop_subgraph(seed_codes, k)
    sub_entities = sub.entity_set()
    kg_empty = sub.n_entities == 0

    if kg_empty:
        # KG 不覆盖 seed → 不做过滤；上游 pipeline 据此决定降级路径
        return list(similar_cases), [], {
            "n_input": len(similar_cases),
            "n_kept": len(similar_cases),
            "n_removed": 0,
            "subgraph_n_entities": 0,
            "subgraph_n_triples": 0,
            "kg_empty": True,
            "seed_codes": list(seed_codes or []),
            "note": "kg empty for seed_codes, filter bypassed",
        }

    kept: List[Any] = []
    removed: List[Any] = []
    for case in similar_cases:
        codes = [c for c, _ in (case.contributing_items or [])]
        overlap = sum(1 for c in codes if c in sub_entities)
        if overlap >= min_overlap:
            kept.append(case)
        else:
            removed.append(case)

    return kept, removed, {
        "n_input": len(similar_cases),
        "n_kept": len(kept),
        "n_removed": len(removed),
        "subgraph_n_entities": sub.n_entities,
        "subgraph_n_triples": sub.n_triples,
        "kg_empty": False,
        "seed_codes": list(seed_codes or []),
        "k": int(k),
        "min_overlap": int(min_overlap),
    }


# ---------------------------------------------------------------------------
# 关系类型加权（task 28：本体链推理）
# ---------------------------------------------------------------------------


# task 28 默认权重：处置（treat_with）最高，禁忌（contraindicates）次之，
# 临床发现（has_finding）再次；监测方法（measured_by）权重最低（仅用于
# 实验室溯源，与"是否相关病例"无直接关系）。调用方可显式覆盖。
DEFAULT_RELATION_WEIGHTS: Dict[str, float] = {
    "treat_with": 2.0,
    "contraindicates": 3.0,
    "has_finding": 1.5,
    "indicates": 1.2,
    "monitor_with": 1.0,
    "associated_with": 1.0,
    "measured_by": 0.5,
}


def resolve_relation_weights(
    user_weights: Optional[Dict[str, float]],
) -> Dict[str, float]:
    """合并默认权重与用户权重（用户权重优先）。返回新 dict。"""
    merged: Dict[str, float] = dict(DEFAULT_RELATION_WEIGHTS)
    if user_weights:
        for k, v in user_weights.items():
            try:
                merged[str(k)] = float(v)
            except (TypeError, ValueError):
                log.warning("kg relation_weights[%r]=%r not numeric, skipped", k, v)
    return merged


def render_subgraph_ascii(subgraph: Subgraph, max_nodes: int = 20) -> str:
    """把 ``Subgraph`` 渲染为人类可读的 ASCII 文本（task 29）。

    设计：
      - 头部元信息：n_hops / n_entities / n_triples / total_weight
      - Seeds 段：单独列出 seed 节点（带 ``[seed]`` 标记）
      - Triples 段：每行 ``head --[relation]--> tail``；按加载顺序输出
      - ``max_nodes`` 限定输出实体数（truncated 段提示 + 不完整 triples 数）
      - 空子图 → 仅返回元信息 + "No entities found."
      - 节点名 / 关系名 sanitization：保留原样；ASCII 安全即可

    Returns
    -------
    str
        多行 ASCII 文本（带换行符）。可直接嵌入 Markdown 报告 / 终端打印。
    """
    lines: List[str] = []
    lines.append("Knowledge Graph Subgraph")
    lines.append(
        f"  hops: {subgraph.n_hops} | entities: {subgraph.n_entities} | "
        f"triples: {subgraph.n_triples} | total_weight: {subgraph.total_weight:.2f}"
    )

    if subgraph.n_entities == 0:
        lines.append("")
        lines.append("No entities found.")
        return "\n".join(lines)

    # Seeds 段
    seed_set = set(subgraph.seed_codes)
    lines.append("")
    lines.append(f"Seeds ({len(subgraph.seed_codes)}):")
    if subgraph.seed_codes:
        for s in subgraph.seed_codes:
            in_kg = "✓" if s in subgraph.entity_set() else "✗"
            lines.append(f"  [seed] {in_kg} {s}")
    else:
        lines.append("  (none)")

    # Entities 段（受 max_nodes 限制）
    visible_entities = list(subgraph.entities)
    truncated = len(visible_entities) > max_nodes
    if truncated:
        visible_entities = visible_entities[:max_nodes]

    lines.append("")
    lines.append(
        f"Entities ({len(visible_entities)}{'+' if truncated else ''}):"
    )
    for ent in visible_entities:
        marker = "[seed]" if ent in seed_set else "       "
        lines.append(f"  {marker} {ent}")
    if truncated:
        hidden = len(subgraph.entities) - max_nodes
        lines.append(f"  ... ({hidden} more entities truncated)")

    # Triples 段（仅显示端点都在可见实体集内的三元组）
    visible_set = set(visible_entities)
    visible_triples = [
        t for t in subgraph.triples if t.head in visible_set and t.tail in visible_set
    ]
    hidden_triples = subgraph.n_triples - len(visible_triples)

    lines.append("")
    lines.append(f"Triples ({len(visible_triples)}):")
    if visible_triples:
        for t in visible_triples:
            weight = float(subgraph.relation_weights.get(t.relation, 1.0))
            lines.append(f"  {t.head} --[{t.relation} w={weight:.1f}]--> {t.tail}")
    else:
        lines.append("  (none)")
    if hidden_triples > 0:
        lines.append(f"  ... ({hidden_triples} more triples truncated)")

    return "\n".join(lines)


# Mermaid sanitization（mermaid 对节点名 / 边标签里的特殊字符敏感）
_MERMAID_NODE_SAFE_CHARS = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
)


def _mermaid_safe_id(text: str) -> str:
    """生成 mermaid 安全的节点 ID（去掉非字母数字字符 + 用下划线连接）。"""
    chars = []
    for ch in text:
        if ch in _MERMAID_NODE_SAFE_CHARS:
            chars.append(ch)
        else:
            chars.append("_")
    out = "".join(chars).strip("_")
    if not out or not (out[0].isalpha() or out[0] == "_"):
        out = "n_" + out
    return out or "n"


def render_subgraph_mermaid(subgraph: Subgraph) -> str:
    """把 ``Subgraph`` 渲染为 mermaid ``graph LR`` 语法（task 29）。

    设计：
      - 用 ``graph LR``（左到右布局，便于嵌入报告）
      - seed 节点用 ``(( ... ))`` 圆形节点语法高亮
      - 普通节点用 ``[ ... ]`` 矩形节点
      - 边标签用关系名（mermaid 边标签无需 sanitization 严格）
      - 节点 ID 用 ``_mermaid_safe_id()`` 避免特殊字符破坏语法
      - 空子图 → 仅 ``graph LR`` + 空图

    Returns
    -------
    str
        mermaid 语法字符串（多行）。报告 markdown 可用 ```mermaid 围栏块嵌入。
    """
    lines: List[str] = []
    lines.append("graph LR")

    if subgraph.n_entities == 0:
        return "\n".join(lines)

    seed_set = set(subgraph.seed_codes)
    # 已使用的 ID 集合（去重）
    used_ids: Dict[str, str] = {}

    def _node_decl(ent: str) -> str:
        if ent in used_ids:
            return ""
        nid = _mermaid_safe_id(ent)
        # 防止 ID 重名（不同原名 sanitize 后可能撞）
        base = nid
        i = 1
        while nid in used_ids.values():
            i += 1
            nid = f"{base}_{i}"
        used_ids[ent] = nid
        if ent in seed_set:
            return f"    {nid}(({ent}))"
        return f"    {nid}[{ent}]"

    for ent in subgraph.entities:
        decl = _node_decl(ent)
        if decl:
            lines.append(decl)

    for t in subgraph.triples:
        head_id = used_ids.get(t.head) or _mermaid_safe_id(t.head)
        tail_id = used_ids.get(t.tail) or _mermaid_safe_id(t.tail)
        # 补登记（如出现 seed→seed 的三元组两端均未登记；这里 entity_set 已全量登记
        # 故 used_ids 已含所有 entities，此分支不会触发）
        if t.head not in used_ids:
            lines.append(_node_decl(t.head))
            head_id = used_ids[t.head]
        if t.tail not in used_ids:
            lines.append(_node_decl(t.tail))
            tail_id = used_ids[t.tail]
        lines.append(f"    {head_id} -->|{t.relation}| {tail_id}")

    return "\n".join(lines)


def score_subgraph_relevance(
    subgraph: Subgraph,
    similar_case_codes: Iterable[str],
    relation_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """计算 KG 子图与候选相似病例的相关性分数（task 28）。

    算法：
      1) 把 ``similar_case_codes`` 投影到子图实体集合上（去重保序）；
      2) 对子图中每个三元组，若其 head 或 tail 出现在 similar_case_codes
         中，则按 ``relation_weights[relation]`` 累加（"候选节点在子图
         内通过关系连出的加权强度"）；
      3) 总分 = sum(weight * indicator)，并归一化到 [0, 1]（除以
         ``subgraph.total_weight``，避免子图越大分数越高）。

    返回 dict，含：
      - ``overlap_codes``: 候选中出现在子图实体的代码集合
      - ``n_overlap``: overlap 数量
      - ``weighted_hits``: 子图三元组被候选节点的命中数（按 relation 加权）
      - ``subgraph_total_weight``: 子图加权总权重（归一化分母）
      - ``relevance_score``: 归一化相关分数（0~1）
      - ``relation_weights_used``: 实际使用的权重表
      - ``kg_empty``: 子图无实体（=0 分）

    边界：
      - 子图无实体 → relevance_score=0 + kg_empty=True
      - similar_case_codes 为空 / 全部不在子图 → relevance_score=0
      - subgraph.total_weight=0（所有权重被设为 0） → relevance_score=0 + 警告
    """
    weights = resolve_relation_weights(relation_weights)

    sub_entities = subgraph.entity_set()
    case_codes = []
    seen_codes: Set[str] = set()
    for c in similar_case_codes or []:
        if c and c not in seen_codes:
            seen_codes.add(c)
            case_codes.append(c)

    overlap_codes = [c for c in case_codes if c in sub_entities]
    overlap_set = set(overlap_codes)

    if subgraph.n_entities == 0:
        return {
            "overlap_codes": [],
            "n_overlap": 0,
            "weighted_hits": 0.0,
            "subgraph_total_weight": 0.0,
            "relevance_score": 0.0,
            "relation_weights_used": dict(weights),
            "kg_empty": True,
        }

    # 加权命中：每个三元组若端点与 overlap 相交，按 relation 权重累加
    weighted_hits = 0.0
    for t in subgraph.triples:
        if t.head in overlap_set or t.tail in overlap_set:
            weighted_hits += float(weights.get(t.relation, 1.0))

    total_w = float(subgraph.total_weight)
    if total_w <= 0:
        log.warning("kg subgraph total_weight=0 (likely all weights filtered)")
        relevance = 0.0
    else:
        # 把 weighted_hits 用 total_w 归一化；上限 1.0
        relevance = min(1.0, weighted_hits / total_w) if total_w > 0 else 0.0

    return {
        "overlap_codes": overlap_codes,
        "n_overlap": len(overlap_codes),
        "weighted_hits": float(weighted_hits),
        "subgraph_total_weight": total_w,
        "relevance_score": float(relevance),
        "relation_weights_used": dict(weights),
        "kg_empty": False,
    }


__all__ = [
    "Triple",
    "Subgraph",
    "KnowledgeGraph",
    "load_triples",
    "filter_similar_by_kg",
    "DEFAULT_RELATION_WEIGHTS",
    "resolve_relation_weights",
    "score_subgraph_relevance",
    "render_subgraph_ascii",
    "render_subgraph_mermaid",
]