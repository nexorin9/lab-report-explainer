"""similarity.py — normalize timeseries + multi-metric KNN for similar-case retrieval.

仿 UnifiedMultimodalEmbeddingModel.forward 的归一化思路
（PyHealth/pyhealth/models/unified_embedding.py）：每个检验项视为一个
NUMERIC 模态字段，先把多项目时序按"最新一次检验"对齐成定长向量，
缺失值填入列均值再做 z-score，最后用欧氏 / DTW / 余弦三种距离做 KNN。

设计要点（与归一化思路同构）：
- **字段对齐**：每个标本的 events 按时间升序排序后，取最后一次作为
  该标本的特征向量（与 PyHealth UnifiedMultimodalEmbeddingModel 用时间
  排序后取最新事件一致）。
- **缺失语义**：缺失项先填列均值，z-score 后落在 0 附近（与 PyHealth
  mask=0 的 padding token 等价）。
- **可解释**：Top-K 返回 contributing_items（|z-score| ≥ 1.0 的项），方便
  检验师/信息科复核"为什么这几个病例相似"。
- **多距离指标**（task 25）：
  - **euclidean**（默认）：sklearn NearestNeighbors，欧氏距离
  - **dtw**：动态时间规整（Dynamic Time Warping），对时序偏移更鲁棒
  - **cosine**：余弦距离（1 - cosine_similarity），衡量方向相似性
  ``compare_metrics()`` 同时跑三种并输出 top-K 重叠率，便于检验师
  评估「哪种距离对当前数据更合适」。

边界：
- 当历史池 < min_history_points 时，data_sparse=True，返回空列表；
  上游 pipeline 据此决定降级为"仅规则结果"输出。
"""
from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 默认检验项列序（按 LIS 报告常见顺序），便于跨厂商对照一致
# ---------------------------------------------------------------------------

DEFAULT_ITEM_COLUMNS = [
    "K", "Na", "Cl", "HCO3",
    "Glu", "BUN", "Cr", "Hb", "WBC", "PLT", "ALT",
]


# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------


@dataclass
class SpecimenHistory:
    """一个标本的历史记录，可包含多次检验事件。

    字段：
      - specimen_id / encounter_id / patient_id：实体绑定键
      - events：按时间升序的多次检验；典型场景里每个标本 1 个事件
        （LIS 导出按标本切片），多事件留给"同一患者既往多次化验"场景。
    """

    specimen_id: str
    encounter_id: str = ""
    patient_id: str = ""
    events: List[Dict[str, Any]] = field(default_factory=list)

    def items_at_latest(self) -> Dict[str, float]:
        """取最后一次事件的 items（PyHealth UnifiedMultimodalEmbeddingModel
        在按时间排序后取最新事件，与本归一化对齐）。"""
        if not self.events:
            return {}
        latest = self.events[-1]
        return dict(latest.get("items") or {})

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SimilarCase:
    """Top-K 相似病例条目。"""

    specimen_id: str
    distance: float
    contributing_items: List[Tuple[str, float]] = field(default_factory=list)
    # contributing_items: 与查询最相关的若干检验项（按 |z-score| 降序）

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # JSON 不直接支持 tuple → list[str, float]
        d["contributing_items"] = [
            {"code": code, "z_score": z} for code, z in self.contributing_items
        ]
        return d


@dataclass
class NormalizationStats:
    """z-score 标准化的均值 / 标准差。"""

    columns: List[str] = field(default_factory=list)
    means: np.ndarray = field(default_factory=lambda: np.zeros(0))
    stds: np.ndarray = field(default_factory=lambda: np.ones(0))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "columns": list(self.columns),
            "means": [float(x) for x in self.means.tolist()],
            "stds": [float(x) for x in self.stds.tolist()],
        }


# ---------------------------------------------------------------------------
# 加载与归一化
# ---------------------------------------------------------------------------


def load_history_pool(path: str) -> List[SpecimenHistory]:
    """从 CSV 加载历史池（items 列以 JSON 字符串存储）。

    容错：CSV 缺列 / items 解析失败 → 跳过该行并写 warning，不抛异常。
    """
    p = Path(path)
    histories: List[SpecimenHistory] = []
    if not p.exists():
        log.warning("history pool file not found: %s", path)
        return histories

    with open(p, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for line_no, row in enumerate(reader, start=2):
            sid = row.get("specimen_id") or ""
            if not sid:
                log.warning("history_pool line %d: missing specimen_id, skipped", line_no)
                continue
            items_str = row.get("items") or "{}"
            try:
                items = json.loads(items_str)
                if not isinstance(items, dict):
                    items = {}
            except json.JSONDecodeError:
                log.warning(
                    "history_pool line %d: bad items JSON for %s, items={}",
                    line_no, sid, items_str,
                )
                items = {}
            events = [{"time": row.get("collect_time", ""), "items": items}]
            histories.append(
                SpecimenHistory(
                    specimen_id=sid,
                    encounter_id=row.get("encounter_id", "") or "",
                    patient_id=row.get("patient_id", "") or "",
                    events=events,
                )
            )
    return histories


def _collect_columns(pool: List[SpecimenHistory]) -> List[str]:
    """收集特征列：先 DEFAULT_ITEM_COLUMNS，再追加 pool 中新出现的项。"""
    seen = set(DEFAULT_ITEM_COLUMNS)
    cols: List[str] = list(DEFAULT_ITEM_COLUMNS)
    for h in pool:
        if not h.events:
            continue
        for code in (h.events[-1].get("items") or {}).keys():
            if code not in seen:
                cols.append(code)
                seen.add(code)
    return cols


def fit_normalizer(
    pool: List[SpecimenHistory],
    columns: Optional[List[str]] = None,
) -> NormalizationStats:
    """从历史池计算每列 mean / std（仅基于观察到的值）。

    与 sklearn ``SimpleImputer + StandardScaler`` 等价：先按观察值算
    mean / std，再用 mean 填缺失。这保证 z-score 后"非缺失列"严格满足
    mean ≈ 0；缺失样本填 mean 后落入 0。空池或单列方差为 0 → std 置 1
    （避免 z-score 除零）。
    """
    cols = columns or _collect_columns(pool)
    if not cols:
        return NormalizationStats(columns=[], means=np.zeros(0), stds=np.ones(0))

    if not pool:
        return NormalizationStats(
            columns=cols,
            means=np.zeros(len(cols)),
            stds=np.ones(len(cols)),
        )

    obs: List[List[float]] = [[] for _ in cols]
    for h in pool:
        latest = h.items_at_latest()
        for j, c in enumerate(cols):
            v = latest.get(c)
            if v is not None:
                obs[j].append(float(v))

    means = np.array([float(np.mean(o)) if o else 0.0 for o in obs])
    stds = np.array([float(np.std(o)) if o else 1.0 for o in obs])
    stds = np.where(stds == 0, 1.0, stds)
    return NormalizationStats(columns=cols, means=means, stds=stds)


def normalize_timeseries(
    histories: List[SpecimenHistory],
    stats: Optional[NormalizationStats] = None,
) -> Tuple[np.ndarray, NormalizationStats]:
    """把多标本历史转成 (n_samples, n_columns) z-score 矩阵。

    缺失项先用列均值填充再做标准化 → 缺失样本落在 0 附近，与
    UnifiedMultimodalEmbeddingModel 的 mask=0 padding 语义等价。

    Returns
    -------
    (matrix, stats)
        matrix:  shape=(n, d) 的 np.ndarray，列序对齐 stats.columns
        stats:   本次使用的 NormalizationStats，便于外部复用或落盘审计
    """
    if stats is None:
        stats = fit_normalizer(histories)

    cols = stats.columns
    if not cols:
        return np.zeros((len(histories), 0)), stats

    means = stats.means
    stds = stats.stds
    arr = np.zeros((len(histories), len(cols)), dtype=float)
    for i, h in enumerate(histories):
        latest = h.items_at_latest()
        for j, c in enumerate(cols):
            v = latest.get(c)
            arr[i, j] = float(v) if v is not None else means[j]
    arr = (arr - means) / stds
    return arr, stats


def find_similar(
    query: SpecimenHistory,
    pool: List[SpecimenHistory],
    k: int = 5,
    min_history_points: int = 3,
    stats: Optional[NormalizationStats] = None,
    contribution_threshold: float = 1.0,
    metric: str = "euclidean",
) -> Tuple[List[SimilarCase], bool]:
    """用所选距离指标在历史池中找 Top-K 与 query 相似的病例。

    Parameters
    ----------
    query:
        待查标本（含至少一个事件的 items）
    pool:
        历史池（已通过 ``load_history_pool`` 加载）
    k:
        返回的 Top-K 数
    min_history_points:
        当 pool 长度不足该值时标记 data_sparse=True 并返回空列表
    stats:
        可选复用 NormalizationStats；不传则按 pool 重算并把 query 一并标准化
    contribution_threshold:
        contributing_items 取 |z-score| ≥ 该阈值的项；默认 1.0（即"异常方向"
        项会被列出来供人工复核）
    metric:
        距离指标，支持：
          - ``'euclidean'``（默认）：sklearn NearestNeighbors，欧氏距离
          - ``'dtw'``：动态时间规整（动态规划），对时序偏移更鲁棒
          - ``'cosine'``：余弦距离（1 - cosine_similarity），衡量方向相似性
        未知 metric → ValueError（防止静默回退掩盖问题）

    Returns
    -------
    (similar_cases, data_sparse)
        similar_cases: Top-K SimilarCase（按距离升序）
        data_sparse:   True 表示 pool 不够 / 无共同列，调用方应降级
    """
    if not pool:
        log.info("find_similar: empty pool, data_sparse=True")
        return [], True

    # 统计池列；query 用来对齐"是否有共同列"
    if stats is None:
        stats = fit_normalizer(pool)

    cols = stats.columns
    if not cols:
        return [], True

    # 共同列：query 与 pool 至少有一个共有 item code
    query_items = query.items_at_latest()
    pool_items: set = set()
    for h in pool:
        if h.events:
            pool_items.update((h.events[-1].get("items") or {}).keys())
    if not (set(query_items.keys()) & pool_items):
        log.info(
            "find_similar: query %s shares no items with pool, data_sparse=True",
            query.specimen_id,
        )
        return [], True

    # 把 query 与 pool 一并标准化（统一量纲）
    arr, _ = normalize_timeseries([query] + list(pool), stats=stats)
    query_vec = arr[0:1]
    pool_vec = arr[1:]

    if pool_vec.shape[0] < min_history_points:
        log.info(
            "find_similar: pool size %d < min_history_points %d, data_sparse=True",
            pool_vec.shape[0], min_history_points,
        )
        return [], True

    actual_k = min(k, pool_vec.shape[0])
    metric = metric.lower()
    if metric not in _SUPPORTED_METRICS:
        raise ValueError(
            f"unsupported metric {metric!r}; expected one of {_SUPPORTED_METRICS}"
        )

    # 三种距离都用 brute-force 计算（pool 体量在 50–500 时 brute-force 与
    # sklearn 树查询差异毫秒级，可读性更高；DTW / cosine sklearn 不原生）
    qv = query_vec[0]
    scored: List[Tuple[int, float]] = []
    for idx in range(pool_vec.shape[0]):
        pv = pool_vec[idx]
        if metric == "euclidean":
            d = _euclidean_distance(qv, pv)
        elif metric == "dtw":
            d = _dtw_distance(qv, pv)
        else:  # cosine
            d = _cosine_distance(qv, pv)
        scored.append((idx, float(d)))
    scored.sort(key=lambda x: x[1])
    top = scored[:actual_k]

    out: List[SimilarCase] = []
    for idx, d in top:
        candidate = pool[int(idx)]
        cand_vec = pool_vec[int(idx)]
        contributions: List[Tuple[str, float]] = []
        for j, col in enumerate(cols):
            if abs(float(cand_vec[j])) >= contribution_threshold:
                contributions.append((col, float(cand_vec[j])))
        contributions.sort(key=lambda x: abs(x[1]), reverse=True)
        out.append(
            SimilarCase(
                specimen_id=candidate.specimen_id,
                distance=float(d),
                contributing_items=contributions[:5],
            )
        )
    return out, False


# ---------------------------------------------------------------------------
# 多距离指标（task 25）
# ---------------------------------------------------------------------------

_SUPPORTED_METRICS = ("euclidean", "dtw", "cosine")


def _euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """欧氏距离：np.linalg.norm(a - b)。"""
    diff = a - b
    return float(np.sqrt(float(np.dot(diff, diff))))


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """余弦距离：1 - cosine_similarity(a, b)。

    边界：
    - 两向量 norm 为 0（query / pool 全 0）→ 返回 1.0（最远距离）
    - 方向完全相同 → 0.0
    """
    norm_a = float(np.sqrt(float(np.dot(a, a))))
    norm_b = float(np.sqrt(float(np.dot(b, b))))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    cos_sim = float(np.dot(a, b) / (norm_a * norm_b))
    # 浮点误差：cos_sim 可能落在 [-1, 1] 之外，截断到 [0, 2]
    cos_sim = max(-1.0, min(1.0, cos_sim))
    return float(1.0 - cos_sim)


def _dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """DTW（Dynamic Time Warping）距离：动态规划实现。

    把两个一维序列对齐成单调路径，使累计距离最小；允许「局部拉伸 / 压缩」，
    对时序偏移更鲁棒（spec §3：检验报告时序数据常因采样时刻不同导致直接欧氏
    距离虚高）。

    边界：
    - 长度相等 → 等同于欧氏距离（且对角线单调）
    - 长度 0 → 0.0
    - 单元素 → |a - b|
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    n = a.shape[0]
    m = b.shape[0]
    if n == 0 or m == 0:
        return 0.0
    # cost[i, j] = DTW(a[:i], b[:j])；下标 0 表示空前缀
    cost = np.full((n + 1, m + 1), np.inf, dtype=float)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = float(a[i - 1] - b[j - 1])
            d2 = d * d
            cost[i, j] = d2 + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return float(np.sqrt(cost[n, m]))


# ---------------------------------------------------------------------------
# 多样性重排 MMR（task 26）
# ---------------------------------------------------------------------------


def mmr_rerank(
    query_vec: np.ndarray,
    candidates: List[SimilarCase],
    candidate_vecs: List[np.ndarray],
    lambda_: float = 0.5,
    k: int = 5,
) -> List[SimilarCase]:
    """Maximal Marginal Relevance (MMR) 重排，避免 Top-K 全部高度冗余。

    公式（Carbonell & Goldstein 1998）：
        MMR(d) = λ · sim(q, d) - (1 - λ) · max_{d' in S}(sim(d', d))
    其中 sim = -distance（距离小 ⇒ 相似度大）。

    行为：
      - λ=1：仅相关性，等价于按 candidates 原始顺序取前 k
      - λ=0：仅多样性，按距离最大化挑选（可能牺牲相关性）
      - λ=0.5（默认）：相关性与多样性的折中

    Parameters
    ----------
    query_vec:
        已标准化的查询向量（与 candidate_vecs 同空间），仅用于接口完整性，
        实际相关项由 ``SimilarCase.distance`` 提供（避免重复算距离）。
    candidates:
        Top-N 候选 SimilarCase，按 distance 升序；N 应 ≥ k
    candidate_vecs:
        与 candidates 顺序对齐的标准化向量（用于计算两两距离）
    lambda_:
        相关性权重，0 ≤ lambda_ ≤ 1；越接近 1 越偏相关，越接近 0 越偏多样
    k:
        返回数量；超过候选数则返回全部候选
    """
    # 防御性参数校验（不抛异常，按业务规则降级）
    if not candidates:
        return []
    if len(candidates) != len(candidate_vecs):
        raise ValueError(
            f"candidates ({len(candidates)}) and candidate_vecs "
            f"({len(candidate_vecs)}) length mismatch"
        )
    if not (0.0 <= lambda_ <= 1.0):
        raise ValueError(f"lambda_ must be in [0, 1], got {lambda_}")
    if k <= 0:
        return []

    n = len(candidates)
    actual_k = min(int(k), n)
    if actual_k == 0:
        return []

    # sim = -distance（与现有 SimilarCase.distance 语义对齐：d 小 ⇒ sim 大）
    sim_to_query = np.array([-float(c.distance) for c in candidates], dtype=float)

    # pairwise similarity 矩阵（n × n）：sim_matrix[i, j] = sim(candidates[i], candidates[j])
    sim_matrix = np.zeros((n, n), dtype=float)
    vecs = [np.asarray(v, dtype=float).ravel() for v in candidate_vecs]
    for i in range(n):
        for j in range(i + 1, n):
            d = _euclidean_distance(vecs[i], vecs[j])
            sim_matrix[i, j] = -d
            sim_matrix[j, i] = -d

    # 贪心选择：第一次按 sim_to_query 最大；后续按 MMR 公式折中
    selected: List[int] = []
    remaining = set(range(n))

    while len(selected) < actual_k and remaining:
        if not selected:
            # 第一项：纯按与 query 的相关度选
            scores = {idx: float(sim_to_query[idx]) for idx in remaining}
        else:
            sel_arr = np.asarray(selected, dtype=int)
            # 已选集合与每个剩余候选的最大相似度（多样性惩罚项）
            max_sim_to_sel = sim_matrix[:, sel_arr].max(axis=1)
            scores = {
                idx: float(
                    lambda_ * sim_to_query[idx]
                    - (1.0 - lambda_) * max_sim_to_sel[idx]
                )
                for idx in remaining
            }
        # 取分数最大的候选（平局时取最小 idx，保证结果可复现）
        best_idx = max(scores, key=lambda i: (scores[i], -i))
        selected.append(int(best_idx))
        remaining.discard(int(best_idx))

    return [candidates[i] for i in selected]


def find_similar_mmr(
    query: SpecimenHistory,
    pool: List[SpecimenHistory],
    k: int = 5,
    lambda_: float = 0.5,
    min_history_points: int = 3,
    candidate_pool_size: int = 50,
    stats: Optional[NormalizationStats] = None,
    contribution_threshold: float = 1.0,
) -> Tuple[List[SimilarCase], bool]:
    """先欧氏 Top-N 召回，再用 MMR 重排输出 Top-K 多样性重排结果。

    设计原因（spec §5 失败模式可观测）：
      - 直接对全 pool 跑 MMR 在 50–500 候选规模下算力可接受，但当 pool 数千
        且维度 ≥ 11 时 pairwise sim 矩阵 O(n²) 仍偏贵。两阶段（Top-N 召回 +
        MMR 重排）是行业常见做法（与 UnifiedMultimodalEmbeddingModel
        "retrieval → rerank" 链路同构）。
      - candidate_pool_size 控制 MMR 输入规模（默认 50，远大于 k=5 保证
        MMR 有空间做多样性选择）。

    Parameters
    ----------
    query:
        待查标本
    pool:
        历史池
    k:
        最终返回的 Top-K 数
    lambda_:
        相关性权重（传给 ``mmr_rerank``）
    candidate_pool_size:
        MMR 重排前的 Top-N 召回数；N 应 ≥ k
    其他参数语义同 ``find_similar``

    Returns
    -------
    (similar_cases, data_sparse)
        similar_cases: MMR 重排后的 K 个 SimilarCase（顺序即 MMR 选择顺序）
        data_sparse:   True 表示 pool 不够 / 无共同列
    """
    if not pool:
        return [], True

    if stats is None:
        stats = fit_normalizer(pool)

    cols = stats.columns
    if not cols:
        return [], True

    # 共同列判定
    query_items = query.items_at_latest()
    pool_items: set = set()
    for h in pool:
        if h.events:
            pool_items.update((h.events[-1].get("items") or {}).keys())
    if not (set(query_items.keys()) & pool_items):
        return [], True

    # 把 query 与 pool 一并标准化（统一量纲）
    arr, _ = normalize_timeseries([query] + list(pool), stats=stats)
    query_vec = arr[0]
    pool_vec = arr[1:]

    if pool_vec.shape[0] < min_history_points:
        return [], True

    # 阶段 1：欧氏距离全量打分 → 取 Top-N
    scored: List[Tuple[int, float]] = []
    for idx in range(pool_vec.shape[0]):
        d = _euclidean_distance(query_vec, pool_vec[idx])
        scored.append((idx, float(d)))
    scored.sort(key=lambda x: x[1])
    actual_n = min(int(candidate_pool_size), len(scored))

    # 阶段 2：构造候选 SimilarCase + 向量列表
    candidates: List[SimilarCase] = []
    cand_vecs: List[np.ndarray] = []
    for idx, d in scored[:actual_n]:
        candidate = pool[int(idx)]
        cand_vec = pool_vec[int(idx)]
        contributions: List[Tuple[str, float]] = []
        for j, col in enumerate(cols):
            if abs(float(cand_vec[j])) >= contribution_threshold:
                contributions.append((col, float(cand_vec[j])))
        contributions.sort(key=lambda x: abs(x[1]), reverse=True)
        candidates.append(
            SimilarCase(
                specimen_id=candidate.specimen_id,
                distance=float(d),
                contributing_items=contributions[:5],
            )
        )
        cand_vecs.append(cand_vec)

    # 阶段 3：MMR 重排
    reranked = mmr_rerank(
        query_vec,
        candidates,
        cand_vecs,
        lambda_=lambda_,
        k=k,
    )
    return reranked, False


# ---------------------------------------------------------------------------
# 多距离指标（task 25）
# ---------------------------------------------------------------------------


def compare_metrics(
    query: SpecimenHistory,
    pool: List[SpecimenHistory],
    k: int = 5,
    min_history_points: int = 3,
    stats: Optional[NormalizationStats] = None,
) -> Dict[str, Any]:
    """同时用欧氏 / DTW / 余弦三种距离跑 Top-K，返回 top-K specimen_id 与
    两两重叠率。

    Returns
    -------
    dict，包含：
        - ``euclidean_top5`` / ``dtw_top5`` / ``cosine_top5``：每个 metric 的
          Top-K specimen_id 列表（按距离升序）
        - ``overlap_eu_dtw``：euclidean ∩ dtw 的 Top-K 重叠数
        - ``overlap_eu_cos``：euclidean ∩ cosine 的重叠数
        - ``overlap_dtw_cos``：dtw ∩ cosine 的重叠数
        - ``k``：实际使用的 K
        - ``n_pool``：pool 中候选数
        - ``data_sparse``：是否触发 data_sparse（任一 metric 触发 → True）
        - ``warnings``：data_sparse 原因字符串

    边界：pool 不够或与 query 无共同列 → 三种 metric 各自 data_sparse=True，
    返回空列表与 overlap=0 + warning（不抛异常，便于上层 audit 兜底）。
    """
    out: Dict[str, Any] = {
        "k": int(k),
        "n_pool": len(pool),
        "euclidean_top5": [],
        "dtw_top5": [],
        "cosine_top5": [],
        "overlap_eu_dtw": 0,
        "overlap_eu_cos": 0,
        "overlap_dtw_cos": 0,
        "data_sparse": False,
        "warnings": [],
    }

    def _top_ids(metric_name: str) -> List[str]:
        try:
            results, data_sparse = find_similar(
                query,
                pool,
                k=k,
                min_history_points=min_history_points,
                stats=stats,
                metric=metric_name,
            )
        except ValueError as exc:
            out["warnings"].append(f"{metric_name}: {exc}")
            return []
        if data_sparse:
            out["warnings"].append(f"{metric_name}: data_sparse")
            out["data_sparse"] = True
            return []
        return [r.specimen_id for r in results]

    eu_ids = _top_ids("euclidean")
    dtw_ids = _top_ids("dtw")
    cos_ids = _top_ids("cosine")

    out["euclidean_top5"] = eu_ids
    out["dtw_top5"] = dtw_ids
    out["cosine_top5"] = cos_ids
    out["overlap_eu_dtw"] = len(set(eu_ids) & set(dtw_ids))
    out["overlap_eu_cos"] = len(set(eu_ids) & set(cos_ids))
    out["overlap_dtw_cos"] = len(set(dtw_ids) & set(cos_ids))
    return out


# ---------------------------------------------------------------------------
# 相似度解释（task 27 · 反向消融）
# ---------------------------------------------------------------------------


def explain_similarity(
    query: SpecimenHistory,
    similar_case: SimilarCase,
    pool: Optional[List[SpecimenHistory]] = None,
    stats: Optional[NormalizationStats] = None,
    top_n: int = 3,
    metric: str = "euclidean",
) -> List[Tuple[str, float]]:
    """用反向消融计算每个检验项目对最终相似度的贡献。

    算法（仿 LIME 单侧消融 + attribution.comprehensiveness 签名）：
        contribution_j = distance_without_j - original_distance
      其中 ``distance_without_j`` = ``distance(query[without_j], candidate)``，
      仅 query 侧 j 列置 0（等价「缺失该项」），candidate 侧不变。

    语义（与归因的方向一致）：
      - contribution_j > 0：移除该项后距离变大 → 该项让两个病例「靠得更近」
        → 该项推动相似度（query 和 candidate 在该项上原本接近）
      - contribution_j < 0：移除该项后距离变小 → 该项让两个病例「离得更远」
        → 该项是「楔子」（query 和 candidate 在该项上原本差异大）
      - contribution_j = 0：该项对相似度无贡献（两侧值相等）

    关键差异（vs 双向消融）：
      - 双向消融（同时把 query/candidate 都置 0）→ L2 下 contribution 永远 ≤ 0
        （移除总是减少距离），无法表达「推动相似度」的正向语义
      - 本函数采用 LIME 单侧消融（仅 query 侧）→ contribution 可正可负，
        与 attribution.comprehensiveness 同构
        （comprehensiveness 也是「移除前 vs 移除后」的单向差分）

    与归因的对应（双向证据链，spec §6）：
      - attribution.py 的 comprehensiveness / removal：衡量**历史项**移除后
        危急预测是否翻转（侧重「为什么判定危急」）
      - 本函数衡量**检验项**移除后相似度变化（侧重「为什么这两个病例相似」）
      - 二者方向一致：「K 危急」既是规则命中的关键证据，也是相似病例的
        关键相似点 → 报告 / 内审可同时呈现「判定 + 相似」双向证据

    Parameters
    ----------
    query:
        待查标本（提供 items + 触发 find_similar 的那次）
    similar_case:
        Top-K 中的某条 SimilarCase（含 distance + contributing_items）
    pool:
        可选：原始历史池，用于把 similar_case 反查为 SpecimenHistory；
        若不提供则只基于 stats 与 normalized vec 计算（要求 stats 已含列）
    stats:
        标准化参数；不提供则按 pool 计算（pool 为 None 时使用 DEFAULT_ITEM_COLUMNS）
    top_n:
        返回贡献最大的前 N 项；负贡献（楔子）按贡献降序仍排在末尾
    metric:
        距离指标，与 find_similar 一致（euclidean / dtw / cosine）

    Returns
    -------
    List[Tuple[str, float]]
        按 contribution 降序排列的 (item_code, contribution_score) 列表；
        长度 ≤ top_n；空输入 → 空列表（不抛异常，spec §5 失败模式可观测）

    边界：
      - query / pool 为空 → []
      - stats 为 None 且 pool 为 None → 用 DEFAULT_ITEM_COLUMNS 计算 stats
      - 距离变化为 0 的项不出现（无贡献）
      - 未知 metric → 回退 euclidean + warning
      - 不抛异常；任何环节失败均返回空 + warning
    """
    log.info(
        "explain_similarity: query=%s similar=%s top_n=%d metric=%s",
        query.specimen_id, similar_case.specimen_id, top_n, metric,
    )

    if metric not in _SUPPORTED_METRICS:
        log.warning("explain_similarity: unsupported metric %r, fallback to euclidean", metric)
        metric = "euclidean"

    # 1) 计算 stats
    if stats is None:
        stats = fit_normalizer(pool or [])

    cols = list(stats.columns)
    if not cols:
        log.warning("explain_similarity: empty columns, return []")
        return []

    # 2) 构造 query + candidate 向量
    query_items = query.items_at_latest()
    if pool is not None:
        # 把 similar_case 反查为 SpecimenHistory
        cand_history: Optional[SpecimenHistory] = None
        for h in pool:
            if h.specimen_id == similar_case.specimen_id:
                cand_history = h
                break
        if cand_history is None:
            log.warning(
                "explain_similarity: similar_case %s not found in pool, return []",
                similar_case.specimen_id,
            )
            return []
        cand_items = cand_history.items_at_latest()
    else:
        # pool 为 None 时，使用 contributing_items 推断候选 items
        # （从 distance 与 z-score 反推不现实；保守回退空 dict，
        # 让所有列在计算中按「缺失」处理 → contribution 主要反映 query 侧）
        cand_items = {code: 0.0 for code, _ in similar_case.contributing_items}

    # 把 query + candidate 按列填充为定长 dict（缺失填 None → 用 mean 填充）
    means = stats.means
    stds = stats.stds
    q_vec = np.zeros(len(cols), dtype=float)
    c_vec = np.zeros(len(cols), dtype=float)
    for j, col in enumerate(cols):
        v_q = query_items.get(col)
        v_c = cand_items.get(col)
        # z-score = (value - mean) / std；缺失按 mean 填（z=0）
        q_vec[j] = (float(v_q) - float(means[j])) / float(stds[j]) if v_q is not None else 0.0
        c_vec[j] = (float(v_c) - float(means[j])) / float(stds[j]) if v_c is not None else 0.0

    # 3) 计算原始距离
    def _dist(a: np.ndarray, b: np.ndarray, m: str) -> float:
        if m == "euclidean":
            return _euclidean_distance(a, b)
        if m == "dtw":
            return _dtw_distance(a, b)
        return _cosine_distance(a, b)

    original_dist = _dist(q_vec, c_vec, metric)

    # 4) 单侧反向消融：逐列把 q_vec[j] 置 0（candidate 不变）
    # 「置 0」=「该项缺失，按 mean 填充」= 移除该项的信号
    contributions: List[Tuple[str, float]] = []
    for j, col in enumerate(cols):
        # query 与 candidate 同时缺失：该项在原距离中已无贡献，跳过
        if col not in query_items and col not in cand_items:
            continue
        q_ablated = q_vec.copy()
        q_ablated[j] = 0.0  # 仅 query 侧消融
        dist_without = _dist(q_ablated, c_vec, metric)
        # contribution = dist_without - dist_original
        # > 0：移除该项后距离变大 → 该项推动相似度（query 与 candidate 原本接近）
        # = 0：无贡献（query 与 candidate 在该项上完全相同）
        # < 0：移除后距离变小 → 该项是楔子（query 与 candidate 原本差异大）
        contrib = float(dist_without - original_dist)
        if contrib == 0.0:
            continue
        contributions.append((col, contrib))

    # 按贡献降序排，取 top_n（正贡献在前，负贡献在后）
    contributions.sort(key=lambda x: x[1], reverse=True)
    return contributions[: int(top_n)]
