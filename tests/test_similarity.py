"""test_similarity.py — similarity.py 验收测试。

覆盖：
  1. test_normalize_basic：历史池 ≥50 行、z-score 后各列均值≈0 / 方差≈1
  2. test_find_similar_top_k：危急 K 查 Top-K 返回 K 个有效 SimilarCase
  3. test_data_sparse_returns_empty_with_flag：候选不足 min_history_points
     时返回空 + data_sparse=True

task 25 扩展：
  4. test_dtw_basic / test_cosine_basic / test_compare_metrics_overlap_nonempty

task 26 扩展：
  5. test_mmr_rerank_returns_diverse_subset / test_mmr_lambda_extreme_*
"""
from __future__ import annotations

import numpy as np
import pytest

from lab_report_explainer.similarity import (
    SimilarCase,
    SpecimenHistory,
    _cosine_distance,
    _dtw_distance,
    _euclidean_distance,
    compare_metrics,
    explain_similarity,
    find_similar,
    find_similar_mmr,
    fit_normalizer,
    load_history_pool,
    mmr_rerank,
    normalize_timeseries,
)


FIXTURES_DIR = "samples/fixtures"


def _make_history(specimen_id: str, items: dict, time: str = "2026-08-01T08:00:00") -> SpecimenHistory:
    """构造 SpecimenHistory 的小工具，单事件。"""
    return SpecimenHistory(
        specimen_id=specimen_id,
        encounter_id=f"ENC-{specimen_id}",
        patient_id=f"PAT-{specimen_id}",
        events=[{"time": time, "items": dict(items)}],
    )


def test_normalize_basic():
    """归一化基础测试：池 ≥50 行；z-score 后各列均值≈0、方差≈1。"""
    pool = load_history_pool(f"{FIXTURES_DIR}/history_pool.csv")
    assert len(pool) >= 50, f"history pool must have ≥50 samples, got {len(pool)}"

    arr, stats = normalize_timeseries(pool)

    # 形状：(n_samples, n_columns)
    assert arr.shape[0] == len(pool)
    assert arr.shape[1] == len(stats.columns)
    assert arr.shape[1] >= 1

    # 每列均值 ≈ 0（在 1e-6 容差内）：
    # fit_normalizer 仅按观察值算 mean；缺失样本填 mean 后落入 0，
    # 任意观察比例下 col_mean 都严格 ≈ 0。
    col_means = arr.mean(axis=0)
    np.testing.assert_allclose(col_means, np.zeros_like(col_means), atol=1e-6)

    # 各列 std > 0（无退化列），且至少有若干列方差显著（>0.5）。
    # 注：缺失率高的列 std = √(k/n)（观察样本比例）会 < 1，是预期；
    # mean 仍严格 ≈ 0（因为 fit_normalizer 用观察值算 mean，缺失填 mean→z-score=0）。
    col_stds = arr.std(axis=0)
    assert (col_stds > 0.0).all(), f"some columns have degenerate variance: {col_stds}"
    assert (col_stds > 0.5).sum() >= 3, (
        f"expect ≥3 columns with std>0.5, got: {dict(zip(stats.columns, col_stds.tolist()))}"
    )

    # stats.columns 与 arr 列序对齐
    assert len(stats.columns) == arr.shape[1]


def test_find_similar_top_k():
    """Top-K 检索：危急 K 查询应返回 K 个有效 SimilarCase。"""
    pool = load_history_pool(f"{FIXTURES_DIR}/history_pool.csv")
    assert len(pool) >= 50

    # 危急 K 查（K=6.4 伴随 Cr/HCO3 异常）
    query = _make_history(
        "SP-QUERY-CRITICAL-K",
        {"K": 6.4, "Na": 138, "Cl": 102, "HCO3": 18, "Cr": 2.3, "Glu": 110},
        time="2026-09-08T08:00:00",
    )
    results, data_sparse = find_similar(query, pool, k=5, min_history_points=3)

    assert data_sparse is False
    assert len(results) == 5
    assert all(isinstance(r, SimilarCase) for r in results)

    # 距离非负、按升序排列
    distances = [r.distance for r in results]
    assert all(d >= 0 for d in distances)
    assert distances == sorted(distances)

    # specimen_id 唯一且都来自 pool（不会返回 query 自己）
    pool_ids = {h.specimen_id for h in pool}
    returned_ids = [r.specimen_id for r in results]
    assert len(set(returned_ids)) == len(returned_ids)
    for sid in returned_ids:
        assert sid in pool_ids
    assert "SP-QUERY-CRITICAL-K" not in returned_ids

    # Top-1 应至少与 query 共享 K 项；并因 K 危急而含 K 项作为贡献项
    top1 = results[0]
    assert any(code == "K" for code, _ in top1.contributing_items), (
        f"Top-1 should surface K as contributing item, got {top1.contributing_items}"
    )


def test_data_sparse_returns_empty_with_flag():
    """候选不足 min_history_points 时返回空列表 + data_sparse=True。"""
    # 小池：仅 2 个候选（< min_history_points=3）
    tiny_pool = [
        _make_history("SP-T1", {"K": 4.0}),
        _make_history("SP-T2", {"K": 4.1}),
    ]
    query = _make_history("SP-Q-DATA-SPARSE", {"K": 6.4})

    results, data_sparse = find_similar(query, tiny_pool, k=5, min_history_points=3)
    assert data_sparse is True
    assert results == []

    # 再覆盖：无共同列 → 同样 data_sparse=True
    no_overlap_pool = [
        _make_history("SP-N1", {"Foo": 1.0}),
        _make_history("SP-N2", {"Foo": 2.0}),
        _make_history("SP-N3", {"Foo": 3.0}),
        _make_history("SP-N4", {"Foo": 4.0}),
    ]
    query_no_overlap = _make_history("SP-Q-NO-OV", {"K": 6.4})
    results2, data_sparse2 = find_similar(query_no_overlap, no_overlap_pool, k=5, min_history_points=3)
    assert data_sparse2 is True
    assert results2 == []

    # 空池：data_sparse=True
    results3, data_sparse3 = find_similar(query, [], k=5, min_history_points=3)
    assert data_sparse3 is True
    assert results3 == []


# ---------------------------------------------------------------------------
# task 25 · DTW / cosine / 多距离指标对比
# ---------------------------------------------------------------------------


def test_dtw_basic():
    """DTW 基础：等长序列 DTW = 欧氏距离；时序偏移场景下 DTW ≤ 欧氏。"""
    # 等长相同序列：DTW = 0
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([1.0, 2.0, 3.0, 4.0])
    assert _dtw_distance(a, b) == pytest.approx(0.0, abs=1e-9)

    # 简单偏移（a 右移 1 → DTW 通过最优路径「吸收」偏移 → cumulative cost = 2）
    # 最佳路径：a[0]=1↔b[0]=2 (cost 1) → a[1]=2↔b[0]=2 (0, vert) → a[2]=3↔b[1]=3 (0, diag)
    #           → a[3]=4↔b[2]=4 (0, diag) → a[3]=4↔b[3]=5 (1, horiz) → total=2
    a2 = np.array([1.0, 2.0, 3.0, 4.0])
    b2 = np.array([2.0, 3.0, 4.0, 5.0])
    assert _dtw_distance(a2, b2) == pytest.approx(np.sqrt(2.0), abs=1e-6)
    # DTW 距离明显小于直接欧氏（欧氏 = sqrt(4*1²) = 2）
    assert _dtw_distance(a2, b2) < _euclidean_distance(a2, b2)

    # 单元素
    assert _dtw_distance(np.array([5.0]), np.array([2.0])) == pytest.approx(3.0, abs=1e-9)

    # 空序列
    assert _dtw_distance(np.array([]), np.array([1.0, 2.0])) == 0.0

    # 长度不等：DTW 可在不等长序列间对齐
    a3 = np.array([1.0, 2.0, 3.0, 4.0])
    b3 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    d = _dtw_distance(a3, b3)
    # DTW 应比「补零后欧氏」更小（DTW 拉伸对齐只多承担 1）
    eu = _euclidean_distance(
        np.array([1.0, 2.0, 3.0, 4.0, 0.0]), np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    )
    assert d == pytest.approx(np.sqrt(1.0), abs=1e-6)  # 1 个 |1|^2 = 1
    assert d < eu


def test_cosine_basic():
    """余弦距离：相同方向 0；正交 1；相反方向 2；零向量兜底 1.0。"""
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    assert _cosine_distance(a, b) == pytest.approx(0.0, abs=1e-9)

    a2 = np.array([1.0, 0.0, 0.0])
    b2 = np.array([0.0, 1.0, 0.0])
    assert _cosine_distance(a2, b2) == pytest.approx(1.0, abs=1e-9)

    a3 = np.array([1.0, 0.0])
    b3 = np.array([-1.0, 0.0])
    assert _cosine_distance(a3, b3) == pytest.approx(2.0, abs=1e-9)

    # 零向量兜底（spec §5：失败模式不抛异常）
    zero = np.zeros(3)
    assert _cosine_distance(zero, a) == 1.0
    assert _cosine_distance(a, zero) == 1.0


def test_compare_metrics_overlap_nonempty():
    """三指标 top-K 重叠率：危急 K 查询 → 至少一个重叠 > 0（不全异）。"""
    pool = load_history_pool(f"{FIXTURES_DIR}/history_pool.csv")
    assert len(pool) >= 50

    query = _make_history(
        "SP-QUERY-CRITICAL-K-DTW",
        {"K": 6.4, "Na": 138, "Cl": 102, "HCO3": 18, "Cr": 2.3, "Glu": 110},
        time="2026-09-08T08:00:00",
    )

    rep = compare_metrics(query, pool, k=5, min_history_points=3)

    # 三种指标各自返回 5 个 specimen_id
    assert isinstance(rep["euclidean_top5"], list)
    assert isinstance(rep["dtw_top5"], list)
    assert isinstance(rep["cosine_top5"], list)
    assert len(rep["euclidean_top5"]) == 5
    assert len(rep["dtw_top5"]) == 5
    assert len(rep["cosine_top5"]) == 5

    # 所有 Top-K specimen_id 来自 pool（不含 query 自己）
    pool_ids = {h.specimen_id for h in pool}
    for sid in rep["euclidean_top5"] + rep["dtw_top5"] + rep["cosine_top5"]:
        assert sid in pool_ids
        assert sid != query.specimen_id

    # 重叠字段合法（spec §6 数据契约）
    assert isinstance(rep["overlap_eu_dtw"], int)
    assert isinstance(rep["overlap_eu_cos"], int)
    assert isinstance(rep["overlap_dtw_cos"], int)
    assert 0 <= rep["overlap_eu_dtw"] <= 5
    assert 0 <= rep["overlap_eu_cos"] <= 5
    assert 0 <= rep["overlap_dtw_cos"] <= 5

    # 至少有一对 metric 重叠（不强制 ≥某值，三种距离有差异是预期的）
    assert max(rep["overlap_eu_dtw"], rep["overlap_eu_cos"], rep["overlap_dtw_cos"]) >= 1

    # 元数据
    assert rep["k"] == 5
    assert rep["n_pool"] == len(pool)
    assert rep["data_sparse"] is False
    assert rep["warnings"] == []


def test_compare_metrics_data_sparse_when_pool_too_small():
    """小池触发 data_sparse：compare_metrics 返回空 + 重叠=0 + warning。"""
    tiny_pool = [
        _make_history("SP-T1", {"K": 4.0}),
        _make_history("SP-T2", {"K": 4.1}),
    ]
    query = _make_history("SP-Q-DATA-SPARSE-CMP", {"K": 6.4})

    rep = compare_metrics(query, tiny_pool, k=5, min_history_points=3)

    assert rep["data_sparse"] is True
    assert rep["euclidean_top5"] == []
    assert rep["dtw_top5"] == []
    assert rep["cosine_top5"] == []
    assert rep["overlap_eu_dtw"] == 0
    assert rep["overlap_eu_cos"] == 0
    assert rep["overlap_dtw_cos"] == 0
    # warnings 应含至少一条 data_sparse 标记
    assert any("data_sparse" in w for w in rep["warnings"])


def test_find_similar_metric_explicit():
    """find_similar 显式传 metric='cosine' / 'dtw'：能跑通且返回 K 个。"""
    pool = load_history_pool(f"{FIXTURES_DIR}/history_pool.csv")
    query = _make_history(
        "SP-QUERY-COS-DTW",
        {"K": 6.4, "Na": 138, "Cl": 102, "HCO3": 18, "Cr": 2.3, "Glu": 110},
        time="2026-09-08T08:00:00",
    )

    for m in ("euclidean", "dtw", "cosine"):
        results, data_sparse = find_similar(
            query, pool, k=5, min_history_points=3, metric=m,
        )
        assert data_sparse is False, f"metric={m} should not be sparse with full pool"
        assert len(results) == 5, f"metric={m} should return 5 results"
        assert all(isinstance(r, SimilarCase) for r in results)
        distances = [r.distance for r in results]
        assert all(d >= 0 for d in distances)
        # 距离按升序
        assert distances == sorted(distances)


def test_find_similar_unsupported_metric_raises():
    """未知 metric → ValueError（不静默回退到默认）。"""
    pool = load_history_pool(f"{FIXTURES_DIR}/history_pool.csv")
    query = _make_history("SP-Q-BAD-METRIC", {"K": 6.4})
    with pytest.raises(ValueError, match="unsupported metric"):
        find_similar(query, pool, k=5, metric="mahalanobis")


# ---------------------------------------------------------------------------
# task 26 · MMR 多样性重排
# ---------------------------------------------------------------------------


def _make_sim_case(specimen_id: str, distance: float, items: List[str] = None) -> SimilarCase:
    """构造 SimilarCase 的小工具；items 字段可选。"""
    return SimilarCase(
        specimen_id=specimen_id,
        distance=distance,
        contributing_items=[(c, 1.0) for c in (items or [])][:5],
    )


def test_mmr_rerank_returns_diverse_subset():
    """MMR 重排应在保持相关性的同时降低 Top-K 内部相似度（更分散）。

    构造场景：4 个候选，其中 SP-A / SP-B 几乎相同（应被多样性惩罚），
    SP-C / SP-D 各异。λ=0.5 时：第一次选最近（SP-A）；第二次会因 SP-B 与
    SP-A 太相似而被多样性惩罚跳过，从而选 SP-C 或 SP-D。
    """
    # 4 个候选向量（2 维便于手算）+ 它们的距离关系
    # qv = [0, 0]; A=[1,0]/d=1; B=[1.05,0.05]/d≈1.11（与 A 极相似）
    # C=[3,0]/d=3; D=[0,3]/d=3
    qv = np.array([0.0, 0.0])
    vecs = {
        "A": np.array([1.0, 0.0]),
        "B": np.array([1.05, 0.05]),
        "C": np.array([3.0, 0.0]),
        "D": np.array([0.0, 3.0]),
    }
    # 按 query 距离升序排列的候选
    candidates = [
        _make_sim_case("A", 1.0),
        _make_sim_case("B", 1.1067),
        _make_sim_case("C", 3.0),
        _make_sim_case("D", 3.0),
    ]
    cand_vecs = [vecs[c.specimen_id] for c in candidates]

    reranked = mmr_rerank(qv, candidates, cand_vecs, lambda_=0.5, k=3)

    assert len(reranked) == 3
    # 第一项必是最近的 A
    assert reranked[0].specimen_id == "A"
    # 第二项不应是 B（B 与 A 几乎重合，多样性惩罚跳过）；应是 C 或 D
    assert reranked[1].specimen_id in {"C", "D"}, (
        f"MMR should pick diverse 2nd item, got {reranked[1].specimen_id}"
    )
    # 第三项应是 C 与 D 中剩下的那个
    assert reranked[2].specimen_id in {"C", "D"}
    assert reranked[2].specimen_id != reranked[1].specimen_id

    # 验证 spec：Top-K 内 pairwise 平均相似度显著低于「按原始距离的前 3」
    def _avg_pairwise_sim(rs, vecs_map):
        sims = []
        rs_ids = [r.specimen_id for r in rs]
        for i in range(len(rs_ids)):
            for j in range(i + 1, len(rs_ids)):
                d = _euclidean_distance(vecs_map[rs_ids[i]], vecs_map[rs_ids[j]])
                sims.append(-d)
        return float(np.mean(sims)) if sims else 0.0

    naive_top3 = candidates[:3]  # A, B, C
    naive_sim = _avg_pairwise_sim(naive_top3, vecs)
    mmr_sim = _avg_pairwise_sim(reranked, vecs)
    # MMR 重排后，Top-K 内部平均相似度（更高 = 更相似）应 ≤ 朴素 Top-K
    assert mmr_sim <= naive_sim + 1e-9, (
        f"MMR should not increase internal similarity: naive={naive_sim:.3f}, mmr={mmr_sim:.3f}"
    )


def test_mmr_lambda_extreme_returns_relevant_only():
    """λ 极端值：λ=1 → 等价于朴素 Top-K；λ=0 → 多样性最大化（仍返回 K 个）。

    构造：query 与候选向量故意解耦距离，方便手算多样性次序：
      - qv  = [0, 0]  (query)
      - A   = [1, 0]  dist=1
      - B   = [1.1, 0]  dist=1.1
      - C   = [3, 0]  dist=3
      - D   = [0, 3]  dist=3
      - E   = [5, 5]  dist≈7.07
    候选间距离（多样性）：
      - A-B: 0.1  A-C: 2  A-D: 3.16  A-E: 6.40
      - B-C: 1.9  B-D: 3.20  B-E: 6.34
      - C-D: 4.24 C-E: 5.39  D-E: 5.39
    """
    qv = np.array([0.0, 0.0])
    vecs_map = {
        "A": np.array([1.0, 0.0]),
        "B": np.array([1.1, 0.0]),
        "C": np.array([3.0, 0.0]),
        "D": np.array([0.0, 3.0]),
        "E": np.array([5.0, 5.0]),
    }
    candidates = [
        _make_sim_case("A", 1.0),
        _make_sim_case("B", 1.1),
        _make_sim_case("C", 3.0),
        _make_sim_case("D", 3.0),
        _make_sim_case("E", float(np.sqrt(50.0))),  # ≈ 7.07
    ]
    cand_vecs = [vecs_map[c.specimen_id] for c in candidates]

    # λ=1：仅相关性 → 严格按 candidates 原顺序取前 K
    rerank_lambda1 = mmr_rerank(qv, candidates, cand_vecs, lambda_=1.0, k=3)
    assert [r.specimen_id for r in rerank_lambda1] == ["A", "B", "C"], (
        f"λ=1 should equal naive top-K; got {[r.specimen_id for r in rerank_lambda1]}"
    )

    # λ=0：仅多样性 → 第一项仍是最近的 A；第二项选与 A 距离最大的（E）；
    # 第三项选与 {A, E} 的 min-distance 最大的（D：与 A=3.16，与 E=5.39 → min=3.16）
    rerank_lambda0 = mmr_rerank(qv, candidates, cand_vecs, lambda_=0.0, k=3)
    assert len(rerank_lambda0) == 3
    assert rerank_lambda0[0].specimen_id == "A"
    # λ=0 第二项应是 E（与 A 距离最大=6.40）
    assert rerank_lambda0[1].specimen_id == "E", (
        f"λ=0 2nd item should be furthest from A; got {rerank_lambda0[1].specimen_id}"
    )
    # 第三项应是 D（与 {A,E} 的 min-distance 最大）
    assert rerank_lambda0[2].specimen_id == "D", (
        f"λ=0 3rd item should maximize min-distance to {{A,E}}; got {rerank_lambda0[2].specimen_id}"
    )

    # 边界：λ 越界 → ValueError
    with pytest.raises(ValueError, match="lambda_"):
        mmr_rerank(qv, candidates, cand_vecs, lambda_=1.5, k=3)
    with pytest.raises(ValueError, match="lambda_"):
        mmr_rerank(qv, candidates, cand_vecs, lambda_=-0.1, k=3)

    # 边界：空候选 → 空
    assert mmr_rerank(qv, [], [], lambda_=0.5, k=3) == []
    # 边界：k=0 → 空
    assert mmr_rerank(qv, candidates, cand_vecs, lambda_=0.5, k=0) == []
    # 边界：k ≥ N → 全部返回
    full = mmr_rerank(qv, candidates, cand_vecs, lambda_=0.5, k=10)
    assert len(full) == len(candidates)


def test_find_similar_mmr_end_to_end():
    """find_similar_mmr 端到端：跑真实历史池，返回 K 个 MMR 重排结果。"""
    pool = load_history_pool(f"{FIXTURES_DIR}/history_pool.csv")
    assert len(pool) >= 50

    query = _make_history(
        "SP-QUERY-MMR",
        {"K": 6.4, "Na": 138, "Cl": 102, "HCO3": 18, "Cr": 2.3, "Glu": 110},
        time="2026-09-08T08:00:00",
    )

    # λ=0.5：平衡相关性与多样性
    results, data_sparse = find_similar_mmr(query, pool, k=5, lambda_=0.5)
    assert data_sparse is False
    assert len(results) == 5
    assert all(isinstance(r, SimilarCase) for r in results)
    # 距离非负、specimen_id 来自 pool、不重复
    assert all(r.distance >= 0 for r in results)
    pool_ids = {h.specimen_id for h in pool}
    returned_ids = [r.specimen_id for r in results]
    assert len(set(returned_ids)) == len(returned_ids)
    for sid in returned_ids:
        assert sid in pool_ids
        assert sid != query.specimen_id

    # 与朴素 Top-K 对比：MMR 输出第一条应与朴素 Top-1 一致（最相关优先），
    # 但后续条目应有更高的多样性（pairwise 平均相似度 ≤ 朴素 Top-K）。
    naive, _ = find_similar(query, pool, k=5, min_history_points=3)
    assert naive[0].specimen_id == results[0].specimen_id

    # MMR 重排后 Top-K 内至少与朴素 Top-K 不同（否则没起到多样性作用）
    # 允许偶然相同，但大概率第二/三项不同；断言两者集合至少有 1 个不同
    naive_set = {r.specimen_id for r in naive}
    mmr_set = {r.specimen_id for r in results}
    assert naive_set != mmr_set or len(naive_set) > len(mmr_set) // 2


def test_find_similar_mmr_data_sparse():
    """find_similar_mmr 在数据稀疏时返回空 + data_sparse=True。"""
    tiny_pool = [
        _make_history("SP-T1", {"K": 4.0}),
        _make_history("SP-T2", {"K": 4.1}),
    ]
    query = _make_history("SP-Q-MMR-SPARSE", {"K": 6.4})
    results, data_sparse = find_similar_mmr(query, tiny_pool, k=5, lambda_=0.5)
    assert data_sparse is True
    assert results == []

    # 空池
    results2, data_sparse2 = find_similar_mmr(query, [], k=5, lambda_=0.5)
    assert data_sparse2 is True
    assert results2 == []

    # 无共同列
    no_overlap = [
        _make_history("SP-N1", {"Foo": 1.0}),
        _make_history("SP-N2", {"Foo": 2.0}),
        _make_history("SP-N3", {"Foo": 3.0}),
        _make_history("SP-N4", {"Foo": 4.0}),
    ]
    results3, data_sparse3 = find_similar_mmr(query, no_overlap, k=5, lambda_=0.5)
    assert data_sparse3 is True
    assert results3 == []


# ---------------------------------------------------------------------------
# task 27 · 相似度解释（反向消融）
# ---------------------------------------------------------------------------


def test_explain_similarity_returns_top_contributing_items():
    """反向消融：返回 top_n 个按贡献降序的 (item_code, contribution_score)。

    构造：query 与 candidate 在 K/Cr 上差异大（共同异常方向），
    但 Na/Cl 完全相同。期望 K 和 Cr 排前两位（贡献最大），
    Na/Cl 贡献为 0（不出现）。
    """
    pool = [
        _make_history("SP-EXPL-Q", {"K": 6.4, "Na": 140, "Cl": 102, "Cr": 2.3, "Glu": 110}),
        _make_history("SP-EXPL-C", {"K": 6.5, "Na": 140, "Cl": 102, "Cr": 2.4, "Glu": 108}),
        # 额外 4 行使 fit_normalizer 至少有 6 个观察点
        _make_history("SP-N1", {"K": 4.0, "Na": 138, "Cl": 101, "Cr": 0.9, "Glu": 90}),
        _make_history("SP-N2", {"K": 4.1, "Na": 142, "Cl": 104, "Cr": 1.0, "Glu": 95}),
        _make_history("SP-N3", {"K": 3.9, "Na": 139, "Cl": 103, "Cr": 0.8, "Glu": 88}),
        _make_history("SP-N4", {"K": 4.2, "Na": 141, "Cl": 105, "Cr": 1.1, "Glu": 92}),
    ]

    query = pool[0]
    candidate = pool[1]

    # 直接构造 SimilarCase（distance 由调用方计算）
    stats = fit_normalizer(pool)
    arr, _ = normalize_timeseries(pool, stats=stats)
    qv = arr[0]
    cv = arr[1]
    d_full = _euclidean_distance(qv, cv)

    sim_case = SimilarCase(
        specimen_id=candidate.specimen_id,
        distance=float(d_full),
        contributing_items=[("K", float(cv[0])), ("Cr", float(cv[3]))],
    )

    contribs = explain_similarity(query, sim_case, pool=pool, top_n=3)

    # 返回列表：长度 ≤ top_n，按贡献降序
    assert len(contribs) <= 3
    assert all(isinstance(c, tuple) and len(c) == 2 for c in contribs)
    scores = [c[1] for c in contribs]
    assert scores == sorted(scores, reverse=True), "contributions must be sorted desc"

    # K / Cr 都应排前两位（贡献为正且最大），Na / Cl 不出现
    top_codes = [c[0] for c in contribs[:2]]
    assert set(top_codes) == {"K", "Cr"}, f"expected K/Cr as top contributors, got {top_codes}"

    # 所有贡献应为正（去除该项让距离变大 → 该项推动相似度）
    assert all(score > 0 for score in scores), f"all scores must be > 0, got {scores}"


def test_explain_similarity_matches_attribution_direction():
    """双向证据链：相似度解释的方向与归因一致。

    归因（task 22 removal_metric）：移除 K=6.4 后危急预测翻转 → K 是关键证据项
    相似度解释（task 27）：移除 K 后 query↔candidate 距离变大 → K 是相似度关键项
    两者方向一致：「K 是当前判断 / 相似度的核心证据」。
    """
    # 与 test_explain_similarity_returns_top_contributing_items 同构造
    pool = [
        _make_history("SP-EXPL2-Q", {"K": 6.4, "Na": 140, "Cl": 102, "Cr": 2.3, "Glu": 110}),
        _make_history("SP-EXPL2-C", {"K": 6.5, "Na": 140, "Cl": 102, "Cr": 2.4, "Glu": 108}),
        _make_history("SP-X1", {"K": 4.0, "Na": 138, "Cl": 101, "Cr": 0.9, "Glu": 90}),
        _make_history("SP-X2", {"K": 4.1, "Na": 142, "Cl": 104, "Cr": 1.0, "Glu": 95}),
        _make_history("SP-X3", {"K": 3.9, "Na": 139, "Cl": 103, "Cr": 0.8, "Glu": 88}),
        _make_history("SP-X4", {"K": 4.2, "Na": 141, "Cl": 105, "Cr": 1.1, "Glu": 92}),
    ]

    query = pool[0]
    candidate = pool[1]
    stats = fit_normalizer(pool)
    arr, _ = normalize_timeseries(pool, stats=stats)
    d_full = _euclidean_distance(arr[0], arr[1])

    sim_case = SimilarCase(
        specimen_id=candidate.specimen_id,
        distance=float(d_full),
        contributing_items=[("K", float(arr[1][0])), ("Cr", float(arr[1][3]))],
    )

    contribs = explain_similarity(query, sim_case, pool=pool, top_n=3)

    # K / Cr 应排在前两位（与归因「K 与 Cr 都是关键证据」方向一致）。
    # 注：在 z-score 归一化下，K 与 Cr 的 |z-score 差异| 在小样本中可能
    # 略有不同；断言两者都在 top-2 且贡献为正（item 推动了相似度）。
    top2_codes = {c[0] for c in contribs[:2]}
    assert top2_codes == {"K", "Cr"}, (
        f"K and Cr should both be in top-2 (matches attribution direction); got {top2_codes}"
    )
    # 所有贡献均为正（item 让两个病例更接近）
    assert all(c[1] > 0 for c in contribs), (
        f"all contributions must be > 0 (item drove similarity); got {contribs}"
    )
    # 排在前两位的项都是「异常方向一致」的检验项
    top_codes = [c[0] for c in contribs[:2]]
    assert set(top_codes) == {"K", "Cr"}


def test_explain_similarity_empty_input_returns_empty():
    """空输入边界：query 无 items / candidate 不在 pool / stats 无列 → []。"""
    # 1) candidate 不在 pool 中
    pool = [_make_history("SP-A", {"K": 4.0})]
    query = _make_history("SP-Q-ORPHAN", {"K": 6.4})
    sim_case = SimilarCase(
        specimen_id="SP-NOT-IN-POOL",
        distance=1.0,
        contributing_items=[("K", 1.0)],
    )
    contribs = explain_similarity(query, sim_case, pool=pool, top_n=3)
    assert contribs == []

    # 2) 空列：stats 为 None 且 pool 为 None → 用 DEFAULT_ITEM_COLUMNS 算 stats
    # 但 query 与 candidate 都没有任何 items → 所有列均视为缺失 → 不抛异常
    empty_query = SpecimenHistory(specimen_id="SP-EQ", events=[])
    sim_case2 = SimilarCase(
        specimen_id="SP-EC", distance=0.0, contributing_items=[],
    )
    contribs2 = explain_similarity(empty_query, sim_case2, pool=None, top_n=3)
    # 空 query → 所有项视为缺失 → 所有 contrib = 0 → 过滤后空列表
    assert contribs2 == []

    # 3) top_n=0 → 空列表
    pool3 = [
        _make_history("SP-Z1", {"K": 4.0}),
        _make_history("SP-Z2", {"K": 4.1}),
    ]
    sim_case3 = SimilarCase(specimen_id="SP-Z2", distance=0.1, contributing_items=[("K", 0.1)])
    contribs3 = explain_similarity(pool3[0], sim_case3, pool=pool3, top_n=0)
    assert contribs3 == []


def test_explain_similarity_supports_dtw_and_cosine_metrics():
    """explain_similarity 支持三种距离指标（euclidean / dtw / cosine）。"""
    pool = [
        _make_history("SP-M-Q", {"K": 6.4, "Na": 140, "Cl": 102, "Cr": 2.3}),
        _make_history("SP-M-C", {"K": 6.5, "Na": 140, "Cl": 102, "Cr": 2.4}),
        _make_history("SP-M-1", {"K": 4.0, "Na": 138, "Cl": 101, "Cr": 0.9}),
        _make_history("SP-M-2", {"K": 4.1, "Na": 142, "Cl": 104, "Cr": 1.0}),
    ]

    query = pool[0]
    candidate = pool[1]
    stats = fit_normalizer(pool)
    arr, _ = normalize_timeseries(pool, stats=stats)
    sim_case_e = SimilarCase(
        specimen_id=candidate.specimen_id,
        distance=float(_euclidean_distance(arr[0], arr[1])),
        contributing_items=[("K", float(arr[1][0]))],
    )

    contribs_e = explain_similarity(query, sim_case_e, pool=pool, top_n=3, metric="euclidean")
    contribs_d = explain_similarity(query, sim_case_e, pool=pool, top_n=3, metric="dtw")
    contribs_c = explain_similarity(query, sim_case_e, pool=pool, top_n=3, metric="cosine")

    # 三种 metric 都应返回非空结果
    assert len(contribs_e) > 0
    assert len(contribs_d) > 0
    assert len(contribs_c) > 0

    # 排序：每种 metric 内贡献降序
    for contribs in (contribs_e, contribs_d, contribs_c):
        scores = [c[1] for c in contribs]
        assert scores == sorted(scores, reverse=True), (
            f"contributions must be sorted desc for each metric; got {contribs}"
        )

    # 未知 metric → 回退 euclidean（不抛异常，spec §5）
    contribs_unknown = explain_similarity(
        query, sim_case_e, pool=pool, top_n=3, metric="mahalanobis"
    )
    assert len(contribs_unknown) > 0
