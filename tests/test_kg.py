"""tests/test_kg.py — knowledge graph filtering unit tests.

覆盖（spec §5 + task 10 step 2）：
- 三元组加载（list / CSV / 文件缺失 / 缺字段）
- KnowledgeGraph 基础属性（num_entities / num_relations / num_triples）
- k_hop_subgraph 基础 BFS + seed 全部不在 KG / seed 部分在 KG
- filter_similar_by_kg 基本过滤 / kg_empty bypass / min_overlap<=0 bypass
- 与 lab_kg.csv 端到端联动（≥20 三元组的真实数据）
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 允许 ``python -m pytest tests/test_kg.py`` 直接运行
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from lab_report_explainer.kg import (  # noqa: E402
    KnowledgeGraph,
    Subgraph,
    Triple,
    filter_similar_by_kg,
    load_triples,
    render_subgraph_ascii,
    render_subgraph_mermaid,
)
from lab_report_explainer.similarity import SimilarCase  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tiny_triples() -> list:
    """小型可预测 KG：电解质 + 血糖 + 贫血 + 感染 + 心梗。"""
    return [
        ("K", "has_finding", "hyperkalemia"),
        ("hyperkalemia", "treat_with", "calcium_gluconate"),
        ("hyperkalemia", "treat_with", "insulin_glucose"),
        ("Na", "has_finding", "hyponatremia"),
        ("Glu", "has_finding", "hypoglycemia"),
        ("hypoglycemia", "treat_with", "glucose_iv"),
        ("Hb", "has_finding", "anemia"),
        ("WBC", "has_finding", "leukocytosis"),
        ("leukocytosis", "indicates", "infection"),
        ("cTnI", "has_finding", "myocardial_infarction"),
        ("myocardial_infarction", "treat_with", "aspirin"),
    ]


@pytest.fixture
def tiny_kg(tiny_triples) -> KnowledgeGraph:
    return KnowledgeGraph(tiny_triples)


# ---------------------------------------------------------------------------
# load_triples
# ---------------------------------------------------------------------------


def test_load_triples_from_list_basic(tiny_triples):
    triples = load_triples(tiny_triples)
    assert len(triples) == len(tiny_triples)
    assert isinstance(triples[0], Triple)
    assert triples[0].head == "K"


def test_load_triples_skip_malformed_items():
    items = [
        ("A", "rel", "B"),
        ("only", "two",),
        ("X", "", "Y"),  # 空字段
        ("good", "r2", "z"),
    ]
    triples = load_triples(items)
    assert len(triples) == 2
    assert {t.head for t in triples} == {"A", "good"}


def test_load_triples_from_csv(tmp_path):
    csv_path = tmp_path / "kg.csv"
    csv_path.write_text(
        "head,relation,tail\nA,rel,B\nC,rel,D\n",
        encoding="utf-8",
    )
    triples = load_triples(csv_path)
    assert len(triples) == 2
    assert triples[0].head == "A"
    assert triples[1].relation == "rel"


def test_load_triples_missing_file_returns_empty(tmp_path):
    triples = load_triples(tmp_path / "nope.csv")
    assert triples == []


def test_load_triples_skips_blank_rows(tmp_path):
    csv_path = tmp_path / "kg.csv"
    csv_path.write_text(
        "head,relation,tail\nA,rel,B\n,,,\n,rel2,C\n",
        encoding="utf-8",
    )
    triples = load_triples(csv_path)
    assert len(triples) == 1


# ---------------------------------------------------------------------------
# KnowledgeGraph 基础
# ---------------------------------------------------------------------------


def test_kg_basic_stats(tiny_kg):
    # 11 三元组；entities = K, hyperkalemia, calcium_gluconate, insulin_glucose,
    # Na, hyponatremia, Glu, hypoglycemia, glucose_iv, Hb, anemia,
    # WBC, leukocytosis, infection, cTnI, myocardial_infarction, aspirin = 17
    assert tiny_kg.num_triples == 11
    assert tiny_kg.num_entities == 17
    # relations = has_finding, treat_with, indicates = 3
    assert tiny_kg.num_relations == 3
    assert tiny_kg.has_entity("K")
    assert not tiny_kg.has_entity("ZZZ")
    assert tiny_kg.has_relation("treat_with")


def test_kg_neighbors_1_hop(tiny_kg):
    nb = tiny_kg.neighbors("K", num_hops=1)
    # K 1 跳：hyperkalemia（无向邻接表）
    assert nb == ["hyperkalemia"]


def test_kg_neighbors_2_hop(tiny_kg):
    nb = tiny_kg.neighbors("K", num_hops=2)
    # K → hyperkalemia → {calcium_gluconate, insulin_glucose}
    assert "hyperkalemia" in nb
    assert "calcium_gluconate" in nb
    assert "insulin_glucose" in nb


def test_kg_neighbors_unknown_entity_returns_empty(tiny_kg):
    assert tiny_kg.neighbors("nope", num_hops=1) == []
    assert tiny_kg.neighbors("K", num_hops=0) == []


def test_kg_triples_property(tiny_kg):
    triples = tiny_kg.triples
    assert len(triples) == 11
    assert all(isinstance(t, Triple) for t in triples)


# ---------------------------------------------------------------------------
# k_hop_subgraph
# ---------------------------------------------------------------------------


def test_k_hop_subgraph_basic(tiny_kg):
    sub = tiny_kg.k_hop_subgraph(["K"], k=2)
    assert isinstance(sub, Subgraph)
    # seed + 1 跳 (hyperkalemia) + 2 跳 (calcium_gluconate, insulin_glucose) = 4
    assert sub.n_entities == 4
    assert "K" in sub.entities
    assert "hyperkalemia" in sub.entities
    assert "calcium_gluconate" in sub.entities
    # seed_mask：K=True，其余 False（按 entities 顺序校验）
    assert sub.seed_mask[sub.entities.index("K")] is True
    assert sub.seed_mask[sub.entities.index("hyperkalemia")] is False
    # triples：3 条（K→hyperkalemia, hyperkalemia→calcium_gluconate, hyperkalemia→insulin_glucose）
    assert sub.n_triples == 3
    assert {t.relation for t in sub.triples} == {"has_finding", "treat_with"}
    assert sub.relation_set == ["has_finding", "treat_with"]


def test_k_hop_subgraph_1_hop(tiny_kg):
    sub = tiny_kg.k_hop_subgraph(["K"], k=1)
    assert sub.n_entities == 2  # K + hyperkalemia
    assert sub.n_triples == 1


def test_k_hop_subgraph_0_hop_keeps_seed_only(tiny_kg):
    sub = tiny_kg.k_hop_subgraph(["K"], k=0)
    assert sub.entities == ["K"]
    assert sub.seed_mask == [True]
    assert sub.n_triples == 0


def test_k_hop_subgraph_seed_not_in_kg(tiny_kg):
    sub = tiny_kg.k_hop_subgraph(["nope"], k=2)
    assert sub.n_entities == 0
    assert sub.n_triples == 0
    assert sub.seed_codes == ["nope"]


def test_k_hop_subgraph_partial_seeds(tiny_kg):
    sub = tiny_kg.k_hop_subgraph(["K", "nope", "Glu"], k=1)
    # K → hyperkalemia；Glu → hypoglycemia（被保留的 seed）
    assert sub.seed_codes == ["K", "nope", "Glu"]
    assert "K" in sub.entities
    assert "Glu" in sub.entities
    assert "hyperkalemia" in sub.entities
    assert "hypoglycemia" in sub.entities
    assert "nope" not in sub.entities


def test_k_hop_subgraph_multi_seed_merged(tiny_kg):
    sub = tiny_kg.k_hop_subgraph(["Hb", "WBC"], k=1)
    assert "Hb" in sub.entities
    assert "anemia" in sub.entities
    assert "WBC" in sub.entities
    assert "leukocytosis" in sub.entities


def test_k_hop_subgraph_dedupe_seeds(tiny_kg):
    sub = tiny_kg.k_hop_subgraph(["K", "K", "K"], k=1)
    # seed_codes 去重保序
    assert sub.seed_codes == ["K"]
    assert sub.entities.count("K") == 1


def test_k_hop_subgraph_to_dict(tiny_kg):
    sub = tiny_kg.k_hop_subgraph(["K"], k=2)
    d = sub.to_dict()
    assert d["seed_codes"] == ["K"]
    assert d["n_hops"] == 2
    assert d["n_entities"] == sub.n_entities
    assert d["n_triples"] == sub.n_triples
    assert isinstance(d["triples"], list)
    assert all(isinstance(t, dict) for t in d["triples"])


def test_k_hop_subgraph_empty_seed_list(tiny_kg):
    sub = tiny_kg.k_hop_subgraph([], k=2)
    assert sub.n_entities == 0
    assert sub.n_triples == 0


# ---------------------------------------------------------------------------
# filter_similar_by_kg
# ---------------------------------------------------------------------------


def _case(sid: str, codes: list) -> SimilarCase:
    return SimilarCase(
        specimen_id=sid,
        distance=0.1,
        contributing_items=[(c, 1.5) for c in codes],
    )


def test_filter_similar_by_kg_keeps_overlapping(tiny_kg):
    candidates = [
        _case("A", ["K", "hyperkalemia"]),  # 完全相关
        _case("B", ["calcium_gluconate"]),  # 2 跳相关
        _case("C", ["Glu", "Hb"]),  # 与 seed 不相关
        _case("D", ["nope"]),  # 都不在子图
    ]
    kept, removed, info = filter_similar_by_kg(candidates, tiny_kg, ["K"], k=2)
    assert info["kg_empty"] is False
    assert info["n_input"] == 4
    assert info["n_kept"] == 2
    assert info["n_removed"] == 2
    kept_ids = [c.specimen_id for c in kept]
    removed_ids = [c.specimen_id for c in removed]
    assert set(kept_ids) == {"A", "B"}
    assert set(removed_ids) == {"C", "D"}


def test_filter_similar_by_kg_min_overlap_2(tiny_kg):
    candidates = [
        _case("A", ["K", "hyperkalemia"]),  # overlap=2
        _case("B", ["calcium_gluconate"]),  # overlap=1
    ]
    kept, removed, info = filter_similar_by_kg(
        candidates, tiny_kg, ["K"], k=2, min_overlap=2
    )
    assert [c.specimen_id for c in kept] == ["A"]
    assert [c.specimen_id for c in removed] == ["B"]
    assert info["min_overlap"] == 2


def test_filter_similar_by_kg_removes_unrelated(tiny_kg):
    """spec 验收：完全无关的候选必须被过滤掉。"""
    candidates = [
        _case("anemia_case", ["Hb", "anemia"]),
        _case("k_case", ["K"]),
        _case("glucose_case", ["Glu"]),
        _case("ctni_case", ["cTnI"]),
    ]
    # seed=cTnI → 子图内只含 cTnI/myocardial_infarction/aspirin
    kept, removed, info = filter_similar_by_kg(
        candidates, tiny_kg, ["cTnI"], k=2
    )
    assert [c.specimen_id for c in kept] == ["ctni_case"]
    assert {c.specimen_id for c in removed} == {"anemia_case", "k_case", "glucose_case"}
    assert info["subgraph_n_entities"] >= 1


def test_filter_similar_by_kg_empty_seed_in_kg(tiny_kg):
    candidates = [_case("A", ["K"])]
    kept, removed, info = filter_similar_by_kg(
        candidates, tiny_kg, ["unknown_entity"], k=2
    )
    assert info["kg_empty"] is True
    assert kept == candidates
    assert removed == []


def test_filter_similar_by_kg_empty_candidates(tiny_kg):
    kept, removed, info = filter_similar_by_kg([], tiny_kg, ["K"], k=2)
    assert kept == []
    assert removed == []
    assert info["n_input"] == 0
    assert info["kg_empty"] is False


def test_filter_similar_by_kg_min_overlap_zero_bypass(tiny_kg):
    candidates = [_case("A", ["Hb"])]
    kept, removed, info = filter_similar_by_kg(
        candidates, tiny_kg, ["K"], k=2, min_overlap=0
    )
    assert kept == candidates
    assert removed == []
    assert info["note"] == "min_overlap<=0, filter bypassed"


def test_filter_similar_by_kg_handles_empty_contributing_items(tiny_kg):
    """容错：candidate.contributing_items 为空 → overlap=0 → 默认被过滤。"""
    candidates = [SimilarCase(specimen_id="X", distance=0.0, contributing_items=[])]
    kept, removed, info = filter_similar_by_kg(candidates, tiny_kg, ["K"], k=2)
    assert kept == []
    assert len(removed) == 1


# ---------------------------------------------------------------------------
# 与真实 lab_kg.csv 端到端联动（spec §6 / task 10 step 1）
# ---------------------------------------------------------------------------


@pytest.fixture
def lab_kg() -> KnowledgeGraph:
    path = ROOT / "data" / "kg" / "lab_kg.csv"
    return KnowledgeGraph(path)


def test_lab_kg_csv_loads_at_least_20_triples(lab_kg):
    """task 10 step 1 验收：data/kg/lab_kg.csv ≥ 20 三元组。"""
    assert lab_kg.num_triples >= 20


def test_lab_kg_k_hop_subgraph_critical_k(lab_kg):
    """以 K 为 seed：1 跳出现 hyperkalemia；2 跳出现处置节点。"""
    sub1 = lab_kg.k_hop_subgraph(["K"], k=1)
    assert "hyperkalemia" in sub1.entities
    # calcium_gluconate 在 K→hyperkalemia→calcium_gluconate 的 2 跳
    assert "calcium_gluconate" not in sub1.entities

    sub2 = lab_kg.k_hop_subgraph(["K"], k=2)
    assert "hyperkalemia" in sub2.entities
    assert "calcium_gluconate" in sub2.entities
    assert "insulin_glucose" in sub2.entities


def test_lab_kg_filter_critical_k_case(lab_kg):
    candidates = [
        _case("good_k", ["K", "hyperkalemia"]),
        _case("good_anemia", ["Hb", "anemia"]),
        _case("good_cardiac", ["cTnI", "myocardial_infarction"]),
        _case("good_glu", ["Glu", "hypoglycemia"]),
    ]
    kept, removed, info = filter_similar_by_kg(
        candidates, lab_kg, ["K"], k=2
    )
    # K 的 2 跳子图含 K / hyperkalemia / calcium_gluconate / insulin_glucose /
    # sodium_polystyrene / potassium_supplement
    kept_ids = {c.specimen_id for c in kept}
    assert "good_k" in kept_ids
    # 其余三类 candidate 的 contributing_items 与 K 的子图无重叠，应被过滤
    assert "good_anemia" not in kept_ids
    assert "good_cardiac" not in kept_ids
    assert "good_glu" not in kept_ids
    assert info["subgraph_n_entities"] >= 3
    assert info["subgraph_n_triples"] >= 1


def test_lab_kg_filter_with_renal_seed(lab_kg):
    """以 Cr 为 seed：肾衰关联的 BUN / metabolic_acidosis 都该保留。"""
    candidates = [
        _case("renal", ["Cr", "renal_insufficiency"]),
        _case("bun_link", ["BUN", "azotemia"]),  # BUN→azotemia→renal_insufficiency 在子图内
        _case("acidosis", ["HCO3", "metabolic_acidosis"]),  # metabolic_acidosis→renal_insufficiency
        _case("cardiac_far", ["cTnI", "myocardial_infarction"]),
        _case("glucose_far", ["Glu", "hyperglycemia"]),
    ]
    kept, removed, info = filter_similar_by_kg(
        candidates, lab_kg, ["Cr"], k=2
    )
    kept_ids = {c.specimen_id for c in kept}
    assert "renal" in kept_ids
    assert "bun_link" in kept_ids
    assert "acidosis" in kept_ids
    # cardiac 与 glucose 与 Cr 子图无重叠（除非通过 metabolic_acidosis→renal_insufficiency 跨链）
    # 默认 k=2 故不展开，应被过滤
    assert info["n_input"] == 5


# ---------------------------------------------------------------------------
# task 28：本体链推理 — 关系类型加权 k 跳子图 + 子图相关性打分
# ---------------------------------------------------------------------------


from lab_report_explainer.kg import (  # noqa: E402
    DEFAULT_RELATION_WEIGHTS,
    resolve_relation_weights,
    score_subgraph_relevance,
)


@pytest.fixture
def weighted_triples() -> list:
    """带多种关系类型的 KG（task 28）：treat_with / contraindicates /
    has_finding / measured_by 都覆盖，便于验证关系加权与过滤。
    """
    return [
        ("K", "has_finding", "hyperkalemia"),
        ("hyperkalemia", "treat_with", "calcium_gluconate"),  # weight 2.0
        ("hyperkalemia", "treat_with", "insulin_glucose"),  # weight 2.0
        ("hyperkalemia", "contraindicates", "potassium_supplement"),  # weight 3.0
        ("K", "measured_by", "potassium_electrode"),  # weight 0.5（低）
        ("Na", "has_finding", "hyponatremia"),
        ("Na", "measured_by", "ion_selective_electrode"),  # weight 0.5
    ]


@pytest.fixture
def weighted_kg(weighted_triples) -> KnowledgeGraph:
    return KnowledgeGraph(weighted_triples)


def test_default_relation_weights_structure():
    """spec §6 task 28 默认权重表覆盖主要关系。"""
    assert DEFAULT_RELATION_WEIGHTS["treat_with"] >= 1.5
    assert DEFAULT_RELATION_WEIGHTS["contraindicates"] >= DEFAULT_RELATION_WEIGHTS["treat_with"]
    assert DEFAULT_RELATION_WEIGHTS["has_finding"] >= 1.0
    assert "measured_by" in DEFAULT_RELATION_WEIGHTS
    # measured_by 权重低（实验室溯源 ≠ 临床相关）
    assert DEFAULT_RELATION_WEIGHTS["measured_by"] < DEFAULT_RELATION_WEIGHTS["treat_with"]


def test_resolve_relation_weights_user_override():
    """用户显式权重覆盖默认；缺失键回退默认；非法值跳过。"""
    merged = resolve_relation_weights({"treat_with": 5.0, "bogus": "abc"})
    assert merged["treat_with"] == 5.0
    # 未声明的关系保留默认值
    assert merged["contraindicates"] == DEFAULT_RELATION_WEIGHTS["contraindicates"]
    # 非法值被丢弃（不写入）
    assert "bogus" not in merged


def test_resolve_relation_weights_none_returns_defaults():
    """None 入参 → 默认表（不影响向后兼容）。"""
    merged = resolve_relation_weights(None)
    assert merged == dict(DEFAULT_RELATION_WEIGHTS)


def test_k_hop_subgraph_relation_weights_basic(weighted_kg):
    """task 28 step 1：传 relation_weights 后子图包含权重信息。"""
    sub = weighted_kg.k_hop_subgraph(["K"], k=2)
    # 默认权重表与子图关系一致
    assert sub.relation_weights == DEFAULT_RELATION_WEIGHTS
    # 总权重：K→hyperkalemia(1.5) + hyperkalemia→calcium_gluconate(2.0) +
    #         hyperkalemia→insulin_glucose(2.0) + hyperkalemia→potassium_supplement(3.0)
    #         + K→potassium_electrode(0.5) = 9.0
    assert sub.total_weight == pytest.approx(9.0)
    # 按关系类型聚合
    assert sub.per_relation_weight["has_finding"] == pytest.approx(1.5)
    assert sub.per_relation_weight["treat_with"] == pytest.approx(4.0)  # 2 × 2.0
    assert sub.per_relation_weight["contraindicates"] == pytest.approx(3.0)
    assert sub.per_relation_weight["measured_by"] == pytest.approx(0.5)


def test_k_hop_subgraph_relation_weights_user_override(weighted_kg):
    """用户权重覆盖：把 treat_with 设为 10 → total_weight 应变大。"""
    sub_default = weighted_kg.k_hop_subgraph(["K"], k=2)
    sub_user = weighted_kg.k_hop_subgraph(
        ["K"], k=2, relation_weights={"treat_with": 10.0}
    )
    # 用户权重下 treat_with 出现 2 次 × 10 = 20（vs 默认 2 × 2 = 4）
    assert sub_user.total_weight > sub_default.total_weight
    assert sub_user.per_relation_weight["treat_with"] == pytest.approx(20.0)
    # 其它关系保留默认
    assert sub_user.per_relation_weight["contraindicates"] == pytest.approx(3.0)


def test_k_hop_subgraph_min_weight_filters_edges(weighted_kg):
    """task 28 step 2：min_weight 过滤掉 measured_by 这类低权重边。"""
    sub_all = weighted_kg.k_hop_subgraph(["K"], k=2)  # 默认 min_weight=0
    assert sub_all.n_triples == 5  # K→hyperkalemia + hyperkalemia→3 个 + K→electrode
    # 关键关系 ≥ 1.0 全部保留
    sub_key = weighted_kg.k_hop_subgraph(["K"], k=2, min_weight=1.0)
    # K→potassium_electrode(measured_by=0.5) 被过滤；K→hyperkalemia(1.5) 保留
    assert sub_key.n_triples < sub_all.n_triples
    assert "potassium_electrode" not in [t.tail for t in sub_key.triples]
    assert "hyperkalemia" in [t.tail for t in sub_key.triples]
    # 总权重扣掉 measured_by
    assert sub_key.total_weight == pytest.approx(8.5)  # 9.0 - 0.5


def test_k_hop_subgraph_min_weight_filters_measured_by_only(weighted_kg):
    """只过滤 measured_by：min_weight=1.0 应精确移除 1 条。"""
    sub = weighted_kg.k_hop_subgraph(["K"], k=2, min_weight=1.0)
    measured_by_count = sum(1 for t in sub.triples if t.relation == "measured_by")
    assert measured_by_count == 0
    # 关键节点仍在
    assert "hyperkalemia" in sub.entities
    assert "calcium_gluconate" in sub.entities


def test_k_hop_subgraph_backward_compatible_no_weights(weighted_kg):
    """不传 relation_weights 时行为与 task 10 一致（向后兼容）。"""
    sub = weighted_kg.k_hop_subgraph(["K"], k=2)
    # 默认权重表 + 全部三元组
    assert sub.n_triples == 5
    # seed 在前
    assert sub.entities[0] == "K"
    assert len(sub.entities) == 6
    assert set(sub.entities) == {
        "K",
        "hyperkalemia",
        "calcium_gluconate",
        "insulin_glucose",
        "potassium_supplement",
        "potassium_electrode",
    }


def test_k_hop_subgraph_relation_weights_seed_not_in_kg(weighted_kg):
    """seed 不在 KG：relation_weights 仍透传，total_weight=0。"""
    sub = weighted_kg.k_hop_subgraph(["nope"], k=2)
    assert sub.n_entities == 0
    assert sub.n_triples == 0
    assert sub.total_weight == 0.0
    # 权重表仍写入（供审计）
    assert sub.relation_weights == DEFAULT_RELATION_WEIGHTS


def test_k_hop_subgraph_to_dict_includes_weights(weighted_kg):
    """task 28 to_dict 包含关系权重相关字段。"""
    sub = weighted_kg.k_hop_subgraph(["K"], k=2)
    d = sub.to_dict()
    assert "relation_weights" in d
    assert "total_weight" in d
    assert "per_relation_weight" in d
    assert d["total_weight"] == pytest.approx(9.0)
    assert d["relation_weights"]["treat_with"] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# score_subgraph_relevance
# ---------------------------------------------------------------------------


def test_score_subgraph_relevance_higher_for_more_overlap(weighted_kg):
    """task 28 step 3：overlap 越大 → relevance_score 越高（核心断言）。"""
    sub = weighted_kg.k_hop_subgraph(["K"], k=2)
    # 高 overlap：候选含 K、hyperkalemia、calcium_gluconate 等多个子图节点
    high = score_subgraph_relevance(
        sub, ["K", "hyperkalemia", "calcium_gluconate", "insulin_glucose"]
    )
    # 低 overlap：仅 K
    low = score_subgraph_relevance(sub, ["K"])
    # 零 overlap：完全不在子图
    none_overlap = score_subgraph_relevance(sub, ["Glu", "Hb"])

    assert high["relevance_score"] > low["relevance_score"]
    assert low["relevance_score"] > none_overlap["relevance_score"]
    assert none_overlap["relevance_score"] == 0.0
    # 高 overlap 命中多个加权三元组
    assert high["n_overlap"] >= 3
    assert high["weighted_hits"] >= 5.5  # 至少 has_finding + treat_with × 2


def test_score_subgraph_relevance_weighted_by_relation(weighted_kg):
    """权重影响：treat_with 命中应比 measured_by 命中贡献更高。"""
    sub = weighted_kg.k_hop_subgraph(["K"], k=2)
    # 仅命中 measured_by 边（K→potassium_electrode）
    only_measured = score_subgraph_relevance(sub, ["K", "potassium_electrode"])
    # 仅命中 treat_with 边（K→hyperkalemia→calcium_gluconate）
    only_treat = score_subgraph_relevance(
        sub, ["K", "hyperkalemia", "calcium_gluconate"]
    )
    # treat_with 权重 2.0 vs measured_by 权重 0.5 → only_treat 加权命中更高
    assert only_treat["weighted_hits"] > only_measured["weighted_hits"]
    # 两者都用同一 total_weight 归一化
    assert only_treat["relevance_score"] > only_measured["relevance_score"]


def test_score_subgraph_relevance_uses_user_weights(weighted_kg):
    """用户权重覆盖：把 treat_with 拉满 → 加权命中大幅上升。"""
    # 默认权重版
    sub_default = weighted_kg.k_hop_subgraph(["K"], k=2)
    s_default = score_subgraph_relevance(
        sub_default, ["K", "calcium_gluconate"]
    )
    # 用户权重版：把 treat_with 设到 100，重新建子图
    sub_user = weighted_kg.k_hop_subgraph(
        ["K"], k=2, relation_weights={"treat_with": 100.0}
    )
    s_user = score_subgraph_relevance(
        sub_user,
        ["K", "calcium_gluconate"],
        relation_weights={"treat_with": 100.0},
    )
    # 用户权重的加权命中大幅上升（2 条 treat_with × 100 = 200 vs 2 × 2 = 4）
    assert s_user["weighted_hits"] > s_default["weighted_hits"]
    # 子图总权重也上升（用户版 treat_with 贡献 = 200）
    assert s_user["subgraph_total_weight"] > s_default["subgraph_total_weight"]
    # 1.5 + 100 + 100 + 3.0 + 0.5 = 205.0
    assert s_user["subgraph_total_weight"] == pytest.approx(205.0)
    # 归一化后 relevance_score：候选命中 2 条 treat_with 边，total_weight 中 treat_with 占比极高
    assert s_user["relevance_score"] > s_default["relevance_score"]


def test_score_subgraph_relevance_empty_subgraph(weighted_kg):
    """空子图 → kg_empty=True + relevance=0。"""
    empty_sub = weighted_kg.k_hop_subgraph(["nope"], k=2)
    score = score_subgraph_relevance(empty_sub, ["K"])
    assert score["kg_empty"] is True
    assert score["relevance_score"] == 0.0
    assert score["n_overlap"] == 0


def test_score_subgraph_relevance_empty_similar_codes(weighted_kg):
    """similar_case_codes 为空 → relevance=0。"""
    sub = weighted_kg.k_hop_subgraph(["K"], k=2)
    score = score_subgraph_relevance(sub, [])
    assert score["relevance_score"] == 0.0
    assert score["n_overlap"] == 0
    assert score["kg_empty"] is False


def test_score_subgraph_relevance_dedup_case_codes(weighted_kg):
    """similar_case_codes 去重：重复 ['K', 'K', 'K'] 等价于 ['K']。"""
    sub = weighted_kg.k_hop_subgraph(["K"], k=2)
    s_single = score_subgraph_relevance(sub, ["K"])
    s_dup = score_subgraph_relevance(sub, ["K", "K", "K"])
    assert s_single["n_overlap"] == s_dup["n_overlap"] == 1
    assert s_single["weighted_hits"] == s_dup["weighted_hits"]


def test_score_subgraph_relevance_normalization_upper_bound(weighted_kg):
    """relevance_score 上限为 1.0（即使 overlap 巨大）。"""
    sub = weighted_kg.k_hop_subgraph(["K"], k=2)
    # 用全集 entities 作 candidate
    score = score_subgraph_relevance(sub, sub.entities)
    assert 0.0 <= score["relevance_score"] <= 1.0


def test_score_subgraph_relevance_with_lab_kg(lab_kg):
    """与真实 lab_kg.csv 端到端联动：critical K 候选 → 高分。"""
    sub = lab_kg.k_hop_subgraph(["K"], k=2)
    high = score_subgraph_relevance(sub, ["K", "hyperkalemia", "calcium_gluconate"])
    assert high["relevance_score"] > 0
    # cardiac 候选与 K 子图无 overlap → 0
    cardiac = score_subgraph_relevance(sub, ["cTnI", "myocardial_infarction", "aspirin"])
    assert cardiac["relevance_score"] == 0.0


def test_score_subgraph_relevance_filter_similar_integration(lab_kg):
    """集成测试：用 score_subgraph_relevance 给 KNN Top-K 候选重排序打分。"""
    sub = lab_kg.k_hop_subgraph(["K"], k=2)
    candidates = [
        ("good_k", ["K", "hyperkalemia", "calcium_gluconate"]),  # 高分
        ("partial", ["K"]),  # 中分
        ("cardiac_far", ["cTnI", "myocardial_infarction"]),  # 0 分
    ]
    scored = [
        (sid, score_subgraph_relevance(sub, codes)["relevance_score"])
        for sid, codes in candidates
    ]
    # 排序后 good_k 应在 cardiac_far 之前
    order = [s[0] for s in sorted(scored, key=lambda x: -x[1])]
    assert order[0] == "good_k"
    assert order[-1] == "cardiac_far"
    assert scored[0][1] > scored[1][1] > scored[2][1]


# ---------------------------------------------------------------------------
# render_subgraph_ascii / render_subgraph_mermaid（task 29）
# ---------------------------------------------------------------------------


def test_render_ascii_includes_head_tail(tiny_kg):
    """render_subgraph_ascii 必须包含所有 head/tail 实体 + 关系名。

    校验要点（task 29 step）：
      - 头部元信息（hops/entities/triples/total_weight）输出
      - [seed] 标记出现
      - 子图内的 head / tail 实体名都能在文本中找到
      - 关系名（如 has_finding / treat_with）出现在 triples 段
      - 空子图也能输出（仅元信息 + No entities found.）
    """
    # 基础：K 2 跳 → 含 hyperkalemia / calcium_gluconate / insulin_glucose
    sub = tiny_kg.k_hop_subgraph(["K"], k=2)
    out = render_subgraph_ascii(sub)
    assert isinstance(out, str)
    assert "Knowledge Graph Subgraph" in out
    assert f"hops: {sub.n_hops}" in out
    assert f"entities: {sub.n_entities}" in out
    assert f"triples: {sub.n_triples}" in out
    # seed 标记
    assert "[seed]" in out
    assert "K" in out
    # head/tail 实体都应出现（至少含 hyperkalemia 和一处处置）
    assert "hyperkalemia" in out
    assert "calcium_gluconate" in out or "insulin_glucose" in out
    # 关系名出现在 triples 段
    assert "has_finding" in out or "treat_with" in out

    # 多 seed 合并：K + Na
    sub_multi = tiny_kg.k_hop_subgraph(["K", "Na"], k=1)
    out_multi = render_subgraph_ascii(sub_multi)
    assert "K" in out_multi
    assert "Na" in out_multi
    assert "hyponatremia" in out_multi

    # 空子图：seed 不在 KG
    sub_empty = tiny_kg.k_hop_subgraph(["UNKNOWN_CODE"], k=2)
    out_empty = render_subgraph_ascii(sub_empty)
    assert isinstance(out_empty, str)
    assert "Knowledge Graph Subgraph" in out_empty
    assert "No entities found." in out_empty


def test_render_ascii_max_nodes_truncates(tiny_kg):
    """max_nodes 截断：超出 max_nodes 应出现 truncation 提示。"""
    # tiny_kg 包含 K / Na / Glu / Hb / WBC / cTnI / 6 个诊断 / 多个处置 → 2 跳覆盖实体较多
    sub = tiny_kg.k_hop_subgraph(["K"], k=2)
    out_full = render_subgraph_ascii(sub, max_nodes=999)
    out_truncated = render_subgraph_ascii(sub, max_nodes=2)
    # 截断版应出现 "... (N more entities truncated)" 或 "... (N more triples truncated)"
    assert (
        "more entities truncated" in out_truncated
        or "more triples truncated" in out_truncated
    )
    # 不截断版不应出现 truncation 提示
    assert "truncated" not in out_full


def test_render_mermaid_valid_syntax(tiny_kg):
    """render_subgraph_mermaid 必须输出合法 mermaid ``graph LR`` 语法。

    校验要点（task 29 step）：
      - 第一行 ``graph LR``
      - seed 节点用 ``(( ... ))`` 圆形节点语法
      - 普通节点用 ``[ ... ]`` 矩形节点
      - 边标签用 ``-->|<relation>|`` 语法
      - 节点 ID 用 _mermaid_safe_id 清洗后的合法 ID（字母数字下划线）
      - 空子图仅 ``graph LR`` + 空图，不抛异常
      - 与 ASCII 渲染覆盖同一 K→hyperkalemia→treatment 链路
    """
    # 基础：K 2 跳
    sub = tiny_kg.k_hop_subgraph(["K"], k=2)
    out = render_subgraph_mermaid(sub)
    assert isinstance(out, str)
    assert out.startswith("graph LR")
    # seed 节点用圆形语法
    assert "((" in out  # seed 圆形标记
    # 普通节点矩形语法
    assert "[" in out and "]" in out
    # 边语法 A -->|label| B
    assert "-->" in out
    assert "|" in out  # 边标签

    # 空子图：仅 graph LR + 空图
    sub_empty = tiny_kg.k_hop_subgraph(["UNKNOWN_CODE"], k=2)
    out_empty = render_subgraph_mermaid(sub_empty)
    assert out_empty == "graph LR"
    assert "((" not in out_empty  # 无 seed 节点


def test_render_mermaid_node_id_safe(tiny_kg):
    """特殊字符 sanitize：节点名含特殊字符（如空格、连字符）应被 mermaid 安全的 ID 替换。

    通过注入特殊字符实体（如 'K (urgent)'）验证 sanitize 不破坏语法。
    """
    triples = [
        ("K (urgent)", "has_finding", "hyperkalemia/severe"),
        ("hyperkalemia/severe", "treat_with", "calcium-gluconate"),
    ]
    kg = KnowledgeGraph(triples)
    sub = kg.k_hop_subgraph(["K (urgent)"], k=2)
    out = render_subgraph_mermaid(sub)
    assert out.startswith("graph LR")
    # 原始特殊字符不应直接作为 mermaid 节点 ID（ID 行不应用原名）
    # mermaid 节点 ID 必须只含字母数字下划线 → 检查行不以未引号的特殊字符开头
    for line in out.splitlines():
        line_stripped = line.strip()
        if not line_stripped or line_stripped == "graph LR":
            continue
        # 节点声明行（不是边）：必须以合法 ID 字符起头
        if "-->" not in line_stripped:
            # 形如 "    nid([label])" 或 "    nid((label))"
            assert line_stripped[0].isalpha() or line_stripped[0] == "_", (
                f"mermaid node ID must start with letter or underscore: {line_stripped!r}"
            )


def test_render_mermaid_dedup_node_ids():
    """去重：不同原名 sanitize 后撞 ID 时（如 'K' 和 'K_1'）应避免重复声明。

    通过构造两条 sanitize 后会撞 ID 的实体名验证 mermaid 输出不重复声明。
    """
    triples = [
        ("K", "treat_with", "calcium"),
        ("K_1", "treat_with", "insulin"),
    ]
    kg = KnowledgeGraph(triples)
    sub = kg.k_hop_subgraph(["K", "K_1"], k=1)
    out = render_subgraph_mermaid(sub)
    # 应输出 graph LR + 节点声明 + 边；节点声明不重复
    node_decl_lines = [
        line for line in out.splitlines()
        if "-->" not in line and line.strip() != "graph LR" and line.strip()
    ]
    # 至少 2 个节点声明 + 去重后 ID 不重复
    declared_ids = []
    for line in node_decl_lines:
        # 节点声明格式: "    nid(...)" 或 "    nid[...]"
        first_token = line.strip().split("(")[0].split("[")[0].strip()
        if first_token:
            declared_ids.append(first_token)
    assert len(declared_ids) == len(set(declared_ids)), (
        f"mermaid node IDs must be unique: {declared_ids!r}"
    )


def test_render_ascii_includes_weights(tiny_kg):
    """ASCII triples 段应包含 relation 权重（task 28 扩展，与 task 29 整合）。

    校验 w= 标记出现在每条三元组行末尾。
    """
    sub = tiny_kg.k_hop_subgraph(["K"], k=2)
    out = render_subgraph_ascii(sub)
    # 至少一条三元组行包含 w=
    assert "w=" in out


def test_render_mermaid_with_lab_kg(lab_kg):
    """与 lab_kg.csv 端到端渲染（task 29 集成验证）。"""
    sub = lab_kg.k_hop_subgraph(["K"], k=2)
    ascii_out = render_subgraph_ascii(sub)
    mermaid_out = render_subgraph_mermaid(sub)
    assert "Knowledge Graph Subgraph" in ascii_out
    assert "hyperkalemia" in ascii_out  # lab_kg 中 K→hyperkalemia
    assert mermaid_out.startswith("graph LR")
    assert "K" in mermaid_out or "K" in ascii_out