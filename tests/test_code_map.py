"""Tests for code_map.py (LOINC 本体)。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# 让 src/ 可被 import
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lab_report_explainer.code_map import (
    CodeMap,
    UnitConversion,
    get_ancestors,
    get_ancestors_chain,
    load_loinc,
    load_unit_conversions,
    normalize_unit,
    reload_default_code_map,
)  # noqa: E402


FIXTURE_PATH = ROOT / "data" / "code_maps" / "loinc_zh.csv"
UNITS_PATH = ROOT / "data" / "code_maps" / "units.yaml"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cm() -> CodeMap:
    """加载内置 LOINC fixture。"""
    assert FIXTURE_PATH.exists(), f"missing fixture: {FIXTURE_PATH}"
    code_map = CodeMap()
    n = code_map.load(FIXTURE_PATH)
    assert n >= 10, f"expected ≥10 rows, got {n}"
    return code_map


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_load_loinc_basic(cm: CodeMap) -> None:
    """加载 ≥10 行常见检验项（K/Na/Cl/Glu/Hb/WBC/PLT/Cr/BUN/ALT）。"""
    expected_codes = {
        "LP14786-8",  # K
        "LP14666-2",  # Na
        "LP14635-7",  # Cl
        "LP15421-0",  # Glu mmol
        "LP33452-4",  # Hb
        "LP7771-6",   # WBC
        "LP28570-9",  # PLT
        "LP14664-7",  # Cr
        "LP14920-2",  # BUN
        "LP15333-8",  # ALT
    }
    assert expected_codes.issubset(set(cm.codes))


def test_lookup_exact(cm: CodeMap) -> None:
    """精确查找 LOINC code → (name_zh, category, parent)。"""
    result = cm.lookup("LP14786-8")  # K
    assert result is not None
    name_zh, category, parent = result
    assert name_zh == "钾"
    assert category == "电解质"
    assert parent == "electrolytes"


def test_lookup_missing_returns_none(cm: CodeMap) -> None:
    """未知 code → None，不抛异常。"""
    assert cm.lookup("LP-DOES-NOT-EXIST") is None


def test_get_ancestors_chain(cm: CodeMap) -> None:
    """K → 父级 electrolytes → 终止。"""
    chain = cm.get_ancestors("LP14786-8")
    assert "electrolytes" in chain
    # 顶层终止：不应再次回到自身 / 不应无限循环
    assert chain.count("electrolytes") == 1


def test_get_ancestors_unknown(cm: CodeMap) -> None:
    """未知 code 返回空列表，不抛异常。"""
    assert cm.get_ancestors("LP-XYZ-999") == []


def test_find_by_name_zh_exact(cm: CodeMap) -> None:
    """中文名精确匹配：钾 → K。"""
    code = cm.find_by_name_zh("钾")
    assert code in {"LP14786-8", "LP15099-4"}


def test_find_by_name_zh_fallback(cm: CodeMap) -> None:
    """中文名近似匹配：血钾（≥0.5）应能匹配到「钾」。"""
    code = cm.find_by_name_zh("血钾", threshold=0.5)
    assert code in {"LP14786-8", "LP15099-4"}


def test_find_by_name_zh_no_match(cm: CodeMap) -> None:
    """完全无关名（阈值之上）返回 None + 写 warning。"""
    cm.warnings.clear()
    code = cm.find_by_name_zh("不相关的化验项目XYZ", threshold=0.9)
    assert code is None
    assert any("find_by_name_zh" in w for w in cm.warnings)


def test_find_by_name_zh_empty_input(cm: CodeMap) -> None:
    """空字符串 → None。"""
    assert cm.find_by_name_zh("") is None


def test_load_missing_file(tmp_path: Path) -> None:
    """缺失文件 → 写 warning + 返回 0，不抛异常。"""
    cm = CodeMap()
    n = cm.load(tmp_path / "no_such.csv")
    assert n == 0
    assert any("file not found" in w for w in cm.warnings)


def test_multi_unit_aggregation() -> None:
    """同一 LOINC code 多单位时聚合到 units dict。"""
    cm = CodeMap()
    # K code (LP14786-8) 在 fixture 中只有 mmol/L；Cr code (LP14664-7) 有两单位
    cr_entry = cm.get_entry("LP14664-7")
    cm.load(FIXTURE_PATH)
    cr_entry = cm.get_entry("LP14664-7")
    assert cr_entry is not None
    assert "μmol/L" in cr_entry.units
    assert "mg/dL" in cr_entry.units
    assert cr_entry.default_unit in {"μmol/L", "mg/dL"}


def test_default_unit_preferred_order() -> None:
    """default_unit 在多单位时优先 mmol/L > mg/dL > 其余。"""
    cm = CodeMap()
    cm.load(FIXTURE_PATH)
    # Cr 同时有 μmol/L 和 mg/dL；按优先序应选 μmol/L
    cr = cm.get_entry("LP14664-7")
    assert cr is not None
    assert cr.default_unit == "μmol/L"


def test_by_unit_lookup(cm: CodeMap) -> None:
    """按单位反查 code 列表。"""
    codes = cm.by_unit("mmol/L")
    assert "LP14786-8" in codes  # K mmol/L
    assert "LP14666-2" in codes  # Na mmol/L


def test_load_loinc_module_function() -> None:
    """load_loinc 顶层便捷函数应与 CodeMap().load() 等价。"""
    cm = load_loinc(FIXTURE_PATH)
    assert isinstance(cm, CodeMap)
    assert len(cm) >= 10


def test_categories_property(cm: CodeMap) -> None:
    """categories() 返回去重的类目列表。"""
    cats = cm.categories()
    assert "电解质" in cats
    assert "血常规" in cats
    assert "代谢" in cats


# ---------------------------------------------------------------------------
# Task 18 · 扩展 find_by_name_zh / normalize_unit / get_ancestors_chain
# ---------------------------------------------------------------------------


def test_find_by_name_zh_fuzzy_match(cm: CodeMap) -> None:
    """find_by_name_zh 模糊匹配（task 18）。

    「血钾」与「钾」的 SequenceMatcher 比值应 ≥ 0.5（中文单字差异）
    → 在默认阈值 0.7 下不应命中（0.5 < 0.7）。降低阈值到 0.5 后可命中
    K 的两个 LOINC code 之一。
    """
    cm.warnings.clear()
    # 默认阈值 0.7：「血钾」 vs 「钾」 ratio ≈ 0.5 < 0.7 → 不命中 + warning
    miss = cm.find_by_name_zh("血钾")
    assert miss is None
    assert any("find_by_name_zh" in w for w in cm.warnings)

    # 降低阈值到 0.5 后可命中 K
    cm.warnings.clear()
    hit = cm.find_by_name_zh("血钾", threshold=0.5)
    assert hit in {"LP14786-8", "LP15099-4"}

    # 不同长度的别名也应在更宽容的阈值下命中（葡萄糖 → Glu）
    cm.warnings.clear()
    hit_glu = cm.find_by_name_zh("血清葡萄糖", threshold=0.5)
    assert hit_glu in {"LP15421-0", "LP15408-7"}


def test_normalize_unit_k_mmol_to_meq() -> None:
    """normalize_unit：K 单价离子 mmol/L ↔ mEq/L（task 18）。

    验证：
    - data/code_maps/units.yaml 至少 5 组换算（≥5 验收要求）
    - K mmol/L → mEq/L：factor=1.0，6.4 → 6.4
    - K mEq/L → mmol/L：factor=1.0，反向同样
    - Na 同样单价离子等价
    - Glu mg/dL ↔ mmol/L：factor=0.0555 / 18.0182
    - Cr mg/dL → μmol/L：factor=88.4
    - Hb g/dL → g/L：factor=10.0
    """
    assert UNITS_PATH.exists(), f"missing units fixture: {UNITS_PATH}"
    conv = load_unit_conversions(UNITS_PATH)
    assert len(conv) >= 10, f"expected ≥10 conversion entries, got {len(conv)}"

    # K 单价离子 mmol/L ↔ mEq/L（核心断言）
    assert normalize_unit(6.4, "mmol/L", "mEq/L", conv, "K") == pytest.approx(6.4)
    assert normalize_unit(6.4, "mEq/L", "mmol/L", conv, "K") == pytest.approx(6.4)

    # Na 同样单价离子等价
    assert normalize_unit(140.0, "mmol/L", "mEq/L", conv, "Na") == pytest.approx(140.0)

    # Glu 双向
    assert normalize_unit(108.0, "mg/dL", "mmol/L", conv, "Glu") == pytest.approx(5.994)
    assert normalize_unit(5.5, "mmol/L", "mg/dL", conv, "Glu") == pytest.approx(99.1001)

    # Cr mg/dL → μmol/L（中文 / 希腊字母 μ）
    assert normalize_unit(1.0, "mg/dL", "μmol/L", conv, "Cr") == pytest.approx(88.4)
    assert normalize_unit(88.0, "μmol/L", "mg/dL", conv, "Cr") == pytest.approx(0.9944)

    # BUN 双向
    assert normalize_unit(7.0, "mg/dL", "mmol/L", conv, "BUN") == pytest.approx(2.499)

    # Hb 双向
    assert normalize_unit(14.0, "g/dL", "g/L", conv, "Hb") == pytest.approx(140.0)
    assert normalize_unit(140.0, "g/L", "g/dL", conv, "Hb") == pytest.approx(14.0)

    # 同单位直接返回
    assert normalize_unit(5.0, "mmol/L", "mmol/L", conv, "K") == pytest.approx(5.0)

    # None value → None（不抛）
    assert normalize_unit(None, "mmol/L", "mEq/L", conv, "K") is None
    # 空 src_unit → None（不抛）
    assert normalize_unit(5.0, None, "mEq/L", conv, "K") is None
    assert normalize_unit(5.0, "", "mEq/L", conv, "K") is None
    # 不可转 float → None
    assert normalize_unit("abc", "mmol/L", "mEq/L", conv, "K") is None
    # 未匹配换算 → None（K mg/dL 在表里没有）
    assert normalize_unit(5.0, "mg/dL", "mmol/L", conv, "K") is None


def test_get_ancestors_chain_with_relations(cm: CodeMap) -> None:
    """get_ancestors_chain：返回 [(parent, relation)] 链（task 18）。

    验证：
    - K（LP14786-8）→ parent=electrolytes（类目，非 LOINC code）→
      relation="in_category"
    - 链尾"electrolytes"本身无父级（不在 _entries 中），故停在 [(electrolytes, in_category)]
    - 未知 code → 空链（不抛）
    - 与 CodeMap.get_ancestors 输出一致（仅多 relation 字段）
    """
    chain = cm.get_ancestors_chain("LP14786-8")  # K
    assert chain == [("electrolytes", "in_category")]

    # Na：同样到 electrolytes
    chain_na = cm.get_ancestors_chain("LP14666-2")
    assert chain_na == [("electrolytes", "in_category")]

    # Glu：parent=metabolism
    chain_glu = cm.get_ancestors_chain("LP15421-0")
    assert chain_glu == [("metabolism", "in_category")]

    # Cr：parent=renal_function
    chain_cr = cm.get_ancestors_chain("LP14664-7")
    assert chain_cr == [("renal_function", "in_category")]

    # 未知 code → 空链 + warning（不抛）
    cm.warnings.clear()
    assert cm.get_ancestors_chain("LP-XYZ-999") == []
    assert any("get_ancestors_chain" in w for w in cm.warnings)

    # 与 get_ancestors 一致性：仅多出 relation 字段
    plain_chain = cm.get_ancestors("LP14786-8")
    assert [p for p, _ in chain] == plain_chain

    # relation 类型校验：仅 in_category（fixture 中所有 parent 都是类目名）
    for _parent, relation in chain:
        assert relation in {"in_category", "is_a"}

    # 模块级便捷函数（与实例方法结果一致）
    assert get_ancestors_chain("LP14786-8") == [("electrolytes", "in_category")]
    assert get_ancestors("LP14786-8") == ["electrolytes"]