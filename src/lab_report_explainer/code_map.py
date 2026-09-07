"""LOINC-style code map (code_map.py).

融合证据：仿 PyHealth/pyhealth/medcode/InnerMap.load / lookup /
get_ancestors 的接口契约；但数据源是 LIS 检验项 + LOINC code，
不是 ICD9CM。具体落点：

- ``load_loinc(path)``  加载 ``data/code_maps/loinc_zh.csv``，构建
  ``{loinc_code → CodeEntry}`` 索引；同一 LOINC code 多单位时合并为
  ``CodeEntry`` 的 ``units`` 字段（dict[unit → UnitInfo）以支持
  task 18 的 ``normalize_unit`` 扩展。
- ``lookup(code)``      返回 ``(name_zh, category, parent_code)`` 三元组；
  parent_code 取 LOINC 父子级链中的父级（这里用 ``parent`` 字段做
  同义父级，例如 ``electrolytes`` 是 K/Na/Cl/HCO3 的父级类目）。
- ``get_ancestors(code)``  返回 ``[parent, parent_of_parent, ...]``
  的父子级链；当 parent 是顶层类目时链终止。
- ``get_ancestors_chain(code)``  task 18 扩展：返回
  ``[(parent, relation), ...]``，relation 区分「in_category」/「is_a」
  两种语义（category 是非 LOINC 类目；is_a 是 LOINC 父子级）。
- ``find_by_name_zh(name_zh)``  中文名模糊匹配（LIS 报表常以中文
  名为唯一键，LOINC code 经常缺失），用 ``difflib.SequenceMatcher``
  做归一化相似度比较，``threshold`` 之下返回空 + 写 ``code_map``
  内部 miss 计数（便于后续在 report 里提示「未标准化的检验项」）。
- ``normalize_unit(value, src_unit, target_unit)``  task 18 扩展：
  把数值从 src_unit 换算到 target_unit；使用
  ``data/code_maps/units.yaml`` 的换算表，与 rules_engine 的
  ``normalize_value`` 同一语义但解耦（本体层 vs 规则层）。

设计原则：
- 永远 **不** 抛异常阻断业务流；缺失 / 模糊 / 歧义时返回空 + 写
  ``code_map.warnings``，由调用方决定如何兜底（规则层 / 相似检索层）。
- LOINC code 缺失但有中文名时，仍可走 ``find_by_name_zh``。
- 单位不一致在数据层显式记录（一个 code 多 unit 行），由
  ``normalize_unit`` 在 task 18 实际换算；本模块只暴露元数据。

Phase 4 任务对应：
- Task 4  本文件 + tests/test_code_map.py
- Task 18 find_by_name_zh 阈值/模糊扩展 + normalize_unit
         + get_ancestors_chain（带关系类型）
"""

from __future__ import annotations

import csv
import difflib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import yaml


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class UnitInfo:
    """同一 LOINC code 下某一单位的参考范围与换算元数据。"""

    unit: str
    ref_low: Optional[float] = None
    ref_high: Optional[float] = None


@dataclass
class CodeEntry:
    """LOINC code（或中文名）对应的元数据。"""

    loinc_code: str
    name_zh: str
    name_en: str
    category: str
    parent: str
    units: Dict[str, UnitInfo] = field(default_factory=dict)

    @property
    def default_unit(self) -> Optional[str]:
        if not self.units:
            return None
        # SI 单位与检验常用顺序：μmol/L > mmol/L > mg/dL > mEq/L > 其余；
        # 院内肌酐 / 尿酸 / 胆红素 等中文医院常用 μmol/L 报，优先取它。
        for preferred in ("μmol/L", "mmol/L", "mEq/L", "g/L", "10^9/L",
                          "U/L", "ng/mL", "mg/dL", "s", "mg/L FEU"):
            if preferred in self.units:
                return preferred
        return next(iter(self.units))


# ---------------------------------------------------------------------------
# CodeMap 主类
# ---------------------------------------------------------------------------


class CodeMap:
    """LOINC 本体（中文名 + 单位多映射）。

    单例 / 多例皆可；建议每条规则版本 rebuild 一次，避免运行时漂移。
    """

    def __init__(self) -> None:
        self._entries: Dict[str, CodeEntry] = {}            # loinc_code → entry
        self._name_zh_index: Dict[str, str] = {}            # name_zh → loinc_code
        self._by_unit: Dict[str, List[str]] = {}            # unit → [loinc_code]
        self.warnings: List[str] = []

    # ----- 索引统计 / 测试可见 -----

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def codes(self) -> List[str]:
        return list(self._entries.keys())

    def categories(self) -> List[str]:
        return sorted({e.category for e in self._entries.values()})

    # ----- 加载 -----

    def load(self, path: Path | str) -> int:
        """从 CSV 加载，返回条目数；空文件返回 0。"""
        path = Path(path)
        if not path.exists():
            self.warnings.append(f"code_map.load: file not found {path}")
            return 0

        count = 0
        with path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if not row.get("loinc_code"):
                    continue
                entry = self._upsert(row)
                self._name_zh_index.setdefault(entry.name_zh, entry.loinc_code)
                unit = row.get("default_unit") or ""
                if unit:
                    self._by_unit.setdefault(unit, []).append(entry.loinc_code)
                count += 1
        return count

    # ----- 查找 -----

    def lookup(self, code: str) -> Optional[Tuple[str, str, str]]:
        """精确查找 code → ``(name_zh, category, parent)``；未命中返回 None。"""
        entry = self._entries.get(code)
        if entry is None:
            return None
        return entry.name_zh, entry.category, entry.parent

    def get_entry(self, code: str) -> Optional[CodeEntry]:
        return self._entries.get(code)

    def get_ancestors(self, code: str) -> List[str]:
        """返回从直接父级向上的链；顶层类目终止。

        父级缺失 / code 未命中 → 空列表（不抛异常）。
        """
        entry = self._entries.get(code)
        if entry is None:
            self.warnings.append(f"get_ancestors: unknown code {code}")
            return []
        chain: List[str] = []
        seen = {code}
        current_parent = entry.parent
        while current_parent and current_parent not in seen:
            chain.append(current_parent)
            seen.add(current_parent)
            # 父级若是 LOINC code，沿父子链继续；
            # 若是中文类目（electrolytes 等），停在中文类目。
            parent_entry = self._entries.get(current_parent)
            current_parent = parent_entry.parent if parent_entry else ""
        return chain

    def get_ancestors_chain(self, code: str) -> List[Tuple[str, str]]:
        """返回带关系类型的父子级链（task 18）。

        与 :meth:`get_ancestors` 对比：本方法把每条父级关系标上类型标签，
        便于：

        - 报告渲染阶段展示「K 属于电解质类（in_category）」或
          「K 是 Na 的同类（is_a 父级关系）」；
        - KG 过滤（task 10）把 ``in_category`` 与 ``is_a`` 区别对待，
          例如仅沿 ``is_a`` 链路 BFS。

        关系类型判定规则：

        - 父级本身在 ``_entries`` 中（即父级是 LOINC code） → ``"is_a"``
        - 父级不在 ``_entries`` 中（即父级是 category 类目名） →
          ``"in_category"``
        - 父级为空字符串 → 链路终止（不追加）

        Parameters
        ----------
        code:
            LOINC code 或已知 entry 的 key。

        Returns
        -------
        list[tuple[str, str]]
            ``[(parent, relation), ...]``，按 BFS 顺序由近及远。空 code
            或未知 code → ``[]``（不抛异常）。
        """
        entry = self._entries.get(code)
        if entry is None:
            self.warnings.append(f"get_ancestors_chain: unknown code {code}")
            return []
        chain: List[Tuple[str, str]] = []
        seen = {code}
        current_parent = entry.parent
        while current_parent and current_parent not in seen:
            relation = "is_a" if current_parent in self._entries else "in_category"
            chain.append((current_parent, relation))
            seen.add(current_parent)
            parent_entry = self._entries.get(current_parent)
            current_parent = parent_entry.parent if parent_entry else ""
        return chain

    def find_by_name_zh(self, name_zh: str, threshold: float = 0.7) -> Optional[str]:
        """中文名查找：精确 → SequenceMatcher 模糊 → 仍无 → None。

        Args:
            name_zh: 待查找的中文名（如 ``"钾"``、``"血糖"``、``"血钾"``）。
            threshold: 相似度阈值（0–1），低于即放弃。
        """
        if not name_zh:
            return None
        key = name_zh.strip()
        # 1) 精确
        if key in self._name_zh_index:
            return self._name_zh_index[key]

        # 2) 模糊
        best_ratio = 0.0
        best_code: Optional[str] = None
        for zh, code in self._name_zh_index.items():
            ratio = difflib.SequenceMatcher(None, key, zh).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_code = code

        if best_ratio >= threshold and best_code is not None:
            return best_code

        self.warnings.append(
            f"find_by_name_zh: miss {name_zh!r} best={best_ratio:.2f}"
        )
        return None

    def by_unit(self, unit: str) -> List[str]:
        """按单位反查 code 列表（用于单位换算前的可达性核对）。"""
        return list(self._by_unit.get(unit, []))

    # ----- 内部 -----

    def _upsert(self, row: Dict[str, str]) -> CodeEntry:
        code = row["loinc_code"].strip()
        existing = self._entries.get(code)
        if existing is None:
            existing = CodeEntry(
                loinc_code=code,
                name_zh=row.get("name_zh", "").strip(),
                name_en=row.get("name_en", "").strip(),
                category=row.get("category", "").strip(),
                parent=row.get("parent", "").strip(),
            )
            self._entries[code] = existing
        else:
            # 同一 code 多 unit 行：补齐 name_zh/category/parent 的空字段
            if not existing.name_zh and row.get("name_zh"):
                existing.name_zh = row["name_zh"].strip()
            if not existing.name_en and row.get("name_en"):
                existing.name_en = row["name_en"].strip()
            if not existing.category and row.get("category"):
                existing.category = row["category"].strip()
            if not existing.parent and row.get("parent"):
                existing.parent = row["parent"].strip()

        unit = (row.get("default_unit") or "").strip()
        if unit:
            ref_low = self._parse_float(row.get("ref_low"))
            ref_high = self._parse_float(row.get("ref_high"))
            existing.units[unit] = UnitInfo(unit=unit, ref_low=ref_low, ref_high=ref_high)
        return existing

    @staticmethod
    def _parse_float(value: Optional[str]) -> Optional[float]:
        if value is None or value == "":
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None


# ---------------------------------------------------------------------------
# 模块级便捷函数（仿 InnerMap 顶层签名）
# ---------------------------------------------------------------------------


def load_loinc(path: Path | str) -> CodeMap:
    """加载 LOINC CSV 并返回 ``CodeMap``。"""
    cm = CodeMap()
    cm.load(path)
    return cm


# ---------------------------------------------------------------------------
# 单位换算（task 18 · 本体层 normalize_unit）
# ---------------------------------------------------------------------------
#
# 与 rules_engine.normalize_value 同一语义但解耦：
# - rules_engine.normalize_value 供「规则评估前」做阈值单位归一（与
#   data/rules/units.yaml 配套）；
# - 本模块 normalize_unit 供「本体映射层」做单位归一（与
#   data/code_maps/units.yaml 配套）；当 CodeMap entry 多单位但 LIS
#   给出非 default_unit 时，先用 normalize_unit 把值归一到 default_unit，
#   再让规则层使用规则自己的单位体系比较阈值。
# ---------------------------------------------------------------------------


@dataclass
class UnitConversion:
    """单位换算条目（task 18）。

    公式：``dst_value = src_value * factor + offset``。
    """

    item_code: str
    src_unit: str
    dst_unit: str
    factor: float = 1.0
    offset: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "item_code": self.item_code,
            "src_unit": self.src_unit,
            "dst_unit": self.dst_unit,
            "factor": self.factor,
            "offset": self.offset,
        }


def load_unit_conversions(
    path: Optional[Path | str] = None,
    conversions: Optional[Iterable[UnitConversion | Dict[str, object]]] = None,
) -> List[UnitConversion]:
    """加载单位换算表（task 18）。

    支持两种入口：

    1. 指定 YAML ``path``：解析 ``data/code_maps/units.yaml`` 结构::

        conversions:
          - item_code: K
            src_unit: mmol/L
            dst_unit: mEq/L
            factor: 1.0

       路径为 ``None`` 时使用默认 ``data/code_maps/units.yaml``
       （环境变量 ``LABREPORT_UNITS_PATH`` 可覆盖）。

    2. 直接传入 ``conversions`` iterable：可以是 :class:`UnitConversion`
       列表，也可以是 ``{"item_code": ..., "src_unit": ..., ...}`` dict
       列表（便于测试注入）。

    缺失文件 / 解析失败 → 返回空列表（best-effort，与 ``load_rules``
    行为一致；**不抛异常**）。
    """
    if conversions is not None:
        out: List[UnitConversion] = []
        for entry in conversions:
            if isinstance(entry, UnitConversion):
                out.append(entry)
            elif isinstance(entry, dict):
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

    if path is None:
        import os

        env_path = os.environ.get("LABREPORT_UNITS_PATH")
        if env_path:
            path = env_path
        else:
            # 本文件位于 src/lab_report_explainer/code_map.py
            #   上溯三级到 lab-report-explainer/，再下钻 data/code_maps/
            path = (
                Path(__file__).resolve().parents[2]
                / "data"
                / "code_maps"
                / "units.yaml"
            )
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
    out2: List[UnitConversion] = []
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
        out2.append(UnitConversion(
            item_code=item_code,
            src_unit=src_unit,
            dst_unit=dst_unit,
            factor=factor,
            offset=offset,
        ))
    return out2


def normalize_unit(
    value: object,
    src_unit: Optional[str],
    target_unit: str,
    conversions: Optional[List[UnitConversion]] = None,
    item_code: Optional[str] = None,
) -> Optional[float]:
    """把 ``value`` 从 ``src_unit`` 换算到 ``target_unit``（task 18）。

    与 :func:`rules_engine.normalize_value` 同语义但独立：本体层用
    ``data/code_maps/units.yaml``，规则层用 ``data/rules/units.yaml``。

    返回 ``float`` 或 ``None``（**不抛异常**）：

    - ``value`` 为 ``None`` 或不可转 ``float`` → ``None``
    - ``src_unit`` 为空 / ``None`` → ``None``
    - ``src_unit == dst_unit``（trim 后） → ``float(value)``
    - 在 ``conversions`` 中按 ``(item_code, src_unit, dst_unit)``
      精确匹配 → ``value * factor + offset``
    - 未提供 ``item_code`` 时按 ``(src_unit, dst_unit)`` 全局兜底匹配
    - 未找到换算 → ``None``

    Parameters
    ----------
    value:
        数值；支持 ``int`` / ``float`` / 数字字符串。
    src_unit:
        源单位；为空 / ``None`` → 返回 ``None``。
    target_unit:
        目标单位。
    conversions:
        已加载的 :class:`UnitConversion` 列表；为 ``None`` 时不做换算
        （仅在同单位时返回原值，否则返回 ``None``）。
    item_code:
        检验项目代码；提供时仅精确匹配 ``(item_code, src, dst)``，
        不退化到全局匹配（避免不同 item 单位相同但换算系数不同）。
    """
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if src_unit is None or not str(src_unit).strip():
        return None
    src = str(src_unit).strip()
    dst = str(target_unit).strip()
    if src == dst:
        return v
    if conversions:
        match: Optional[UnitConversion] = None
        if item_code:
            # 提供 item_code 时只精确匹配 (item_code, src, dst)；
            # 不退化为全局 (src, dst) 匹配 —— 不同 item 即使单位对
            # 相同（K mg/dL 与 Glu mg/dL），换算系数完全不同，
            # 用错 item 的因子会得到错误的换算结果。
            for c in conversions:
                if c.item_code == item_code and c.src_unit == src and c.dst_unit == dst:
                    match = c
                    break
        else:
            # 未提供 item_code 时按 (src_unit, dst_unit) 全局兜底匹配。
            for c in conversions:
                if c.src_unit == src and c.dst_unit == dst:
                    match = c
                    break
        if match is not None:
            return v * match.factor + match.offset
    return None


# ---------------------------------------------------------------------------
# 模块级便捷函数（task 18 · InnerMap 顶层签名同构）
# ---------------------------------------------------------------------------
#
# 与 ``load_loinc`` 同一思路：让上游不必显式 ``CodeMap()`` 实例化即可
# 调用核心查询操作。底层仍是 ``CodeMap`` 实例，只是路径走一遍临时构造。
# 与 InnerMap.load/lookup/get_ancestors 同名同签名（参数顺序一致）。
# ---------------------------------------------------------------------------


_DEFAULT_CODE_MAP: Optional[CodeMap] = None


def _default_code_map() -> CodeMap:
    """懒加载默认 LOINC 表（data/code_maps/loinc_zh.csv）。

    优先读取环境变量 ``LABREPORT_LOINC_PATH``，否则用本模块同目录的
    默认 fixture。文件缺失时返回空 CodeMap（不抛异常）。
    """
    import os

    global _DEFAULT_CODE_MAP
    if _DEFAULT_CODE_MAP is not None:
        return _DEFAULT_CODE_MAP
    cm = CodeMap()
    candidate = os.environ.get("LABREPORT_LOINC_PATH")
    if candidate:
        cm.load(candidate)
    else:
        # 本文件位于 src/lab_report_explainer/code_map.py
        #   上溯三级到 lab-report-explainer/，再下钻 data/code_maps/
        default_path = (
            Path(__file__).resolve().parents[2] / "data" / "code_maps" / "loinc_zh.csv"
        )
        cm.load(default_path)
    _DEFAULT_CODE_MAP = cm
    return cm


def find_by_name_zh(name_zh: str, threshold: float = 0.7) -> Optional[str]:
    """便捷入口：使用默认 LOINC 表按中文名查找 code。

    等价 ``_default_code_map().find_by_name_zh(name_zh, threshold)``。
    """
    return _default_code_map().find_by_name_zh(name_zh, threshold=threshold)


def get_ancestors(code: str) -> List[str]:
    """便捷入口：默认 LOINC 表的 ``get_ancestors``。

    等价 ``_default_code_map().get_ancestors(code)``。
    """
    return _default_code_map().get_ancestors(code)


def get_ancestors_chain(code: str) -> List[Tuple[str, str]]:
    """便捷入口：默认 LOINC 表的 ``get_ancestors_chain``。

    等价 ``_default_code_map().get_ancestors_chain(code)``。
    """
    return _default_code_map().get_ancestors_chain(code)


def reload_default_code_map() -> CodeMap:
    """重置默认 LOINC 表（便于测试 / 重新加载）。"""
    global _DEFAULT_CODE_MAP
    _DEFAULT_CODE_MAP = None
    return _default_code_map()