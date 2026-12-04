"""新液冷桩冷启动保底与双枪/常规配额切分。

业务规则（换班补能名单）：
- 目录里同时满足「箱区」与「接口」要求的新液冷桩，即使常规召回（BM25/RRF）漏掉，
  冷启动也要给保底名额；
- 双枪桩与常规桩各占独立配额，超出同类配额的桩不签入回执，凑不满则留空；
- 名额紧时新桩排前以便有人试，老桩保留在各自配额区内方便熟手点名查找。
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Set, Tuple

from cranecharge.charger_directory.contracts import ChargeBayCatalogItem

CRN_QUOTA_DUAL = "dual_gun"
CRN_QUOTA_REGULAR = "regular"
CRN_QUOTA_CLASSES: Tuple[str, str] = (CRN_QUOTA_DUAL, CRN_QUOTA_REGULAR)

_CRN_DUAL_GUN_TAG = "双枪"
_CRN_LIQUID_TAGS: Tuple[str, ...] = ("液冷", "液冷桩", "水冷")
_CRN_LIQUID_CODE_RE = re.compile(r"^[a-z0-9]+-[a-z0-9-]*[0-9]l$")
CRN_COLD_START_TIER = 2

# 接口族归一化：查询术语与桩位标签/编码分别映射到同一接口族后再判定「接口要求」，
# 避免新液冷桩因措辞与查询词不同（无字面重合）而错过冷启动保底。
_CRN_INTERFACE_FAMILIES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (
        "dc_fast",
        (
            "直流",
            "快充",
            "dc_fast",
            "dc",
            "rtg",
            "电动rtg龙门吊直流快充桩",
            "轮胎吊快充位",
            "lqd",
        ),
    ),
    (
        "dual_valley",
        (
            "双枪",
            "谷段错峰双枪补能位",
            "谷电换班桩",
            "vly",
        ),
    ),
    (
        "aux_socket",
        (
            "岸电",
            "插座",
            "辅助",
            "低功率",
        ),
    ),
)


def _crn_interface_families(crn_terms: Sequence[str]) -> Set[str]:
    crn_families: Set[str] = set()
    for crn_family, crn_keys in _CRN_INTERFACE_FAMILIES:
        for crn_key in crn_keys:
            for crn_term in crn_terms:
                crn_t = str(crn_term).strip().lower()
                if crn_t and (crn_t == crn_key or crn_key in crn_t or crn_t in crn_key):
                    crn_families.add(crn_family)
                    break
    return crn_families


def crn_quota_class(charger_unit: ChargeBayCatalogItem) -> str:
    """按标签判定配额类别：带「双枪」标签进入双枪配额，其余进入常规配额。"""
    if _CRN_DUAL_GUN_TAG in charger_unit.crn_tags:
        return CRN_QUOTA_DUAL
    return CRN_QUOTA_REGULAR


def crn_is_liquid_cooled(charger_unit: ChargeBayCatalogItem) -> bool:
    """液冷识别：标签命中液冷/水冷，或标题含液冷、规格编码为液冷后缀（如 RTG-B2-03L）。"""
    if any(tag in charger_unit.crn_tags for tag in _CRN_LIQUID_TAGS):
        return True
    if "液冷" in charger_unit.charger_title:
        return True
    return bool(_CRN_LIQUID_CODE_RE.match(charger_unit.charger_code.strip().lower()))


def _crn_item_interface_terms(charger_unit: ChargeBayCatalogItem) -> List[str]:
    crn_terms: List[str] = []
    for crn_tag in charger_unit.crn_tags:
        crn_tag = crn_tag.strip().lower()
        if crn_tag:
            crn_terms.append(crn_tag)
    crn_code = charger_unit.charger_code.strip().lower()
    if crn_code:
        crn_terms.append(crn_code)
    return crn_terms


def crn_matches_interface(charger_unit: ChargeBayCatalogItem, crn_qterms: Sequence[str]) -> bool:
    """接口要求：查询与桩位在同一接口族（标签或规格编码归一化后）即视为接口匹配。

    优先走接口族归一化（覆盖措辞不同但接口相同的新液冷桩）；
    归一化未覆盖时退回标签/编码与查询词的字面包含匹配。
    """
    crn_q_families = _crn_interface_families(crn_qterms)
    if crn_q_families:
        crn_item_families = _crn_interface_families(_crn_item_interface_terms(charger_unit))
        if crn_q_families & crn_item_families:
            return True
    crn_item_terms = _crn_item_interface_terms(charger_unit)
    if not crn_item_terms:
        return False
    for crn_qt in crn_qterms:
        crn_q = str(crn_qt).strip().lower()
        if not crn_q:
            continue
        for crn_it in crn_item_terms:
            if crn_q == crn_it or crn_q in crn_it or crn_it in crn_q:
                return True
    return False


def crn_split_quotas(crn_limit: int) -> Dict[str, int]:
    """双枪/常规各占一半名额（奇数名额时常规类多一个），两类配额相互独立、不互借。"""
    crn_total = max(0, int(crn_limit))
    crn_dual = crn_total // 2
    return {
        CRN_QUOTA_DUAL: crn_dual,
        CRN_QUOTA_REGULAR: crn_total - crn_dual,
    }


def crn_cold_start_candidates(
    crn_qterms: Sequence[str],
    crn_visible_items: Sequence[ChargeBayCatalogItem],
    crn_tzone: str,
    crn_recalled_ids: Set[str],
) -> List[ChargeBayCatalogItem]:
    """挑出常规召回漏掉、但满足箱区与接口要求的新液冷桩，作为冷启动保底候选。

    仅在排序层补位，不改变 M4 常规召回轨迹；入选条件全部满足：
    1. 目录标记为新桩 ``charger_is_new``；
    2. 液冷桩（标签/编码识别）；
    3. 箱区匹配（未指定箱区时不限制）；
    4. 接口（标签/规格编码）与查询术语匹配；
    5. 不在常规召回命中集合内（漏召回）。
    """
    crn_out: List[ChargeBayCatalogItem] = []
    for charger_unit in crn_visible_items:
        if not charger_unit.charger_is_new:
            continue
        if not crn_is_liquid_cooled(charger_unit):
            continue
        if crn_tzone and charger_unit.yard_block != crn_tzone:
            continue
        if charger_unit.charger_id in crn_recalled_ids:
            continue
        if not crn_matches_interface(charger_unit, crn_qterms):
            continue
        crn_out.append(charger_unit)
    crn_out.sort(key=lambda it: (it.yard_block, it.charger_id))
    return crn_out
