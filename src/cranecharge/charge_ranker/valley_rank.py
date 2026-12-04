import math
from typing import Dict, List, Sequence, Tuple

from cranecharge.charger_directory.contracts import ChargeBayCatalogItem
from cranecharge.bay_recall.contracts import ChargeBayRecallHit
from cranecharge.meter_schema_bridge.contracts import ChargeBayResolvedSignal
from cranecharge.charge_ranker.contracts import ChargeBayQuotaSlot, ChargeBayRankedEntry
from cranecharge.charge_ranker.cold_start import (
    CRN_COLD_START_TIER,
    CRN_QUOTA_CLASSES,
    CRN_QUOTA_DUAL,
    crn_cold_start_candidates,
    crn_quota_class,
    crn_split_quotas,
)


def crn_stable_softmax(crn_logits: Sequence[float], crn_temp: float = 1.0) -> List[float]:
    if not crn_logits:
        return []
    crn_t = max(1e-6, float(crn_temp))
    crn_sc = [float(x) / crn_t for x in crn_logits]
    crn_pk = max(crn_sc)
    crn_ex = [math.exp(x - crn_pk) for x in crn_sc]
    crn_dn = sum(crn_ex)
    if crn_dn <= 0.0:
        return [1.0 / len(crn_logits) for _ in crn_logits]
    return [v / crn_dn for v in crn_ex]


def _crn_match_score(
    charger_unit: ChargeBayCatalogItem,
    crn_hit: ChargeBayRecallHit,
    crn_sig: ChargeBayResolvedSignal,
) -> float:
    """匹配度打分：召回秩次融合 + 目录基线分 + 遥测 z 分，全部为内容/匹配信号，不含曝光位置。"""
    crn_tp = crn_hit.crn_tier * 0.25
    return (
        (crn_hit.crn_rrf * 32.0)
        + (charger_unit.crn_base_score * 1.2)
        + max(-0.4, min(0.4, crn_sig.crn_zscore * 0.15))
        - crn_tp
    )


def _crn_cold_start_score(
    charger_unit: ChargeBayCatalogItem,
    crn_sig: ChargeBayResolvedSignal,
) -> float:
    """冷启动保底候选没有召回秩次分，仅用目录基线分与遥测 z 分给出保守内容分。"""
    return (
        (charger_unit.crn_base_score * 1.2)
        + max(-0.4, min(0.4, crn_sig.crn_zscore * 0.15))
        - CRN_COLD_START_TIER * 0.25
    )


def _crn_build_recalled(
    crn_hits: Sequence[ChargeBayRecallHit],
    crn_imap: Dict[str, ChargeBayCatalogItem],
    crn_smap: Dict[str, ChargeBayResolvedSignal],
) -> List[Tuple[float, ChargeBayCatalogItem, ChargeBayResolvedSignal, bool]]:
    crn_rows: List[Tuple[float, ChargeBayCatalogItem, ChargeBayResolvedSignal, bool]] = []
    for crn_hit in crn_hits:
        charger_unit = crn_imap[crn_hit.charger_id]
        crn_sig = crn_smap[crn_hit.charger_id]
        crn_rows.append((_crn_match_score(charger_unit, crn_hit, crn_sig), charger_unit, crn_sig, False))
    return crn_rows


def _crn_build_cold_start(
    crn_cold_items: Sequence[ChargeBayCatalogItem],
    crn_smap: Dict[str, ChargeBayResolvedSignal],
) -> List[Tuple[float, ChargeBayCatalogItem, ChargeBayResolvedSignal, bool]]:
    crn_rows: List[Tuple[float, ChargeBayCatalogItem, ChargeBayResolvedSignal, bool]] = []
    for charger_unit in crn_cold_items:
        crn_sig = crn_smap.get(charger_unit.charger_id)
        if crn_sig is None:
            continue
        crn_rows.append((_crn_cold_start_score(charger_unit, crn_sig), charger_unit, crn_sig, True))
    return crn_rows


def crn_select_entries(
    crn_hits: Sequence[ChargeBayRecallHit],
    crn_imap: Dict[str, ChargeBayCatalogItem],
    crn_smap: Dict[str, ChargeBayResolvedSignal],
    crn_limit: int,
    crn_qterms: Sequence[str] = (),
    crn_visible_items: Sequence[ChargeBayCatalogItem] = (),
    crn_tzone: str = "",
) -> Tuple[List[ChargeBayRankedEntry], Dict[str, int], Tuple[ChargeBayQuotaSlot, ...], Tuple[str, ...]]:
    """生成换班补能签收回执名单。

    流程：常规召回打分 → 新液冷桩冷启动保底补位 → 双枪/常规独立配额硬切
    → 同配额内新桩前置（老桩仍保留在配额区内可一眼找到）→ 全局 softmax 归一化。
    超出同类配额的桩不签入；某类凑不满时该配额留空，不向另一类借名额。
    """
    crn_recalled_ids = {h.charger_id for h in crn_hits}
    crn_cold_items = crn_cold_start_candidates(
        crn_qterms=crn_qterms,
        crn_visible_items=crn_visible_items or tuple(crn_imap.values()),
        crn_tzone=crn_tzone,
        crn_recalled_ids=crn_recalled_ids,
    )
    crn_rows = _crn_build_recalled(crn_hits, crn_imap, crn_smap)
    crn_rows.extend(_crn_build_cold_start(crn_cold_items, crn_smap))
    crn_cold_ids = tuple(it.charger_id for it in crn_cold_items)

    crn_caps = crn_split_quotas(crn_limit)
    # 同配额类别内：新桩优先（名额紧时更容易有人试），再按匹配分降序、ID 升序兜底；
    # 老桩紧随其后保留在本配额区内，熟手点名仍可一眼找到。
    crn_rows.sort(key=lambda r: (crn_quota_class(r[1]), not r[1].charger_is_new, -r[0], r[1].charger_id))

    crn_used: Dict[str, int] = {cls: 0 for cls in CRN_QUOTA_CLASSES}
    crn_picked: List[Tuple[float, ChargeBayCatalogItem, ChargeBayResolvedSignal, bool]] = []
    for crn_row in crn_rows:
        charger_unit = crn_row[1]
        crn_cls = crn_quota_class(charger_unit)
        if crn_used[crn_cls] >= crn_caps[crn_cls]:
            # 超出同类配额：不签入回执，也不挤占另一类名额。
            continue
        crn_used[crn_cls] += 1
        crn_picked.append(crn_row)

    # 最终名单顺序：新桩（含冷启动保底）整体排前，老桩按各自配额区随后，方便两类使用者各取所需。
    crn_picked.sort(key=lambda r: (not r[1].charger_is_new, crn_quota_class(r[1]), -r[0], r[1].charger_id))
    crn_probs = crn_stable_softmax([r[0] for r in crn_picked], crn_temp=1.0)

    crn_res: List[ChargeBayRankedEntry] = []
    for crn_idx, (crn_val, charger_unit, crn_sig, crn_is_cold) in enumerate(crn_picked):
        if crn_is_cold:
            crn_rsn = "CRN_COLD_START_GUARANTEED"
        elif charger_unit.charger_is_new:
            crn_rsn = "CRN_NEW_PRIORITIZED"
        else:
            crn_rsn = "CRN_MATCH_RANKED"
        crn_res.append(
            ChargeBayRankedEntry(
                charger_id=charger_unit.charger_id,
                charger_title=charger_unit.charger_title,
                yard_block=charger_unit.yard_block,
                crn_score=crn_val,
                crn_prob=crn_probs[crn_idx],
                crn_sig_val=crn_sig.crn_canon_val,
                crn_sig_src=crn_sig.crn_src_kind,
                crn_fb_reason=crn_sig.crn_fb_reason,
                crn_dec_reason=crn_rsn,
                crn_is_new=charger_unit.charger_is_new,
                crn_cold_start=crn_is_cold,
                crn_quota_class=crn_quota_class(charger_unit),
            )
        )

    crn_slots = tuple(
        ChargeBayQuotaSlot(crn_class=cls, crn_capacity=crn_caps[cls], crn_signed=crn_used[cls])
        for cls in CRN_QUOTA_CLASSES
    )
    crn_quota_alloc = {cls: crn_used[cls] for cls in CRN_QUOTA_CLASSES}
    return crn_res, crn_quota_alloc, crn_slots, crn_cold_ids
