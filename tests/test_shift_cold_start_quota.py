"""换班补能名单：老桩曝光纠偏、新液冷桩冷启动保底、双枪/常规配额硬切单元测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cranecharge.db_store import YardPowerLedger
from cranecharge.seed_loader import load_crn_baseline_seed
from cranecharge.yard_query.service import ChargeBayLexiconService
from cranecharge.charger_directory.contracts import ChargeBayCatalogItem
from cranecharge.charger_directory.service import ChargeBayCatalogService
from cranecharge.grid_load_guard.service import ChargeBayRestrictionService
from cranecharge.bay_recall.contracts import ChargeBayRecallHit, ChargeBayRecallResult
from cranecharge.bay_recall.corridor_recall import crn_execute_recall
from cranecharge.bay_recall.service import ChargeBayRecallService
from cranecharge.meter_schema_bridge.contracts import ChargeBayResolvedSignal
from cranecharge.meter_schema_bridge.service import ChargeBayTelemetryService
from cranecharge.charge_ranker.cold_start import (
    CRN_QUOTA_DUAL,
    CRN_QUOTA_REGULAR,
    crn_cold_start_candidates,
    crn_is_liquid_cooled,
    crn_matches_interface,
    crn_quota_class,
    crn_split_quotas,
)
from cranecharge.charge_ranker.service import ChargeBayRankerService
from cranecharge.charge_ranker.valley_rank import crn_select_entries


def _item(
    charger_id: str,
    *,
    zone: str = "B2箱区",
    tags: tuple = ("直流",),
    code: str = "RTG-B2-09",
    is_new: bool = False,
    base_score: float = 0.85,
    exp_pos: int = 5,
    power: float = 200.0,
) -> ChargeBayCatalogItem:
    return ChargeBayCatalogItem(
        charger_id=charger_id,
        charger_title=charger_id + "标题",
        yard_block=zone,
        charger_code=code,
        crn_tags=tags,
        power_kw=power,
        crn_base_score=base_score,
        charger_exp_pos=exp_pos,
        charger_is_new=is_new,
        crn_win_start="2026-01-01T00:00:00Z",
        crn_win_end="2027-06-01T00:00:00Z",
    )


def _signal(charger_id: str) -> ChargeBayResolvedSignal:
    return ChargeBayResolvedSignal(
        charger_id=charger_id,
        crn_canon_val=200.0,
        crn_obs_unit="kW",
        crn_zscore=0.0,
        crn_src_kind="catalog_fallback",
        crn_schema_ver="nominal",
        crn_fb_reason="CRN_CATALOG_NOMINAL_FALLBACK",
    )


def _hit(charger_id: str, rrf: float = 0.03) -> ChargeBayRecallHit:
    return ChargeBayRecallHit(
        charger_id=charger_id,
        crn_bm25=1.0,
        crn_sec_raw=0.5,
        crn_rrf=rrf,
        crn_ips=1.0,
        crn_matched=("直流",),
        crn_ch_note="n",
        crn_tier=0,
    )


class TestExposureDebias(unittest.TestCase):
    """老桩纠偏：不能光靠过去常排在前面就挤掉更匹配的老桩。"""

    def test_high_exposure_old_charger_does_not_outrank_better_match(self) -> None:
        high_exp = _item("A-HIGH-EXP", exp_pos=1, tags=("换班",), code="ZZ-01")
        better = _item(
            "B-LOW-EXP",
            exp_pos=8,
            tags=("电动RTG龙门吊直流快充桩", "换班", "直流"),
            code="RTG-B2-09",
        )
        qterms = ("电动rtg龙门吊直流快充桩", "轮胎吊快充位", "换班")
        res = crn_execute_recall([high_exp, better], qterms, "", False, "", 1.0, 1.0)
        order = [h.charger_id for h in res.crn_hits]
        self.assertEqual(order[0], "B-LOW-EXP")
        # IPS 仍记录用于审计，但 RRF 不再被曝光倾向乘性放大。
        self.assertTrue(all(h.crn_ips > 0.0 for h in res.crn_hits))

    def test_rrf_no_longer_scaled_by_ips(self) -> None:
        # 召回融合分只取决于双路秩次：构造标签/编码完全同构、仅 exp_pos 不同的两个桩，
        # 令其 BM25 并列、辅助通道并列，则 RRF 必须相等，不受曝光位置影响。
        a = _item("A", exp_pos=1, tags=("电动RTG龙门吊直流快充桩", "换班"), code="RTG-X1")
        b = _item("B", exp_pos=9, tags=("电动RTG龙门吊直流快充桩", "换班"), code="RTG-X2")
        qterms = ("电动rtg龙门吊直流快充桩", "换班")
        res = crn_execute_recall([a, b], qterms, "", False, "", 1.0, 1.0)
        rrfs = {h.charger_id: h.crn_rrf for h in res.crn_hits}
        # 同构文档两路秩次对称，RRF 相等；IPS 仍有差异但不回灌进 RRF。
        self.assertAlmostEqual(rrfs["A"], rrfs["B"], places=9)
        ips = {h.charger_id: h.crn_ips for h in res.crn_hits}
        self.assertNotEqual(ips["A"], ips["B"])


class TestColdStartEligibility(unittest.TestCase):
    """新液冷桩冷启动保底的准入与反例。"""

    def test_liquid_detection(self) -> None:
        self.assertTrue(crn_is_liquid_cooled(_item("L1", tags=("液冷", "直流"), code="RTG-B2-03L")))
        self.assertTrue(crn_is_liquid_cooled(_item("L2", tags=("水冷",), code="X-1L")))
        self.assertFalse(crn_is_liquid_cooled(_item("N1", tags=("直流",), code="RTG-B2-03")))

    def test_interface_family_match_without_literal_overlap(self) -> None:
        qterms = ("电动rtg龙门吊直流快充桩", "轮胎吊快充位", "换班")
        cold = _item("C1", tags=("液冷", "dc_fast"), code="LQD-X1L", is_new=True)
        self.assertTrue(crn_matches_interface(cold, qterms))
        aux = _item("C2", tags=("液冷", "岸电"), code="AUX-X5L", is_new=True)
        self.assertFalse(crn_matches_interface(aux, qterms))

    def test_only_new_liquid_zone_matching_missed_chargers_guaranteed(self) -> None:
        qterms = ("电动rtg龙门吊直流快充桩", "轮胎吊快充位", "换班")
        eligible = _item("OK", tags=("液冷", "dc_fast"), code="LQD-OKL", is_new=True)
        old = _item("OLD", tags=("液冷", "dc_fast"), code="LQD-OLDL", is_new=False)
        non_liquid = _item("DRY", tags=("dc_fast",), code="DRY-1", is_new=True)
        wrong_zone = _item("WZ", zone="C1箱区", tags=("液冷", "dc_fast"), code="LQD-WZL", is_new=True)
        already_recalled = _item("HIT", tags=("液冷", "dc_fast"), code="LQD-HITL", is_new=True)
        picked = crn_cold_start_candidates(
            qterms,
            [eligible, old, non_liquid, wrong_zone, already_recalled],
            "B2箱区",
            {"HIT"},
        )
        self.assertEqual([i.charger_id for i in picked], ["OK"])

    def test_zone_filter_optional(self) -> None:
        qterms = ("电动rtg龙门吊直流快充桩", "换班")
        a = _item("ZA", zone="A3箱区", tags=("液冷", "dc_fast"), code="LQD-ZAL", is_new=True)
        picked = crn_cold_start_candidates(qterms, [a], "", set())
        self.assertEqual([i.charger_id for i in picked], ["ZA"])


class TestQuotaAllocation(unittest.TestCase):
    """双枪/常规独立配额：超出不签、凑不满留空、不跨类借名额。"""

    def _run(self, items, limit):
        imap = {it.charger_id: it for it in items}
        smap = {it.charger_id: _signal(it.charger_id) for it in items}
        hits = [_hit(it.charger_id) for it in items]
        return crn_select_entries(hits, imap, smap, limit, ("直流",), items, "B2箱区")

    def test_quota_split_halves_limit(self) -> None:
        self.assertEqual(crn_split_quotas(5), {CRN_QUOTA_DUAL: 2, CRN_QUOTA_REGULAR: 3})
        self.assertEqual(crn_split_quotas(4), {CRN_QUOTA_DUAL: 2, CRN_QUOTA_REGULAR: 2})
        self.assertEqual(crn_split_quotas(1), {CRN_QUOTA_DUAL: 0, CRN_QUOTA_REGULAR: 1})

    def test_quota_class_by_dual_gun_tag(self) -> None:
        self.assertEqual(crn_quota_class(_item("D", tags=("双枪", "直流"))), CRN_QUOTA_DUAL)
        self.assertEqual(crn_quota_class(_item("R", tags=("直流",))), CRN_QUOTA_REGULAR)

    def test_over_quota_chargers_not_signed(self) -> None:
        items = [_item("D%d" % k, tags=("双枪", "直流")) for k in range(4)]
        items += [_item("R%d" % k, tags=("直流",)) for k in range(4)]
        entries, alloc, slots, _ = self._run(items, 4)
        self.assertEqual(len([e for e in entries if e.crn_quota_class == CRN_QUOTA_DUAL]), 2)
        self.assertEqual(len([e for e in entries if e.crn_quota_class == CRN_QUOTA_REGULAR]), 2)
        self.assertEqual(alloc, {CRN_QUOTA_DUAL: 2, CRN_QUOTA_REGULAR: 2})
        self.assertTrue(all(s.crn_signed <= s.crn_capacity for s in slots))

    def test_unfilled_quota_left_empty_not_borrowed(self) -> None:
        items = [_item("D%d" % k, tags=("双枪", "直流")) for k in range(4)]
        entries, alloc, slots, _ = self._run(items, 4)
        # 常规类无候选：留空 2 个名额，双枪多出的候选不得借位签入。
        self.assertEqual(len(entries), 2)
        self.assertEqual(alloc, {CRN_QUOTA_DUAL: 2, CRN_QUOTA_REGULAR: 0})
        slot_map = {s.crn_class: s.serialize_crn_slot() for s in slots}
        self.assertEqual(slot_map[CRN_QUOTA_REGULAR]["left_empty"], 2)
        self.assertEqual(slot_map[CRN_QUOTA_DUAL]["left_empty"], 0)

    def test_no_duplicate_ids_in_signed_list(self) -> None:
        items = [_item("D%d" % k, tags=("双枪", "直流")) for k in range(3)]
        items += [_item("R%d" % k, tags=("直流",)) for k in range(3)]
        entries, _, _, _ = self._run(items, 6)
        ids = [e.charger_id for e in entries]
        self.assertEqual(len(ids), len(set(ids)))


class TestNewChargerOrderingAndColdStart(unittest.TestCase):
    """名额紧时新桩排前；冷启动候选标记与排序位置。"""

    def test_new_chargers_ranked_ahead_within_signed_list(self) -> None:
        new_reg = _item("NEW-R", tags=("直流",), is_new=True, base_score=0.8)
        old_reg = _item("OLD-R", tags=("直流",), is_new=False, base_score=0.95)
        items = [new_reg, old_reg]
        imap = {it.charger_id: it for it in items}
        smap = {it.charger_id: _signal(it.charger_id) for it in items}
        hits = [_hit("NEW-R"), _hit("OLD-R")]
        entries, _, _, cold = crn_select_entries(hits, imap, smap, 4, ("直流",), items, "B2箱区")
        self.assertEqual(cold, ())
        self.assertEqual([e.charger_id for e in entries][0], "NEW-R")
        self.assertEqual(entries[0].crn_dec_reason, "CRN_NEW_PRIORITIZED")
        # 老桩仍在名单内，可一眼找到。
        self.assertIn("OLD-R", [e.charger_id for e in entries])

    def test_cold_start_charger_flagged_and_signed(self) -> None:
        missed = _item("COLD", tags=("液冷", "dc_fast"), code="LQD-COLDL", is_new=True)
        recalled = _item("OLD", tags=("直流",), is_new=False)
        items = [missed, recalled]
        imap = {it.charger_id: it for it in items}
        smap = {it.charger_id: _signal(it.charger_id) for it in items}
        qterms = ("电动rtg龙门吊直流快充桩", "轮胎吊快充位", "换班")
        # 常规召回只命中老桩，新液冷桩漏召回。
        entries, _, _, cold_ids = crn_select_entries(
            [_hit("OLD")], imap, smap, 4, qterms, items, "B2箱区"
        )
        self.assertEqual(cold_ids, ("COLD",))
        cold_entry = next(e for e in entries if e.charger_id == "COLD")
        self.assertTrue(cold_entry.crn_cold_start)
        self.assertTrue(cold_entry.crn_is_new)
        self.assertEqual(cold_entry.crn_dec_reason, "CRN_COLD_START_GUARANTEED")
        # 新桩（含冷启动）整体排前。
        self.assertEqual(entries[0].charger_id, "COLD")

    def test_probabilities_normalized_over_signed_entries(self) -> None:
        items = [_item("D0", tags=("双枪", "直流")), _item("R0", tags=("直流",))]
        imap = {it.charger_id: it for it in items}
        smap = {it.charger_id: _signal(it.charger_id) for it in items}
        hits = [_hit(it.charger_id) for it in items]
        entries, _, _, _ = crn_select_entries(hits, imap, smap, 4, ("直流",), items, "B2箱区")
        self.assertAlmostEqual(sum(e.crn_prob for e in entries), 1.0, places=6)


class TestRankerServiceIntegration(unittest.TestCase):
    """通过 ranker service 与基线库验证端到端冷启动与零命中兜底。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = YardPowerLedger(Path(self._tmp.name) / "cranecharge.sqlite3")
        load_crn_baseline_seed(self.store.connection)
        self.lex = ChargeBayLexiconService(self.store.connection)
        self.cat = ChargeBayCatalogService(self.store.connection)
        self.rest = ChargeBayRestrictionService(self.store.connection)
        self.recall = ChargeBayRecallService()
        self.tel = ChargeBayTelemetryService(self.store.connection)
        self.svc = ChargeBayRankerService(self.store.connection)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _rank(self, query="轮胎吊快充位 换班", zone="B2箱区", limit=5):
        items = self.cat.list_crn_items()
        parsed = self.lex.parse_crn_request(query, "2026-12-02T10:00:00Z")
        vis = self.rest.evaluate_crn_items(items, "2026-12-02T10:00:00Z", None)
        rec = self.recall.retrieve_crn_candidates(parsed, items, vis, zone)
        bundle = self.tel.resolve_crn_bundle(items, "2026-12-02T10:00:00Z")
        plan = self.svc.rank_crn_candidates(
            rec, items, bundle, limit, "subj-01", "layer_primary",
            "2026-12-02T10:00:00Z", crn_parsed=parsed, crn_vis=vis, crn_tzone=zone,
        )
        return plan, rec

    def test_baseline_plan_carries_quota_slots(self) -> None:
        plan, _ = self._rank()
        data = plan.serialize_crn_plan()
        self.assertIn("quota_slots", data)
        self.assertIn("cold_start_ids", data)
        classes = {s.crn_class for s in plan.crn_quota_slots}
        self.assertEqual(classes, {CRN_QUOTA_DUAL, CRN_QUOTA_REGULAR})

    def test_zero_recall_without_cold_start_returns_empty_plan(self) -> None:
        plan, _ = self._rank(query="空港加油车航空煤油栓", zone="")
        self.assertEqual(len(plan.crn_entries), 0)
        self.assertEqual(plan.crn_outcome_code, "CRN_ZERO_RELEVANT_HITS")

    def test_cold_start_fallback_outcome_when_only_guaranteed(self) -> None:
        # 直接构造一个零命中召回 + 可见目录里存在符合箱区/接口的新液冷桩。
        items = self.cat.list_crn_items()
        cold_item = _item(
            "CRN-COLD-1", zone="B2箱区", tags=("液冷", "dc_fast"),
            code="LQD-COLD1L", is_new=True,
        )
        items = list(items) + [cold_item]
        parsed = self.lex.parse_crn_request("轮胎吊快充位 换班", "2026-12-02T10:00:00Z")
        vis = self.rest.evaluate_crn_items(items, "2026-12-02T10:00:00Z", None)
        empty_rec = ChargeBayRecallResult(crn_status="CRN_ZERO_RELEVANT_HITS", crn_tier_used=0)
        bundle = self.tel.resolve_crn_bundle(items, "2026-12-02T10:00:00Z")
        plan = self.svc.rank_crn_candidates(
            empty_rec, items, bundle, 5, "subj-01", "layer_primary",
            "2026-12-02T10:00:00Z", crn_parsed=parsed, crn_vis=vis, crn_tzone="B2箱区",
        )
        self.assertEqual(plan.crn_outcome_code, "CRN_COLD_START_FALLBACK")
        self.assertEqual(plan.crn_cold_start_ids, ("CRN-COLD-1",))
        self.assertTrue(plan.crn_entries[0].crn_cold_start)


if __name__ == "__main__":
    unittest.main()
