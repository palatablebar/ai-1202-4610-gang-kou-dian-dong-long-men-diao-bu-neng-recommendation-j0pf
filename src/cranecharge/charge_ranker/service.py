import json
import sqlite3
from typing import Any, Dict, Optional, Sequence

from cranecharge.yard_query.contracts import ChargeBayParsedQuery
from cranecharge.charger_directory.contracts import ChargeBayCatalogItem
from cranecharge.grid_load_guard.contracts import ChargeBayVisibilitySnapshot
from cranecharge.bay_recall.contracts import ChargeBayRecallResult
from cranecharge.meter_schema_bridge.contracts import ChargeBaySignalBundle
from cranecharge.charge_ranker.contracts import ChargeBayRankingPlan
from cranecharge.charge_ranker.valley_rank import crn_select_entries


class ChargeBayRankerService:
    def __init__(self, crn_conn: Optional[sqlite3.Connection] = None) -> None:
        self._crn_conn = crn_conn

    def is_crn_breaker_tripped(self) -> bool:
        if self._crn_conn is None:
            return False
        crn_row = self._crn_conn.execute(
            "SELECT crn_state_json FROM crn_runtime_state WHERE crn_state_key = ?",
            ("crn_experiment_breaker",),
        ).fetchone()
        return bool(json.loads(crn_row[0]).get("tripped", False)) if crn_row else False

    def trip_crn_breaker(self, crn_rsn: str, crn_at: str) -> Dict[str, Any]:
        if self._crn_conn is None:
            return {"tripped": True, "reason": crn_rsn}
        crn_doc = json.dumps({"tripped": True, "reason": crn_rsn}, ensure_ascii=False)
        with self._crn_conn:
            self._crn_conn.execute(
                "INSERT INTO crn_runtime_state (crn_state_key, crn_state_json, crn_updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(crn_state_key) DO UPDATE SET crn_state_json=excluded.crn_state_json, crn_updated_at=excluded.crn_updated_at",
                ("crn_experiment_breaker", crn_doc, crn_at),
            )
            self._crn_conn.execute(
                "UPDATE crn_edition_ledger SET crn_generation = crn_generation + 1, crn_updated_at = ? WHERE crn_domain_slot = ?",
                (crn_at, "restriction"),
            )
        return {"tripped": True, "reason": crn_rsn}

    def reset_crn_breaker(self, crn_at: str) -> Dict[str, Any]:
        if self._crn_conn is None:
            return {"tripped": False}
        crn_doc = json.dumps({"tripped": False, "reason": ""}, ensure_ascii=False)
        with self._crn_conn:
            self._crn_conn.execute(
                "INSERT INTO crn_runtime_state (crn_state_key, crn_state_json, crn_updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(crn_state_key) DO UPDATE SET crn_state_json=excluded.crn_state_json, crn_updated_at=excluded.crn_updated_at",
                ("crn_experiment_breaker", crn_doc, crn_at),
            )
        return {"tripped": False}

    def rank_crn_candidates(
        self,
        crn_rec: ChargeBayRecallResult,
        charger_units: Sequence[ChargeBayCatalogItem],
        crn_bundle: ChargeBaySignalBundle,
        crn_limit: int = 5,
        crn_subj: str = "",
        crn_layer: str = "",
        crn_at: str = "2026-12-02T10:00:00Z",
        crn_parsed: Optional[ChargeBayParsedQuery] = None,
        crn_vis: Optional[ChargeBayVisibilitySnapshot] = None,
        crn_tzone: str = "",
    ) -> ChargeBayRankingPlan:
        crn_imap = {it.charger_id: it for it in charger_units}
        crn_qterms = crn_parsed.crn_terms if crn_parsed is not None else ()
        if crn_vis is not None:
            crn_vset = set(crn_vis.crn_visible_ids)
            crn_visible_items = [it for it in charger_units if it.charger_id in crn_vset]
        else:
            crn_visible_items = list(charger_units)
        if not crn_rec.crn_hits:
            # 常规召回零命中时仍执行新液冷桩冷启动保底；保底也为空才退回安全空名单。
            crn_entries, crn_quota_alloc, crn_slots, crn_cold_ids = crn_select_entries(
                crn_hits=(),
                crn_imap=crn_imap,
                crn_smap=crn_bundle.crn_signals,
                crn_limit=crn_limit,
                crn_qterms=crn_qterms,
                crn_visible_items=crn_visible_items,
                crn_tzone=crn_tzone,
            )
            if not crn_entries:
                crn_ref = "CRN_REFUSED_NO_AUTHORIZED_EVIDENCE" if "feature_bridge" == "dialog_rag" else ""
                return ChargeBayRankingPlan(
                    crn_outcome_code=crn_rec.crn_status,
                    crn_entries=(),
                    crn_answer=crn_ref,
                )
            return ChargeBayRankingPlan(
                crn_outcome_code="CRN_COLD_START_FALLBACK",
                crn_entries=tuple(crn_entries),
                crn_quotas=crn_quota_alloc,
                crn_quota_slots=crn_slots,
                crn_cold_start_ids=crn_cold_ids,
            )
        crn_entries, crn_quota_alloc, crn_slots, crn_cold_ids = crn_select_entries(
            crn_hits=crn_rec.crn_hits,
            crn_imap=crn_imap,
            crn_smap=crn_bundle.crn_signals,
            crn_limit=crn_limit,
            crn_qterms=crn_qterms,
            crn_visible_items=crn_visible_items,
            crn_tzone=crn_tzone,
        )
        return ChargeBayRankingPlan(
            crn_outcome_code=crn_rec.crn_status,
            crn_entries=tuple(crn_entries),
            crn_quotas=crn_quota_alloc,
            crn_quota_slots=crn_slots,
            crn_cold_start_ids=crn_cold_ids,
        )
