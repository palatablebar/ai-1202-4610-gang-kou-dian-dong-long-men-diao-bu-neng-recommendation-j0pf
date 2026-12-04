from dataclasses import dataclass, field
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class ChargeBayRankedEntry:
    charger_id: str
    charger_title: str
    yard_block: str
    crn_score: float
    crn_prob: float
    crn_sig_val: float
    crn_sig_src: str
    crn_fb_reason: str
    crn_dec_reason: str
    crn_ood: bool = False
    crn_exp_arm: str = ""
    crn_quote: str = ""
    crn_qstart: int = -1
    crn_qend: int = -1
    crn_members: Tuple[str, ...] = field(default_factory=tuple)
    crn_is_new: bool = False
    crn_cold_start: bool = False
    crn_quota_class: str = "regular"

    def serialize_crn_entry(self) -> Dict[str, Any]:
        crn_out: Dict[str, Any] = {
            "charger_id": self.charger_id,
            "title": self.charger_title,
            "yard_block": self.yard_block,
            "final_score": round(self.crn_score, 6),
            "calibrated_prob": round(self.crn_prob, 6),
            "signal": {
                "value": round(self.crn_sig_val, 6),
                "unit": "kW",
                "source": self.crn_sig_src,
                "fallback_reason": self.crn_fb_reason,
            },
            "decision_reason": self.crn_dec_reason,
            "ood_rejected": self.crn_ood,
            "is_new": self.crn_is_new,
            "cold_start": self.crn_cold_start,
            "quota_class": self.crn_quota_class,
        }
        if self.crn_exp_arm:
            crn_out["assigned_arm"] = self.crn_exp_arm
        if self.crn_quote:
            crn_out["citation"] = {
                "quote": self.crn_quote,
                "start": self.crn_qstart,
                "end": self.crn_qend,
            }
        if self.crn_members:
            crn_out["cluster_members"] = list(self.crn_members)
        return crn_out


@dataclass(frozen=True)
class ChargeBayQuotaSlot:
    """单个配额类别的名额台账：名额上限、实际签入数与留空数（超出上限的候选不签入回执）。"""

    crn_class: str
    crn_capacity: int
    crn_signed: int

    def serialize_crn_slot(self) -> Dict[str, Any]:
        return {
            "quota_class": self.crn_class,
            "capacity": self.crn_capacity,
            "signed": self.crn_signed,
            "left_empty": max(0, self.crn_capacity - self.crn_signed),
        }


@dataclass(frozen=True)
class ChargeBayRankingPlan:
    crn_outcome_code: str
    crn_entries: Tuple[ChargeBayRankedEntry, ...] = field(default_factory=tuple)
    crn_quotas: Dict[str, int] = field(default_factory=dict)
    crn_exp_arm: str = ""
    crn_tripped: bool = False
    crn_trip_msg: str = ""
    crn_answer: str = ""
    crn_quota_slots: Tuple[ChargeBayQuotaSlot, ...] = field(default_factory=tuple)
    crn_cold_start_ids: Tuple[str, ...] = field(default_factory=tuple)

    def serialize_crn_plan(self) -> Dict[str, Any]:
        return {
            "outcome_code": self.crn_outcome_code,
            "charger_options": [e.serialize_crn_entry() for e in self.crn_entries],
            "quota_allocation": dict(self.crn_quotas),
            "quota_slots": [s.serialize_crn_slot() for s in self.crn_quota_slots],
            "cold_start_ids": list(self.crn_cold_start_ids),
            "experiment_arm": self.crn_exp_arm,
            "breaker_tripped": self.crn_tripped,
            "breaker_reason": self.crn_trip_msg,
            "grounded_answer": self.crn_answer,
        }
