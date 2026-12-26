from __future__ import annotations

import re

from app.schemas.domain import ConstraintViolation, EvidenceItem, StructuredItinerary


def _normalize_entity(name: str) -> str:
    cleaned = re.sub(r"（.*?）|\(.*?\)|风景名胜区|风景区|景区|博物院|博物馆|公园|历史文化街区|历史街区", "", name)
    return cleaned.strip().lower()


def validate_grounding_and_citations(
    itinerary: StructuredItinerary,
    evidences: dict[str, EvidenceItem],
) -> tuple[float, float, list[ConstraintViolation]]:
    """Verify every scheduled POI and ticket price traces back to retrieved tool or RAG evidence."""
    violations: list[ConstraintViolation] = []
    total_stops = 0
    grounded_stops = 0
    valid_citations = 0
    total_citation_refs = 0

    all_evidence_text = "\n".join(
        f"{ev.title} {ev.snippet} {ev.structured_data}" for ev in evidences.values()
    ).lower()
    normalized_corpus = _normalize_entity(all_evidence_text)

    for leg in itinerary.intercity_legs:
        if leg.evidence_id:
            total_citation_refs += 1
            if leg.evidence_id in evidences:
                valid_citations += 1
            else:
                violations.append(
                    ConstraintViolation(
                        code="MISSING_EVIDENCE",
                        severity="warning",
                        message=f"城际交通 {leg.train_or_flight_no} 引用了不存在的证据编号 {leg.evidence_id}",
                        expected="已注册的 TICKET 证据 ID",
                        actual=leg.evidence_id,
                        suggested_fix="绑定有效的 intercity_ticket_query 证据编号。",
                    )
                )

    for day in itinerary.daily_plans:
        for stop in day.stops:
            total_stops += 1
            if not stop.evidence_ids:
                violations.append(
                    ConstraintViolation(
                        code="UNGROUNDED_POI",
                        severity="hard",
                        day_index=day.day_index,
                        poi_name=stop.poi_name,
                        message=f"景点「{stop.poi_name}」未绑定任何工具或知识库证据编号",
                        expected="至少绑定 1 条 POI-xx 或 DOC-xx 编号",
                        actual="[]",
                        suggested_fix=f"从检索证据集中选择已核实景点替换「{stop.poi_name}」。",
                    )
                )
                continue

            valid_stop_evs: list[EvidenceItem] = []
            for eid in stop.evidence_ids:
                total_citation_refs += 1
                if eid in evidences:
                    valid_citations += 1
                    valid_stop_evs.append(evidences[eid])
                else:
                    violations.append(
                        ConstraintViolation(
                            code="MISSING_EVIDENCE",
                            severity="hard",
                            day_index=day.day_index,
                            poi_name=stop.poi_name,
                            message=f"景点「{stop.poi_name}」引用了无效证据 ID: {eid}",
                            expected="有效的 POI-xx / DOC-xx 编号",
                            actual=eid,
                            suggested_fix="修正引用编号或从有效证据池重选景点。",
                        )
                    )

            if not valid_stop_evs:
                continue

            raw_lower = stop.poi_name.strip().lower()
            core_name = _normalize_entity(stop.poi_name)
            matched_poi_ev = next(
                (
                    ev
                    for ev in valid_stop_evs
                    if ev.source_type == "amap_poi"
                    and (
                        raw_lower == ev.title.strip().lower()
                        or (core_name and core_name in _normalize_entity(ev.title))
                        or (_normalize_entity(ev.title) and _normalize_entity(ev.title) in core_name)
                    )
                ),
                None,
            )

            if matched_poi_ev is None and raw_lower not in all_evidence_text and (not core_name or core_name not in normalized_corpus):
                violations.append(
                    ConstraintViolation(
                        code="UNGROUNDED_POI",
                        severity="hard",
                        day_index=day.day_index,
                        poi_name=stop.poi_name,
                        message=f"未检索核实的 POI：「{stop.poi_name}」未出现在任何工具结果或攻略知识库中",
                        expected="证据库中真实存在的 POI",
                        actual=stop.poi_name,
                        suggested_fix=f"移除「{stop.poi_name}」，改用高德 POI 工具核实过的景点。",
                    )
                )
                continue

            grounded_stops += 1

            if matched_poi_ev and "ticket_cost_cny" in matched_poi_ev.structured_data:
                ev_price = float(matched_poi_ev.structured_data["ticket_cost_cny"])
                if abs(stop.ticket_cost_cny - ev_price) > 5.0:
                    violations.append(
                        ConstraintViolation(
                            code="PRICE_MISMATCH",
                            severity="hard",
                            day_index=day.day_index,
                            poi_name=stop.poi_name,
                            message=f"「{stop.poi_name}」门票 ({stop.ticket_cost_cny}元) 与证据核实票价 ({ev_price}元) 不符",
                            expected=f"{ev_price} 元",
                            actual=f"{stop.ticket_cost_cny} 元",
                            suggested_fix=f"将「{stop.poi_name}」门票修正为 {ev_price} 元并重算预算。",
                        )
                    )

    ungrounded_rate = round(1.0 - (grounded_stops / max(1, total_stops)), 4)
    citation_acc = round(valid_citations / max(1, total_citation_refs), 4) if total_citation_refs > 0 else 0.0
    return citation_acc, ungrounded_rate, violations
