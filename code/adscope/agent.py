"""Evidence-grounded campaign planning agent."""
from __future__ import annotations
import json, math, os, re
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from .data import EvidenceStore
from .creative import inspect_asset
from .predictor import CampaignOutcomePredictor

def _date_ok(value, cutoff):
    return pd.notna(value) and str(value)[:10] <= str(cutoff)[:10]

def _json(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

def _settled_rows(df, cutoff):
    if df.empty:
        return df
    out = df[df.reported_on.astype(str) <= str(cutoff)].copy()
    if "settles_on" in out:
        out = out[out.settles_on.isna() | (out.settles_on.astype(str) <= str(cutoff))]
    return out

def _metric_status(rows, cutoff):
    if rows.empty:
        return "unavailable"
    if "settles_on" in rows and rows.settles_on.notna().any():
        if (rows.settles_on.fillna("").astype(str) > str(cutoff)).any():
            return "pending"
    return "confirmed"

def _extract_contributions(question: str) -> dict[str, float]:
    """Read explicit per-ad signed contribution terms when supplied in the request."""
    found = {}
    pattern = r"\$\s*([\d,]+(?:\.\d+)?)\s*(?:per\s+(?:qualifying\s+)?(?:unit|outcome|order)\s+)?(?:for\s+)?(ad[_-]\d+)"
    for amount, ad_id in re.findall(pattern, question, re.I):
        found[ad_id.replace("-", "_")] = float(amount.replace(",", ""))
    return found

class CampaignAgent:
    def __init__(self, dataset_dir: Path):
        self.dataset_dir = Path(dataset_dir)
        self.store = EvidenceStore(dataset_dir)
        self.action_log = []
        self.predictor = CampaignOutcomePredictor()

    def plan(self, request: dict) -> dict:
        case_id, campaign_id, cutoff = request["case_id"], request["campaign_id"], str(request["as_of"])
        budget = float(request["budget_usd"])
        objective, event = request["objective"], request["success_event"]
        secondary_name = request["secondary_metric"]
        operator, limit = request["secondary_operator"], float(request["secondary_limit_pct"])
        brief = self.store.brief(campaign_id)
        scopes = self.store.case_scopes(case_id)
        if scopes.empty:
            return self._empty_plan(request, "No scope records were found for this case.")
        evidence = self.store.evidence_for_scope(scopes.scope_id.astype(str).tolist(), cutoff)
        ads = self.store.campaign_ads(campaign_id)
        ad_by_id = {str(x.ad_id): x for x in ads.itertuples(index=False)}
        deliveries = evidence["deliveries"].merge(scopes, on="scope_id", how="inner", suffixes=("", "_scope"))
        # A campaign-local ExtraTrees model provides a second, out-of-case estimate of
        # qualifying outcomes per dollar using other settled campaign deliveries only.
        model_rates = self.predictor.predict(
            request, scopes, self.store.table("deliveries"), self.store.table("ads"),
            self.store.table("outcomes")
        )
        if not deliveries.empty:
            deliveries = deliveries.merge(ads, on="ad_id", how="inner", suffixes=("", "_ad"))
        candidates = []
        metric_records = []
        evidence_refs = [{"source_id": case_id, "detail": f"Request budget ${budget:.2f}; objective {objective}; secondary constraint {secondary_name} {operator} {limit:g}%."}]
        for scope in scopes.itertuples(index=False):
            if int(scope.eligible or 0) != 1:
                continue
            sdel = deliveries[deliveries.scope_id == scope.scope_id] if not deliveries.empty else pd.DataFrame()
            for ad_id, ad in ad_by_id.items():
                ad_del = sdel[sdel.ad_id == ad_id] if not sdel.empty else pd.DataFrame()
                if ad_del.empty:
                    continue
                dids = ad_del.delivery_id.astype(str).tolist()
                oall = evidence["outcomes"]
                orows = oall[(oall.delivery_id.astype(str).isin(dids)) & (oall.event == event) & (oall.stage == "outcome")] if not oall.empty else pd.DataFrame()
                settled = _settled_rows(orows, cutoff)
                primary_status = _metric_status(orows, cutoff)
                spend = float(ad_del.spend_usd.fillna(0).sum())
                outcomes = float(settled["count"].fillna(0).sum()) if not settled.empty else 0.0
                # If no settled result, do not treat missing as a measured zero.
                cpa = spend / outcomes if outcomes > 0 else None
                predicted_rate = None
                if model_rates:
                    preds = [model_rates[x] for x in dids if x in model_rates]
                    if preds:
                        predicted_rate = float(np.mean(preds))

                sec_all = evidence["secondary"]
                sec_rows = sec_all[(sec_all.delivery_id.astype(str).isin(dids)) & (sec_all.metric == secondary_name)] if not sec_all.empty else pd.DataFrame()
                sec_settled = _settled_rows(sec_rows, cutoff)
                sec_status = _metric_status(sec_rows, cutoff)
                if not sec_settled.empty:
                    num = float(sec_settled.numerator.fillna(0).sum())
                    den = float(sec_settled.denominator.fillna(0).sum())
                    sec_value = (100.0 * num / den) if den > 0 else None
                else:
                    num = den = 0.0
                    sec_value = None
                meets = None if sec_value is None else (sec_value <= limit if operator == "<=" else sec_value >= limit if operator == ">=" else None)
                if objective == "net_value":
                    contributions = _extract_contributions(str(request.get("question", "")))
                    unit_value = contributions.get(ad_id, request.get("outcome_value_usd"))
                    incentive = request.get("incentive_cost_usd")
                    if unit_value is not None and pd.notna(unit_value):
                        net = outcomes * float(unit_value) - (float(incentive) if pd.notna(incentive) else 0.0) * outcomes
                    else:
                        net = None
                    utility = (net / spend) if net is not None and spend > 0 else None
                    primary_value = net
                    primary_unit = "USD"
                elif objective == "max_confirmed_outcomes":
                    utility = outcomes / spend if spend > 0 and primary_status == "confirmed" else None
                    primary_value, primary_unit = outcomes, "outcomes"
                else:
                    utility = (outcomes / spend) if outcomes > 0 and spend > 0 else None
                    primary_value, primary_unit = cpa, "USD"
                # Candidate-specific caps. Ignore limits not effective/reported by decision cutoff.
                lims = evidence["limits"]
                if not lims.empty:
                    l = lims[(lims.scope_id == scope.scope_id) & (lims.ad_id == ad_id)]
                    l = l[(l.effective_on.astype(str) <= cutoff) & (l.reported_on.astype(str) <= cutoff)]
                    if not l.empty:
                        l = l.sort_values(["effective_on", "reported_on"])
                        ad_cap = float(l.iloc[-1].max_spend_usd) if pd.notna(l.iloc[-1].max_spend_usd) else math.inf
                        capacity = l.iloc[-1].remaining_capacity
                    else:
                        ad_cap, capacity = math.inf, None
                else:
                    ad_cap, capacity = math.inf, None
                scope_cap = float(scope.max_spend_usd) if pd.notna(scope.max_spend_usd) else math.inf
                cap = min(ad_cap, scope_cap, budget)
                if pd.notna(capacity):
                    # Fulfillment capacity is a count; translate conservatively using historical cost/outcome.
                    if cpa and float(capacity) >= 0:
                        cap = min(cap, float(capacity) * cpa)
                # A confirmed secondary breach is a hard stop.
                safe = meets is not False
                # Score uses historical evidence, with a mild uncertainty penalty for thin outcomes.
                if utility is not None and safe:
                    score = float(utility) * (outcomes / (outcomes + 3.0))
                    # Blend empirical efficiency with the campaign-local ML estimate.
                    # The shrinkage is deliberately modest; observed outcomes remain dominant.
                    if predicted_rate is not None and predicted_rate > 0:
                        model_utility = predicted_rate
                        if objective == "net_value" and unit_value is not None and pd.notna(unit_value):
                            model_utility = predicted_rate * (float(unit_value) - (float(incentive) if pd.notna(incentive) else 0.0))
                        score = 0.75 * score + 0.25 * model_utility
                    if sec_status in {"pending", "unavailable"}:
                        score *= 0.82
                else:
                    score = None
                cand = {
                    "ad_id": ad_id, "scope": scope, "ad": ad, "deliveries": ad_del,
                    "spend": spend, "outcomes": outcomes, "cpa": cpa, "primary_status": primary_status,
                    "primary_value": primary_value, "primary_unit": primary_unit,
                    "secondary_value": sec_value, "secondary_status": sec_status,
                    "secondary_num": num, "secondary_den": den, "meets": meets,
                    "cap": max(0.0, cap), "score": score, "safe": safe, "predicted_rate": predicted_rate,
                    "source_ids": dids, "unit_value": unit_value if objective == "net_value" else None,
                }
                candidates.append(cand)
                metric_records.append(cand)
        # Allocation: rank by objective-specific empirical efficiency; allocate only to supported candidates.
        # A scope-level cap is shared across ads in that scope.
        allocations = []
        scope_used = defaultdict(float)
        pair_used = defaultdict(float)
        ranked = sorted([c for c in candidates if c["score"] is not None and c["cap"] > 0],
                        key=lambda c: c["score"], reverse=True)
        remaining = budget
        # Prioritize evidence with settled primary outcomes and a passing secondary metric.
        for c in ranked:
            if remaining < 1:
                break
            scope_id = str(c["scope"].scope_id)
            pair = (scope_id, c["ad_id"])
            available = min(c["cap"] - pair_used[pair],
                            (float(c["scope"].max_spend_usd) - scope_used[scope_id]) if pd.notna(c["scope"].max_spend_usd) else remaining,
                            remaining)
            amount = max(0.0, min(available, remaining))
            if amount < 1:
                continue
            # Keep the allocation focused on the strongest evidenced opportunities.
            amount = round(amount, 2)
            allocations.append({"ad_variant_id": c["ad_id"], "scope": {"scope_id": scope_id}, "allocation_usd": amount})
            pair_used[pair] += amount
            scope_used[scope_id] += amount
            remaining = round(remaining - amount, 2)
        # Include candidate metrics for the top decisions plus relevant rejected alternatives.
        ranked_metrics = sorted(candidates, key=lambda c: (
            c["score"] is not None, c["score"] if c["score"] is not None else -1
        ), reverse=True)[:12]
        decision_metrics = []
        for c in ranked_metrics:
            primary_name = objective
            if objective == "cost_per_outcome":
                pv = round(c["cpa"], 4) if c["cpa"] is not None else None
                pstatus = c["primary_status"] if c["cpa"] is not None else ("pending" if c["primary_status"] == "pending" else "unavailable")
            else:
                pv = round(float(c["primary_value"]), 4) if c["primary_value"] is not None else None
                pstatus = c["primary_status"]
            decision_metrics.append({
                "ad_variant_id": c["ad_id"], "scope": {"scope_id": str(c["scope"].scope_id)},
                "primary": {"name": primary_name, "value": pv, "unit": c["primary_unit"], "status": pstatus},
                "secondary": {"name": secondary_name, "value": round(c["secondary_value"], 4) if c["secondary_value"] is not None else None,
                              "unit": "percent", "status": c["secondary_status"], "operator": operator,
                              "limit": limit, "meets_limit": c["meets"]},
            })
            evidence_refs.append({"source_id": str(c["scope"].scope_id),
                                  "detail": f"{c['scope'].region}, {c['scope'].platform}, {c['scope'].audience}; eligible scope."})
            for did in c["source_ids"]:
                evidence_refs.append({"source_id": did, "detail": f"Historical delivery for {c['ad_id']} in scope {c['scope'].scope_id}."})
                oids = evidence["outcomes"]
                if not oids.empty:
                    for rid in oids[(oids.delivery_id.astype(str)==did) & (oids.event==event) & (oids.stage=="outcome")].report_id.astype(str).tolist():
                        evidence_refs.append({"source_id": rid, "detail": f"Qualifying outcome report for {event}."})
                sids = evidence["secondary"]
                if not sids.empty:
                    for rid in sids[(sids.delivery_id.astype(str)==did) & (sids.metric==secondary_name)].report_id.astype(str).tolist():
                        evidence_refs.append({"source_id": rid, "detail": f"Secondary metric evidence for {secondary_name}."})
            limdf = evidence["limits"]
            if not limdf.empty:
                for lid in limdf[(limdf.scope_id==c["scope"].scope_id)&(limdf.ad_id==c["ad_id"])].limit_id.astype(str).tolist():
                    evidence_refs.append({"source_id": lid, "detail": "Ad-specific spend or fulfillment cap record."})
        # Completed comparisons: only comparisons with arms in this case's observed deliveries and reported by cutoff.
        comparisons = self._comparisons(evidence, candidates, request)
        if "test" in str(request.get("question", "")).lower() and not any(x.get("status")=="proposed" for x in comparisons):
            proposal = self._propose_test(request, ranked_metrics, allocations, remaining)
            if proposal:
                comparisons.append(proposal)
        for comp in comparisons:
            if comp.get("comparison_id"):
                evidence_refs.append({"source_id": comp["comparison_id"], "detail": "Completed A/B comparison design and arm assignments."})
        # Creative suggestions from strongest candidate; ground claims in copy/CTA and video segment metrics.
        creatives = self._creative_recommendations(ranked_metrics, evidence, evidence_refs)
        # LLM synthesis is opt-in and cannot alter hard constraints or computed allocations.
        rationale = self._rationale(request, allocations, ranked_metrics, remaining, brief, comparisons)
        plan = {
            "case_id": case_id, "allocations_json": _json(allocations),
            "unallocated_budget_usd": round(max(0.0, remaining), 2),
            "decision_metrics_json": _json(decision_metrics),
            "creative_recommendations_json": _json(creatives),
            "comparisons_json": _json(comparisons),
            "evidence_refs_json": _json(self._dedupe_refs(evidence_refs)),
            "rationale": rationale,
        }
        self.action_log.append({"case_id": case_id, "retrieved_scopes": len(scopes), "eligible_scopes": int((scopes.eligible == 1).sum()),
                                "candidate_pairs": len(candidates), "ml_predictions": sum(1 for c in candidates if c.get("predicted_rate") is not None), "allocations": len(allocations),
                                "evidence_records": sum(len(x) for x in evidence.values())})
        return plan

    def _comparisons(self, evidence, candidates, request):
        tests = evidence["ab_tests"]
        if tests.empty:
            return []
        delivery_ids = set()
        for c in candidates:
            delivery_ids.update(c["source_ids"])
        tests = tests[tests.delivery_id.astype(str).isin(delivery_ids)]
        if tests.empty:
            return []
        results = []
        for comp_id, group in tests.groupby("comparison_id"):
            if group.reported_on.astype(str).max() > str(request["as_of"]):
                continue
            arms = []
            for arm_id, arm in group.groupby("arm_id"):
                dids = arm.delivery_id.astype(str).tolist()
                d = evidence["deliveries"]
                d = d[d.delivery_id.astype(str).isin(dids)]
                spend = float(d.spend_usd.fillna(0).sum())
                o = evidence["outcomes"]
                o = o[(o.delivery_id.astype(str).isin(dids)) & (o.event == request["success_event"]) & (o.stage == "outcome")]
                o = _settled_rows(o, request["as_of"])
                count = float(o["count"].fillna(0).sum()) if not o.empty else 0
                s = evidence["secondary"]
                s = s[(s.delivery_id.astype(str).isin(dids)) & (s.metric == request["secondary_metric"])]
                s = _settled_rows(s, request["as_of"])
                num = float(s.numerator.fillna(0).sum()) if not s.empty else 0
                den = float(s.denominator.fillna(0).sum()) if not s.empty else 0
                rate = 100*num/den if den else None
                arms.append({"arm_id": str(arm_id), "spend": spend, "outcomes": count,
                             "primary_efficiency": round(count/spend, 5) if spend else None,
                             "secondary_rate": round(rate, 3) if rate is not None else None,
                             "secondary_pass": None if rate is None else (rate <= float(request["secondary_limit_pct"]) if request["secondary_operator"] == "<=" else rate >= float(request["secondary_limit_pct"]))})
            changed = sorted(set(str(x) for x in group.changed_element.dropna()))
            fixed = sorted(set(str(x) for x in group.held_fixed.dropna()))
            results.append({"status":"analyzed", "comparison_id":str(comp_id),
                            "arms":[a["arm_id"] for a in arms], "varied":changed[:3], "held_fixed":fixed[:3],
                            "finding":"Arm evidence: "+ "; ".join(
                                f"{a['arm_id']} spent ${a['spend']:.2f}, generated {a['outcomes']:.0f} settled qualifying outcomes"
                                + (f", secondary rate {a['secondary_rate']}% ({'passed' if a['secondary_pass'] else 'failed'})" if a['secondary_rate'] is not None else ", secondary result unavailable")
                                for a in arms
                            )+". Results are descriptive; use causal language only if assignment design supports it."})
        return results[:3]

    def _propose_test(self, request, ranked, allocations, remaining):
        if not ranked:
            return None
        top = ranked[0]
        question = str(request.get("question", ""))
        per_arm = None
        fee = 0.0
        m = re.search(r"at least\s+\$\s*([\d,]+(?:\.\d+)?)\s+(?:of\s+)?(?:media\s+)?per arm", question, re.I)
        if m:
            per_arm = float(m.group(1).replace(",", ""))
        f = re.search(r"one[- ]time\s+\$\s*([\d,]+(?:\.\d+)?)\s+(?:setup|production|platform) fee", question, re.I)
        if f:
            fee = float(f.group(1).replace(",", ""))
        test_cost = (2*per_arm+fee) if per_arm is not None else None
        available = round(float(remaining), 2)
        varied = ["one creative element: opening scene, headline, or product framing"]
        held = [f"audience in {top['scope'].region}", str(top['scope'].platform), "offer", "CTA", "delivery window", "spend per arm"]
        if per_arm is not None:
            held.append(f"at least ${per_arm:.2f} media per arm")
        if fee:
            held.append(f"${fee:.2f} one-time setup fee")
        proposal = {
            "status":"proposed", "comparison_id":None,
            "arms":["current creative","single-element creative edit"],
            "varied":varied, "held_fixed":held,
            "decision_rule":f"Adopt the edit only if it improves the client's {request['objective']} objective and the {request['secondary_metric']} remains within the {request['secondary_operator']} {request['secondary_limit_pct']}% limit after the observation window settles."
        }
        if test_cost is not None:
            proposal["estimated_cost_usd"]=round(test_cost,2)
            proposal["available_for_test_usd"]=available
            proposal["fits_budget"]=available+0.001>=test_cost
        return proposal

    def _creative_recommendations(self, ranked, evidence, refs):
        if not ranked:
            return []
        c = ranked[0]
        ad = c["ad"]
        asset = inspect_asset(self.dataset_dir, ad.media_path, ad.ad_copy, ad.cta,
                              evidence["video"][evidence["video"].delivery_id.astype(str).isin(c["source_ids"])]
                              if not evidence["video"].empty else pd.DataFrame())
        recs = []
        if asset.get("best_video_segment"):
            seg = asset["best_video_segment"]
            start, end = seg["start_ms"]/1000, seg["end_ms"]/1000
            fmt = lambda x: f"{int(x//60):02d}:{int(x%60):02d}"
            reference = f"{fmt(start)}–{fmt(end)}"
            recs.append({"ad_variant_id":c["ad_id"],"element":"video segment",
                         "reference":reference,
                         "proposed_change":"Test opening with the segment that has the strongest observed CTA engagement; retain the offer, audience, placement and CTA.",
                         "reason":f"Segment recorded {seg['cta_clicks']} CTA clicks from {seg['playbacks_at_start']} starting playbacks. Treat this as an engagement signal, not proof of incremental qualifying outcomes.",
                         "source_id":seg["source_id"]})
            refs.append({"source_id":seg["source_id"],"detail":f"Video segment {reference} had highest observed CTA engagement among retrieved segments."})
        elif ad.media_path:
            recs.append({"ad_variant_id":c["ad_id"],"element":"creative and CTA",
                         "proposed_change":"Keep the current creative for the funded placement; test one isolated change to the opening message or CTA before scaling further.",
                         "reason":f"Selected using observed qualifying outcomes and the secondary-metric check. Current copy: {(ad.ad_copy[:180] if isinstance(ad.ad_copy, str) else '')} CTA: {ad.cta if isinstance(ad.cta, str) and ad.cta.strip() else 'not specified'}.",
                         "reference":str(ad.media_path)})
        return recs

    def _rationale(self, request, allocations, ranked, remaining, brief, comparisons):
        if not allocations:
            return ("No eligible ad-and-scope combination had sufficient settled qualifying-outcome evidence and a supportable secondary-metric result by "
                    f"{request['as_of']}. Keep the ${float(request['budget_usd']):.2f} unallocated and gather settled outcome and secondary reports before committing.")
        names = []
        for a in allocations[:3]:
            c = next((x for x in ranked if x["ad_id"] == a["ad_variant_id"] and str(x["scope"].scope_id)==a["scope"]["scope_id"]),None)
            if c:
                sec = "secondary metric passed" if c["meets"] is True else "secondary metric not yet established"
                if request["objective"] == "net_value" and c["primary_value"] is not None:
                    perf = f"net contribution ${float(c['primary_value']):.2f}"
                elif request["objective"] == "max_confirmed_outcomes":
                    perf = f"{c['outcomes']:.0f} settled qualifying outcomes"
                else:
                    perf = f"CPA ${c['cpa']:.2f}" if c["cpa"] is not None else f"{c['outcomes']:.0f} settled outcomes"
                names.append(f"{a['ad_variant_id']} in {c['scope'].region} ({perf}; {sec})")
        text = "Fund " + "; ".join(names) + ". "
        if comparisons:
            text += "Completed comparison evidence was reviewed; its arm-level outcomes and secondary results are reported separately. "
        if remaining > 0:
            text += f"Leave ${remaining:.2f} unallocated because remaining eligible capacity or evidence does not support additional spend. "
        text += f"All historical evidence is cutoff at {request['as_of']}; allocation is constrained by the client's {request['objective']} objective and {request['secondary_metric']} {request['secondary_operator']} {request['secondary_limit_pct']}% limit."
        return text

    def _dedupe_refs(self, refs):
        seen=set(); out=[]
        for r in refs:
            key=(r.get("source_id"),r.get("detail"))
            if key not in seen:
                seen.add(key); out.append(r)
        return out

    def _empty_plan(self, request, reason):
        return {"case_id":request["case_id"],"allocations_json":"[]",
                "unallocated_budget_usd":round(float(request["budget_usd"]),2),
                "decision_metrics_json":"[]","creative_recommendations_json":"[]",
                "comparisons_json":"[]","evidence_refs_json":"[]","rationale":reason}
