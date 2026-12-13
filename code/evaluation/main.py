#!/usr/bin/env python3
"""Independent structural and constraint evaluator for AdScope AI outputs."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"dataset"
EXPECTED=["case_id","allocations_json","unallocated_budget_usd","decision_metrics_json",
          "creative_recommendations_json","comparisons_json","evidence_refs_json","rationale"]

def parse_array(value):
    obj=json.loads(value)
    if not isinstance(obj,list): raise ValueError("expected JSON array")
    return obj

def evaluate(output_path=ROOT/"output.csv", requests_path=DATA/"marketing_requests.csv"):
    req=pd.read_csv(requests_path)
    out=pd.read_csv(output_path)
    scopes=pd.read_sql_query("select * from case_scopes",__import__("sqlite3").connect(DATA/"case_scopes.sqlite"))
    limits=pd.read_sql_query("select * from ad_limits",__import__("sqlite3").connect(DATA/"ad_limits.sqlite"))
    import sqlite3
    con=sqlite3.connect(DATA/"ads.sqlite")
    ads=pd.read_sql_query("select * from ads",con); con.close()
    evidence_frames={}
    for db,table in [("delivery_report.sqlite","delivery_report"),("outcome_reports.sqlite","outcome_reports"),
                     ("secondary_reports.sqlite","secondary_reports"),("ab_tests.sqlite","ab_tests"),
                     ("video_segment_metrics.sqlite","video_segment_metrics")]:
        con=sqlite3.connect(DATA/db); evidence_frames[table]=pd.read_sql_query(f"select * from {table}",con); con.close()
    valid_ids=set(req.case_id.astype(str))|set(scopes.scope_id.astype(str))|set(limits.limit_id.astype(str))|set(ads.ad_id.astype(str))
    report_dates={}
    for table,frame in evidence_frames.items():
        idcol={"delivery_report":"delivery_id","outcome_reports":"report_id","secondary_reports":"report_id",
               "ab_tests":"comparison_id","video_segment_metrics":"segment_report_id"}[table]
        if idcol in frame:
            valid_ids.update(frame[idcol].dropna().astype(str))
            if "reported_on" in frame:
                for _,row in frame.iterrows():
                    report_dates[str(row[idcol])]=str(row["reported_on"])
    verdicts=[]
    if list(out.columns)!=EXPECTED:
        raise ValueError(f"Output header mismatch: {list(out.columns)}")
    if len(out)!=len(req) or out.case_id.nunique()!=len(req):
        raise ValueError("Output must contain exactly one row per input case_id")
    joined=req.merge(out,on="case_id",how="left",validate="one_to_one")
    for r in joined.to_dict("records"):
        checks=[]
        try:
            alloc=parse_array(r["allocations_json"])
            metrics=parse_array(r["decision_metrics_json"])
            creatives=parse_array(r["creative_recommendations_json"])
            comps=parse_array(r["comparisons_json"])
            refs=parse_array(r["evidence_refs_json"])
            checks.append(("json_arrays",True,"All JSON columns parse as arrays"))
        except Exception as e:
            verdicts.append((r["case_id"],False,[("json_arrays",False,str(e))]))
            continue
        total=sum(float(a.get("allocation_usd",0)) for a in alloc)
        remaining=float(r["unallocated_budget_usd"])
        budget=float(r["budget_usd"])
        checks.append(("budget_reconciliation",abs(total+remaining-budget)<=0.02,
                       f"allocated={total:.2f}, unallocated={remaining:.2f}, budget={budget:.2f}"))
        checks.append(("nonnegative_budget",total>=-0.001 and remaining>=-0.001 and total<=budget+0.02,"No negative or overspent allocation"))
        case_scopes=scopes[scopes.case_id==r["case_id"]]
        scope_map={x.scope_id:x for x in case_scopes.itertuples(index=False)}
        eligible=True; cap_ok=True
        scope_totals={}
        pair_totals={}
        for a in alloc:
            sid=a.get("scope",{}).get("scope_id")
            ad=a.get("ad_variant_id")
            amount=float(a.get("allocation_usd",0))
            scope_totals[sid]=scope_totals.get(sid,0)+amount
            pair_totals[(sid,ad)]=pair_totals.get((sid,ad),0)+amount
            if sid not in scope_map or int(scope_map[sid].eligible)!=1:
                eligible=False
        for sid,amount in scope_totals.items():
            if sid in scope_map and pd.notna(scope_map[sid].max_spend_usd) and amount>float(scope_map[sid].max_spend_usd)+0.02:
                cap_ok=False
        for (sid,ad),amount in pair_totals.items():
            l=limits[(limits.scope_id==sid)&(limits.ad_id==ad)&(limits.reported_on.astype(str)<=str(r["as_of"]))&(limits.effective_on.astype(str)<=str(r["as_of"]))]
            if not l.empty and pd.notna(l.iloc[-1].max_spend_usd) and amount>float(l.iloc[-1].max_spend_usd)+0.02:
                cap_ok=False
        checks.append(("scope_eligibility",eligible,"Every funded scope is eligible for this case"))
        checks.append(("spend_caps",cap_ok,"Allocations respect observed scope/ad caps"))
        secondary_ok=True
        for m in metrics:
            s=m.get("secondary",{})
            if s.get("meets_limit") is False:
                # A failing alternative may be shown as a comparison metric; flag only if funded.
                if any(a.get("ad_variant_id")==m.get("ad_variant_id") and a.get("scope",{}).get("scope_id")==m.get("scope",{}).get("scope_id") for a in alloc):
                    secondary_ok=False
        checks.append(("secondary_constraint",secondary_ok,"No funded option is explicitly marked as failing the secondary limit"))
        ref_ids=[str(x.get("source_id")) for x in refs if x.get("source_id") is not None]
        refs_valid=all(x in valid_ids for x in ref_ids)
        cutoff_ok=all(x not in report_dates or report_dates[x][:10]<=str(r["as_of"])[:10] for x in ref_ids)
        checks.append(("evidence_present",bool(refs) or not alloc,"Recommendations have evidence references"))
        checks.append(("evidence_ids_valid",refs_valid,"Evidence references resolve to supplied source records"))
        checks.append(("evidence_cutoff",cutoff_ok,"Cited reports were published by the as_of date"))
        checks.append(("rationale_present",isinstance(r["rationale"],str) and len(r["rationale"])>20,"Rationale is present"))
        verdicts.append((r["case_id"],all(x[1] for x in checks),checks))
    report=ROOT/"code/evaluation/evaluation.md"
    lines=["# AdScope AI evaluation", "", f"Evaluated {len(verdicts)} scored requests.", "",
           "| case_id | verdict | failed checks |","|---|---|---|"]
    for cid,ok,checks in verdicts:
        failed=", ".join(n for n,passed,_ in checks if not passed) or "None"
        lines.append(f"| {cid} | {'PASS' if ok else 'REVIEW'} | {failed} |")
    passed=sum(1 for _,ok,_ in verdicts if ok)
    lines += ["",f"**Structural pass rate:** {passed}/{len(verdicts)} ({passed/len(verdicts)*100:.1f}%).",
              "", "Checks cover output contract, budget reconciliation, nonnegative spending, eligible scopes, available caps, explicit secondary-metric failures, evidence presence, and rationale presence.",
              "These checks do not establish causal validity or guarantee forecast accuracy. Human review and model-based predictive validation remain important."]
    report.write_text("\n".join(lines),encoding="utf-8")
    print(f"Evaluation: {passed}/{len(verdicts)} structural passes. Report: {report}")
    return verdicts

if __name__=="__main__":
    evaluate(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"output.csv")
