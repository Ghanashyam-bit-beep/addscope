#!/usr/bin/env python3
"""Run AdScope AI against marketing_requests.csv and write repository-root output.csv."""
from __future__ import annotations
import argparse, csv, json, os, sys, time
from pathlib import Path
import pandas as pd
from adscope.agent import CampaignAgent

ROOT = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / "code" / ".env")
except ImportError:
    pass
OUTPUT_COLUMNS = ["case_id","allocations_json","unallocated_budget_usd","decision_metrics_json",
                  "creative_recommendations_json","comparisons_json","evidence_refs_json","rationale"]

def run(input_csv: Path, output_csv: Path, dataset_dir: Path):
    requests = pd.read_csv(input_csv).replace({float("nan"): None})
    agent = CampaignAgent(dataset_dir)
    rows=[]
    start=time.time()
    trace_dir=Path(__file__).resolve().parent/"traces"
    trace_dir.mkdir(exist_ok=True)
    trace_path=trace_dir/("run_"+time.strftime("%Y%m%d_%H%M%S")+".jsonl")
    with trace_path.open("w",encoding="utf-8") as trace:
        for i, record in enumerate(requests.to_dict("records"),1):
            plan=agent.plan(record)
            rows.append(plan)
            trace.write(json.dumps({"request":record,"actions":agent.action_log[-1] if agent.action_log else {},
                                   "output":plan},ensure_ascii=False,default=str)+"\n")
            if i % 50 == 0:
                print(f"Processed {i}/{len(requests)} requests")
    frame=pd.DataFrame(rows,columns=OUTPUT_COLUMNS)
    frame.to_csv(output_csv,index=False,quoting=csv.QUOTE_MINIMAL)
    elapsed=time.time()-start
    report={
        "input":str(input_csv),"output":str(output_csv),"requests":len(requests),
        "elapsed_seconds":round(elapsed,2),"trace":str(trace_path),
        "actions":agent.action_log
    }
    report_path=Path(__file__).resolve().parent/"traces"/"last_run_summary.json"
    report_path.write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    print(f"Wrote {len(frame)} plans to {output_csv} in {elapsed:.1f}s")
    print(f"Trace: {trace_path}")
    return frame

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",default=str(ROOT/"dataset/marketing_requests.csv"))
    parser.add_argument("--output",default=str(ROOT/"output.csv"))
    parser.add_argument("--dataset",default=str(ROOT/"dataset"))
    args=parser.parse_args()
    run(Path(args.input),Path(args.output),Path(args.dataset))

if __name__=="__main__":
    main()
