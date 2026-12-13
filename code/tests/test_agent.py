import json
from pathlib import Path
import pandas as pd
from adscope.agent import CampaignAgent

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"dataset"

def test_scored_requests_have_unique_ids():
    df=pd.read_csv(DATA/"marketing_requests.csv")
    assert len(df)==500
    assert df.case_id.is_unique

def test_agent_returns_contract_and_reconciles_budget():
    requests=pd.read_csv(DATA/"sample_marketing_requests.csv").head(3)
    agent=CampaignAgent(DATA)
    for row in requests.to_dict("records"):
        result=agent.plan(row)
        assert set(result)=={"case_id","allocations_json","unallocated_budget_usd","decision_metrics_json",
                             "creative_recommendations_json","comparisons_json","evidence_refs_json","rationale"}
        alloc=json.loads(result["allocations_json"])
        for key in ["decision_metrics_json","creative_recommendations_json","comparisons_json","evidence_refs_json"]:
            assert isinstance(json.loads(result[key]),list)
        total=sum(float(x["allocation_usd"]) for x in alloc)
        assert abs(total+float(result["unallocated_budget_usd"])-float(row["budget_usd"]))<0.02

def test_allocations_only_use_eligible_scopes():
    requests=pd.read_csv(DATA/"sample_marketing_requests.csv").head(5)
    agent=CampaignAgent(DATA)
    scopes=agent.store.table("scopes")
    for row in requests.to_dict("records"):
        result=agent.plan(row)
        eligible=set(scopes[(scopes.case_id==row["case_id"])&(scopes.eligible==1)].scope_id)
        for alloc in json.loads(result["allocations_json"]):
            assert alloc["scope"]["scope_id"] in eligible

def test_request_specific_net_value_terms_are_parsed_per_ad():
    from adscope.agent import _extract_contributions
    question = ("Signed contribution terms are $22 per qualifying unit for ad_09 "
                "and $25 for ad_11.")
    assert _extract_contributions(question) == {"ad_09": 22.0, "ad_11": 25.0}
