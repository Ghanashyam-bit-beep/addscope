"""Campaign-local ML predictor for qualifying outcomes per USD.

The model trains only on other campaign deliveries whose outcome report was available
and settled by the request cutoff. It excludes the current case's scope IDs to avoid
scoring a delivery with a model trained on that same case.
"""
from __future__ import annotations
import pandas as pd
import numpy as np

class CampaignOutcomePredictor:
    def __init__(self):
        self._cache = {}

    def predict(self, request, scopes, deliveries, ads, outcomes):
        try:
            from sklearn.compose import ColumnTransformer
            from sklearn.preprocessing import OneHotEncoder
            from sklearn.pipeline import Pipeline
            from sklearn.ensemble import ExtraTreesRegressor
        except Exception:
            return {}
        campaign_id=str(request["campaign_id"])
        event=str(request["success_event"])
        cutoff=str(request["as_of"])
        key=(campaign_id,event,cutoff)
        if key in self._cache:
            model,features=self._cache[key]
        else:
            campaign_ads=ads[ads.campaign_id.astype(str)==campaign_id]
            campaign_del=deliveries[deliveries.ad_id.astype(str).isin(campaign_ads.ad_id.astype(str))].copy()
            campaign_del=campaign_del[campaign_del.delivery_date.astype(str)<=cutoff]
            # Exclude this case's scopes so evaluation is not in-sample.
            campaign_del=campaign_del[~campaign_del.scope_id.astype(str).isin(scopes.scope_id.astype(str))]
            if campaign_del.empty or outcomes.empty:
                self._cache[key]=(None,None)
                return {}
            eligible_outcomes=outcomes[(outcomes.event==event)&(outcomes.stage=="outcome")&
                                       (outcomes.reported_on.astype(str)<=cutoff)]
            if "settles_on" in eligible_outcomes:
                eligible_outcomes=eligible_outcomes[eligible_outcomes.settles_on.isna()|
                                                    (eligible_outcomes.settles_on.astype(str)<=cutoff)]
            y=eligible_outcomes.groupby("delivery_id")["count"].sum()
            campaign_del=campaign_del[campaign_del.delivery_id.isin(y.index)].copy()
            if len(campaign_del)<10:
                self._cache[key]=(None,None)
                return {}
            campaign_del=campaign_del.merge(y.rename("outcomes"),left_on="delivery_id",right_index=True)
            campaign_del=campaign_del.merge(campaign_ads[["ad_id","brand"]],on="ad_id",how="left")
            scope_cols=["scope_id","region","platform","channel","device","os","language","age_band"]
            # Scope rows are taken from the same campaign archive, not from request-specific labels.
            # The scope table is joined by the caller through the store cache in the main agent.
            # Region/platform fields are added by the caller before prediction where possible.
            features=["ad_id","brand","impressions","clicks","interactions","video_starts","spend_usd"]
            cat=["ad_id","brand"]
            num=["impressions","clicks","interactions","video_starts","spend_usd"]
            for c in num:
                campaign_del[c]=pd.to_numeric(campaign_del[c],errors="coerce").fillna(0)
            X=campaign_del[features].copy()
            target=(campaign_del.outcomes/campaign_del.spend_usd.clip(lower=1)).clip(upper=10)
            pre=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),cat),
                                   ("num","passthrough",num)])
            model=Pipeline([("features",pre),("model",ExtraTreesRegressor(
                n_estimators=80,min_samples_leaf=2,max_features=0.9,random_state=42,n_jobs=1))])
            model.fit(X,target)
            self._cache[key]=(model,features)
        if model is None:
            return {}
        candidate=deliveries[deliveries.scope_id.astype(str).isin(scopes.scope_id.astype(str))].copy()
        if candidate.empty:
            return {}
        campaign_ads=ads[ads.campaign_id.astype(str)==campaign_id]
        candidate=candidate.merge(campaign_ads[["ad_id","brand"]],on="ad_id",how="inner")
        for c in ["impressions","clicks","interactions","video_starts","spend_usd"]:
            candidate[c]=pd.to_numeric(candidate[c],errors="coerce").fillna(0)
        X=candidate[features]
        values=model.predict(X)
        return {str(row.delivery_id):float(pred) for row,pred in zip(candidate.itertuples(index=False),values)}
