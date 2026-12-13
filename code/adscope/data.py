"""Evidence access layer for the campaign archive."""
from __future__ import annotations
import sqlite3
from pathlib import Path
from typing import Any
import pandas as pd

DB_TABLES = {
    "scopes": ("case_scopes.sqlite", "case_scopes"),
    "ads": ("ads.sqlite", "ads"),
    "deliveries": ("delivery_report.sqlite", "delivery_report"),
    "outcomes": ("outcome_reports.sqlite", "outcome_reports"),
    "secondary": ("secondary_reports.sqlite", "secondary_reports"),
    "limits": ("ad_limits.sqlite", "ad_limits"),
    "ab_tests": ("ab_tests.sqlite", "ab_tests"),
    "video": ("video_segment_metrics.sqlite", "video_segment_metrics"),
}

class EvidenceStore:
    def __init__(self, dataset_dir: Path):
        self.dataset_dir = Path(dataset_dir)
        self._cache: dict[str, pd.DataFrame] = {}

    def table(self, name: str) -> pd.DataFrame:
        if name not in self._cache:
            filename, table = DB_TABLES[name]
            path = self.dataset_dir / filename
            if not path.exists():
                self._cache[name] = pd.DataFrame()
            else:
                with sqlite3.connect(path) as con:
                    self._cache[name] = pd.read_sql_query(f'SELECT * FROM "{table}"', con)
        return self._cache[name].copy()

    def brief(self, campaign_id: str) -> str:
        ads = self.table("ads")
        brands = ads.loc[ads.campaign_id == campaign_id, "brand"].dropna().unique()
        candidates = [str(x).lower().replace("&", "and").replace(" ", "-") for x in brands]
        folder = self.dataset_dir / "campaign_briefs"
        for candidate in candidates:
            path = folder / f"{candidate}.md"
            if path.exists():
                return path.read_text(encoding="utf-8")
        # Campaign IDs are not necessarily brand names; use catalog brand as fallback.
        for path in folder.glob("*.md"):
            content = path.read_text(encoding="utf-8")
            if any(str(b).lower() in content.lower() for b in brands):
                return content
        return ""

    def campaign_ads(self, campaign_id: str) -> pd.DataFrame:
        ads = self.table("ads")
        return ads[(ads.campaign_id == campaign_id) & (ads.ad_source == "campaign")].copy()

    def case_scopes(self, case_id: str) -> pd.DataFrame:
        return self.table("scopes").query("case_id == @case_id").copy()

    def evidence_for_scope(self, scope_ids: list[str], as_of: str) -> dict[str, pd.DataFrame]:
        deliveries = self.table("deliveries")
        if deliveries.empty or not scope_ids:
            d = deliveries.iloc[0:0]
        else:
            d = deliveries[deliveries.scope_id.isin(scope_ids)].copy()
            d = d[d.delivery_date.astype(str) <= str(as_of)]
        delivery_ids = d.delivery_id.tolist()
        def related(name: str) -> pd.DataFrame:
            frame = self.table(name)
            if frame.empty:
                return frame
            frame = frame[frame.delivery_id.isin(delivery_ids)].copy()
            if "reported_on" in frame:
                frame = frame[frame.reported_on.astype(str) <= str(as_of)]
            if "effective_on" in frame:
                frame = frame[frame.effective_on.astype(str) <= str(as_of)]
            return frame
        return {
            "deliveries": d,
            "outcomes": related("outcomes"),
            "secondary": related("secondary"),
            "ab_tests": related("ab_tests"),
            "video": related("video"),
            "limits": self.table("limits").query("scope_id in @scope_ids").copy()
                if not self.table("limits").empty else pd.DataFrame(),
        }
