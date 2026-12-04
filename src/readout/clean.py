"""Cleaning steps for exposure logs. Each step returns the cleaned frame and
one audit record, so the readout can show exactly what was removed and why."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Audit:
    steps: list[dict] = field(default_factory=list)

    def log(self, step: str, before: int, after: int, note: str = ""):
        self.steps.append({"step": step, "rows_before": before, "rows_after": after,
                           "removed": before - after, "note": note})

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps)


def parse_timestamps(s: pd.Series) -> pd.Series:
    """Handle ISO strings, day-first 'dd/mm/YYYY HH:MM' and Unix seconds."""
    s = s.astype(str)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    unix = s.str.fullmatch(r"\d{9,10}")
    dayfirst = s.str.fullmatch(r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}")
    iso = ~(unix | dayfirst)
    out[unix] = pd.to_datetime(s[unix].astype("int64"), unit="s")
    out[dayfirst] = pd.to_datetime(s[dayfirst], format="%d/%m/%Y %H:%M")
    out[iso] = pd.to_datetime(s[iso], format="ISO8601", errors="coerce")
    return out


def clean(raw: pd.DataFrame, max_sessions: int = 10) -> tuple[pd.DataFrame, Audit]:
    a = Audit()
    df = raw.copy()

    n = len(df)
    df["timestamp"] = parse_timestamps(df["timestamp"])
    df = df.dropna(subset=["timestamp"])
    a.log("parse timestamps", n, len(df), "ISO, dd/mm/YYYY and Unix seconds unified")

    n = len(df)
    df = df.drop_duplicates()
    a.log("drop exact duplicates", n, len(df), "identical log lines")

    n = len(df)
    sessions = df.groupby("user_id").size()
    bots = sessions[sessions > max_sessions].index
    df = df[~df.user_id.isin(bots)]
    a.log("drop bot-like users", n, len(df), f"{len(bots)} users with more than {max_sessions} sessions")

    n = len(df)
    expected = np.where(df["group"] == "control", "old_page", "new_page")
    bad_users = df.loc[df.landing_page != expected, "user_id"].unique()
    df = df[~df.user_id.isin(bad_users)]
    a.log("drop users with group/page mismatch", n, len(df),
          f"{len(bad_users)} users saw the wrong page at least once; all their rows removed")

    n = len(df)
    df = df.sort_values("timestamp").drop_duplicates("user_id", keep="first")
    a.log("keep first exposure per user", n, len(df), "later sessions are not independent units")

    n = len(df)
    df = df.dropna(subset=["converted"])
    a.log("drop missing outcomes", n, len(df), "")

    df["converted"] = df["converted"].astype(int)
    return df.reset_index(drop=True), a


def hourly_srm_scan(df: pd.DataFrame, expected_share: float = 0.5, min_hours: int = 3) -> pd.DataFrame:
    """Find runs of hours where the treatment share falls far below expectation."""
    h = df.assign(hour=df.timestamp.dt.floor("h")).groupby(["hour", "group"]).size().unstack(fill_value=0)
    h["share_treatment"] = h.get("treatment", 0) / h.sum(axis=1)
    h["z"] = (h.share_treatment - expected_share) / np.sqrt(expected_share * (1 - expected_share) / h[["control", "treatment"]].sum(axis=1))
    flag = h.z < -4
    runs = (flag != flag.shift()).cumsum()
    windows = []
    for _, block in h[flag].groupby(runs[flag]):
        if len(block) >= min_hours:
            windows.append({"start": block.index.min(), "end": block.index.max() + pd.Timedelta(hours=1),
                            "hours": len(block), "treatment_share": block.share_treatment.mean()})
    return pd.DataFrame(windows)
