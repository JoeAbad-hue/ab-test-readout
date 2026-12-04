"""Simulated landing-page test logs with the problems real logs have.

The schema matches the public Kaggle "A/B testing" landing-page dataset
(user_id, timestamp, group, landing_page, converted; about 290,000 rows).
The defects are injected on purpose, and each one is recorded, so the
cleaning code can be tested against a known answer:

* rows where group and landing_page disagree
* repeat exposures of the same user
* exact duplicate log lines
* three timestamp formats in one column
* bot-like users with dozens of sessions
* missing outcomes
* a 9-hour logging outage that dropped treatment rows only
"""
from __future__ import annotations

import numpy as np
import pandas as pd

START = pd.Timestamp("2017-01-02")
DAYS = 22
P_CONTROL = 0.1204
TRUE_ABS_LIFT = -0.0010  # the new page is very slightly worse
OUTAGE = (pd.Timestamp("2017-01-13 03:00"), pd.Timestamp("2017-01-13 12:00"))


def simulate(n_users: int = 286_000, seed: int = 17) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    user_id = rng.choice(np.arange(630_000, 950_000), n_users, replace=False)
    group = rng.choice(["control", "treatment"], n_users)
    secs = rng.integers(0, DAYS * 86_400, n_users)
    ts = START + pd.to_timedelta(secs, unit="s")
    page = np.where(group == "control", "old_page", "new_page")
    p = np.where(group == "treatment", P_CONTROL + TRUE_ABS_LIFT, P_CONTROL)
    # mild novelty effect: new page does a bit better in the first 4 days
    p = p + np.where((group == "treatment") & (secs < 4 * 86_400), 0.006, 0)
    converted = rng.binomial(1, p)
    df = pd.DataFrame({"user_id": user_id, "timestamp": ts, "group": group,
                       "landing_page": page, "converted": converted.astype(float)})
    truth = {"clean_users": n_users}

    # Logging outage: treatment rows in the window never arrived.
    in_outage = (df.timestamp >= OUTAGE[0]) & (df.timestamp < OUTAGE[1]) & (df.group == "treatment")
    truth["outage_dropped"] = int(in_outage.sum())
    df = df[~in_outage]

    # Mismatched group / page (assignment service bug) with higher conversion.
    k = 3_900
    idx = rng.choice(len(df), k, replace=False)
    mism = df.iloc[idx].copy()
    mism["landing_page"] = np.where(mism.group == "control", "new_page", "old_page")
    mism["converted"] = rng.binomial(1, 0.19, k).astype(float)
    mism["timestamp"] = mism.timestamp + pd.to_timedelta(rng.integers(60, 3_600, k), unit="s")
    truth["mismatched_rows"] = k

    # Repeat exposures of the same user, consistent arm, later in time.
    r = 2_400
    rep = df.sample(r, random_state=seed).copy()
    rep["timestamp"] = rep.timestamp + pd.to_timedelta(rng.integers(3_600, 4 * 86_400, r), unit="s")
    rep["converted"] = rng.binomial(1, 0.12, r).astype(float)
    truth["repeat_rows"] = r

    # Bots: 40 users with 15-60 sessions each, almost never convert.
    bots = []
    for b in range(40):
        m = rng.integers(15, 61)
        g = rng.choice(["control", "treatment"])
        bots.append(pd.DataFrame({
            "user_id": 990_000 + b,
            "timestamp": START + pd.to_timedelta(rng.integers(0, DAYS * 86_400, m), unit="s"),
            "group": g, "landing_page": "old_page" if g == "control" else "new_page",
            "converted": rng.binomial(1, 0.005, m).astype(float),
        }))
    bots = pd.concat(bots)
    truth["bot_users"] = 40
    truth["bot_rows"] = len(bots)

    out = pd.concat([df, mism, rep, bots], ignore_index=True)

    # Missing outcomes.
    miss = rng.choice(len(out), 350, replace=False)
    out.loc[miss, "converted"] = np.nan
    truth["missing_outcome_rows"] = 350

    # Exact duplicate log lines.
    dup = out.sample(600, random_state=seed + 1)
    out = pd.concat([out, dup], ignore_index=True)
    truth["exact_duplicates"] = 600

    # Mixed timestamp formats.
    fmt = rng.choice(3, len(out), p=[0.80, 0.15, 0.05])
    t = out.timestamp
    out["timestamp"] = np.select(
        [fmt == 0, fmt == 1],
        [t.dt.strftime("%Y-%m-%d %H:%M:%S.%f"), t.dt.strftime("%d/%m/%Y %H:%M")],
        ((t - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")).astype(str),
    )
    out = out.sample(frac=1, random_state=seed + 2).reset_index(drop=True)
    truth["true_abs_lift"] = TRUE_ABS_LIFT
    truth["outage_window"] = [str(OUTAGE[0]), str(OUTAGE[1])]
    return out, truth


if __name__ == "__main__":
    df, truth = simulate()
    df.to_csv("data/ab_logs_simulated.csv", index=False)
    print(len(df), truth)
