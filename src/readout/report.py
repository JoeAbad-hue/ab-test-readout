"""Build the full readout: cleaning audit, SRM, effect, power and diagnostics."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .clean import clean, hourly_srm_scan
from .stats import mde, prob_treatment_better, sample_size, srm_test, two_proportion

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})


def _counts(df):
    g = df.groupby("group")["converted"].agg(["sum", "count"])
    return int(g.loc["control", "sum"]), int(g.loc["control", "count"]), int(g.loc["treatment", "sum"]), int(g.loc["treatment", "count"])


def build(raw: pd.DataFrame, out_dir: Path, practical_lift: float = 0.005) -> dict:
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Naive analysis on raw rows, the number someone would get without cleaning.
    raw_ok = raw.dropna(subset=["converted"])
    naive = two_proportion(*_counts(raw_ok))

    df, audit = clean(raw)
    xc, nc, xt, nt = _counts(df)
    srm_before = srm_test(nc, nt)

    windows = hourly_srm_scan(df)
    for w in windows.itertuples():
        n = len(df)
        df = df[~((df.timestamp >= w.start) & (df.timestamp < w.end))]
        audit.log("drop logging outage window (both arms)", n, len(df),
                  f"{w.start:%Y-%m-%d %H:%M} to {w.end:%H:%M}, treatment share {w.treatment_share:.0%}")
    xc, nc, xt, nt = _counts(df)
    srm_after = srm_test(nc, nt)
    res = two_proportion(xc, nc, xt, nt)
    p_better = prob_treatment_better(xc, nc, xt, nt)
    detectable = mde(min(nc, nt), res["p_control"])
    needed = sample_size(res["p_control"], practical_lift)

    # Daily lift (novelty check)
    df = df.assign(day=df.timestamp.dt.floor("D"))
    daily = df.groupby(["day", "group"])["converted"].mean().unstack()
    daily["lift_pp"] = (daily.treatment - daily.control) * 100
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.bar(daily.index, daily.lift_pp, color=np.where(daily.lift_pp > 0, "#3b6ea5", "#d1495b"))
    ax.axhline(res["abs_lift"] * 100, color="black", ls="--", lw=1, label="Overall lift")
    ax.set_ylabel("Treatment minus control (pp)")
    ax.set_title("Daily lift: day-to-day noise is larger than the effect")
    ax.legend(frameon=False)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(fig_dir / "daily_lift.png"); plt.close(fig)

    # Cumulative p-value: what peeking would have shown
    cum = []
    for d in sorted(df.day.unique()):
        part = df[df.day <= d]
        cum.append((d, two_proportion(*_counts(part))["p_value"]))
    cum = pd.DataFrame(cum, columns=["day", "p"])
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.plot(cum.day, cum.p, "o-", color="#3b6ea5")
    ax.axhline(0.05, color="#d1495b", ls="--", lw=1, label="p = 0.05")
    ax.set_yscale("log")
    ax.set_ylabel("Cumulative p-value (log scale)")
    ax.set_title("If you had peeked daily")
    ax.legend(frameon=False)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(fig_dir / "peeking.png"); plt.close(fig)
    min_p_day = cum.loc[cum.p.idxmin()]

    # Decision rule
    lo, hi = res["abs_ci"]
    if srm_after["flag"]:
        decision = "DO NOT DECIDE: sample ratio mismatch remains after cleaning."
    elif lo > 0:
        decision = "SHIP: the new page is better."
    elif hi < 0:
        decision = "DO NOT SHIP: the new page is worse."
    elif hi < practical_lift:
        decision = (f"DO NOT SHIP: no detectable effect, and the CI rules out a lift of "
                    f"{practical_lift*100:.1f} pp or more. Keep the old page.")
    else:
        decision = "INCONCLUSIVE: extend the test."

    summary = {"naive": naive, "clean": res, "srm_before_outage_fix": srm_before,
               "srm_after": srm_after, "outage_windows": windows, "p_treatment_better": p_better,
               "mde": detectable, "n_needed_per_arm_for_practical_lift": needed,
               "n_control": nc, "n_treatment": nt, "decision": decision, "audit": audit.to_frame(),
               "min_p_day": (str(min_p_day.day.date()), float(min_p_day.p))}
    (out_dir / "readout.md").write_text(render(summary, practical_lift))
    return summary


def _pct(x, d=2):
    return f"{x*100:.{d}f}%"


def render(s: dict, practical_lift: float) -> str:
    c, n = s["clean"], s["naive"]
    lines = [
        "# Experiment readout: new landing page", "",
        f"**Decision: {s['decision']}**", "",
        "| | Control | Treatment |", "|---|---|---|",
        f"| Users | {s['n_control']:,} | {s['n_treatment']:,} |",
        f"| Conversion | {_pct(c['p_control'])} | {_pct(c['p_treatment'])} |", "",
        f"- Absolute lift: **{c['abs_lift']*100:+.2f} pp** (95% CI {c['abs_ci'][0]*100:+.2f} to {c['abs_ci'][1]*100:+.2f}), p = {c['p_value']:.3f}",
        f"- Relative lift: {c['rel_lift']*100:+.1f}% (95% CI {c['rel_ci'][0]*100:+.1f}% to {c['rel_ci'][1]*100:+.1f}%)",
        f"- Bayesian P(new page better): {s['p_treatment_better']:.0%}",
        f"- Minimum detectable effect at 80% power: {s['mde']*100:.2f} pp. "
        f"Detecting a {practical_lift*100:.1f} pp lift needs {s['n_needed_per_arm_for_practical_lift']:,} users per arm.", "",
        "## Data health", "",
        f"- Sample ratio before the outage fix: chi-square p = {s['srm_before_outage_fix']['p_value']:.2g} "
        f"({'FLAGGED' if s['srm_before_outage_fix']['flag'] else 'ok'})",
        f"- Sample ratio after: p = {s['srm_after']['p_value']:.2f} ({'FLAGGED' if s['srm_after']['flag'] else 'ok'})",
        f"- Without cleaning, the lift reads {n['abs_lift']*100:+.2f} pp (p = {n['p_value']:.3f}). "
        "The raw rows include bots, repeat visits and users who saw the wrong page.", "",
        "### Cleaning audit", "", s["audit"].to_markdown(index=False), "",
        "## Diagnostics", "",
        "![Daily lift](figures/daily_lift.png)", "",
        f"Daily peeking would have shown its lowest p-value ({s['min_p_day'][1]:.3f}) on {s['min_p_day'][0]}, "
        "inside the novelty period. Fix the sample size in advance, or use a sequential method if you need to look early.", "",
        "![Peeking](figures/peeking.png)", "",
    ]
    return "\n".join(lines)
