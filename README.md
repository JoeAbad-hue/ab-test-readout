# experiment-readout-toolkit

A small Python package that turns messy A/B exposure logs into a readout a product team can act on. It cleans the logs and records each step in an audit table, checks the sample ratio, locates where an imbalance came from, estimates the effect several ways, and writes a one-page markdown report with a ship / don't ship decision.

> **About the data.** `src/readout/simulate.py` generates the logs. They follow the schema of the public Kaggle landing-page A/B dataset (`user_id, timestamp, group, landing_page, converted`, about 290,000 rows). Defects are injected deliberately: bots, duplicate log lines, repeat visits, group/page mismatches, missing outcomes, three timestamp formats, and a 9-hour logging outage that dropped treatment rows only. Every defect is recorded in `data/injected_defects.json`, and the tests check that the cleaner finds each one.

## The readout (from `python scripts/run_analysis.py`)

**Decision: do not ship.** There is no detectable effect, and the confidence interval rules out a lift of 0.5 pp or more.

| | Control | Treatment |
|---|---|---|
| Users | 138,874 | 138,054 |
| Conversion | 12.10% | 11.98% |

- Absolute lift: **-0.13 pp** (95% CI -0.37 to +0.12), p = 0.31. The simulated true effect is -0.10 pp.
- Bayesian P(new page better): 15%
- Minimum detectable effect at 80% power: 0.35 pp

**Data health.** After the basic cleaning steps, the sample ratio failed (p = 5.5e-10). An hourly scan traced it to 2017-01-13 between 03:00 and 12:00, when the treatment share fell to 0%. That window was dropped from both arms, and the ratio then passed (p = 0.12).

**Peeking.** A daily look would have shown p = 0.036 on day 1, when the new page had a small novelty bump. Anyone who stopped then would have shipped a page that is actually slightly worse.

![Peeking](reports/figures/peeking.png)

The full report, including the row-by-row cleaning audit, is in [`reports/readout.md`](reports/readout.md).

## What's in the package

| Module | Contents |
|---|---|
| `readout.clean` | Timestamp normalisation across mixed formats, dedupe, bot filter, assignment-mismatch removal at the user level, first exposure per user, an `Audit` trail, and an hourly sample-ratio scan that returns outage windows |
| `readout.stats` | SRM chi-square, two-proportion z-test with absolute and relative (delta-method) CIs, MDE, sample size, Beta-Binomial P(B > A) |
| `readout.report` | Builds the decision, figures and markdown readout |
| `readout.cli` | `python -m readout.cli logs.csv --out reports --practical-lift 0.005` |

## Design choices worth defending in a review

- **Mismatched users are removed entirely, not just their bad rows.** Once a user has seen both pages, their outcome can't be attributed to either one.
- **The outage window is dropped from both arms.** Dropping only the affected arm, or reweighting it, would keep a time-of-day bias in the comparison.
- **The decision rule uses a practical threshold, not just p < 0.05.** "Not significant" and "ruled out a meaningful lift" are different results, and the readout says which one applies.

## Run it

```bash
pip install -r requirements.txt
python scripts/run_analysis.py                 # simulate, clean, analyse, write reports/
pip install -e . && ab-readout data/ab_logs_simulated.csv --out reports   # the CLI
python -m pytest -q
```
