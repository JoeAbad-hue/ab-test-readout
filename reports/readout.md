# Experiment readout: new landing page

**Decision: DO NOT SHIP: no detectable effect, and the CI rules out a lift of 0.5 pp or more. Keep the old page.**

| | Control | Treatment |
|---|---|---|
| Users | 138,874 | 138,054 |
| Conversion | 12.10% | 11.98% |

- Absolute lift: **-0.13 pp** (95% CI -0.37 to +0.12), p = 0.309
- Relative lift: -1.0% (95% CI -3.0% to +1.0%)
- Bayesian P(new page better): 15%
- Minimum detectable effect at 80% power: 0.35 pp. Detecting a 0.5 pp lift needs 67,985 users per arm.

## Data health

- Sample ratio before the outage fix: chi-square p = 5.5e-10 (FLAGGED)
- Sample ratio after: p = 0.12 (ok)
- Without cleaning, the lift reads -0.10 pp (p = 0.394). The raw rows include bots, repeat visits and users who saw the wrong page.

### Cleaning audit

| step                                   |   rows_before |   rows_after |   removed | note                                                                |
|:---------------------------------------|--------------:|-------------:|----------:|:--------------------------------------------------------------------|
| parse timestamps                       |        292125 |       292125 |         0 | ISO, dd/mm/YYYY and Unix seconds unified                            |
| drop exact duplicates                  |        292125 |       291660 |       465 | identical log lines                                                 |
| drop bot-like users                    |        291660 |       290059 |      1601 | 40 users with more than 10 sessions                                 |
| drop users with group/page mismatch    |        290059 |       282214 |      7845 | 3900 users saw the wrong page at least once; all their rows removed |
| keep first exposure per user           |        282214 |       279725 |      2489 | later sessions are not independent units                            |
| drop missing outcomes                  |        279725 |       279387 |       338 |                                                                     |
| drop logging outage window (both arms) |        279387 |       276928 |      2459 | 2017-01-13 03:00 to 12:00, treatment share 0%                       |

## Diagnostics

![Daily lift](figures/daily_lift.png)

Daily peeking would have shown its lowest p-value (0.036) on 2017-01-02, inside the novelty period. Fix the sample size in advance, or use a sequential method if you need to look early.

![Peeking](figures/peeking.png)
