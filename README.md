# A/B Test Analysis: Feature Rollout Ship Decision

A single-script A/B testing workflow for deciding whether to ship a product change
metric engineering, significance testing (Welch's t-test + Mann-Whitney robustness check),
multiple-comparison correction (Benjamini-Hochberg), a Sample Ratio Mismatch health check,
retrospective + prospective power analysis, guardrail metrics, and an automated
ship / hold / no-ship decision.

## Scenario

**Grain:** one row per day per group (daily aggregated counts, not user-level events).

**Duration:** 30 days per group (29 usable control days after dropping one incomplete row,
30 treatment days).

**Groups:**
- **Control** — existing funnel experience (`Control Campaign`, feature off)
- **Treatment** — redesigned funnel experience (`Test Campaign`, feature on)

**Metrics available in the raw data (per day, per group):**
- Amount Spent
- Impressions
- Reach
- Website Clicks
- Searches Received
- Content Viewed
- Added to Cart
- Purchases

> **Dataset:** Kaggle ["A/B Testing
> Dataset"](https://www.kaggle.com/datasets/amirmotefaker/ab-testing-dataset) 

All of the code, the metric explanations, and the full run output live in
**[`ANALYSIS.md`](./ANALYSIS.md)**.

## Running it

```bash
pip install pandas numpy scipy statsmodels
python ab_test_analysis.py
```

Place `control_group.csv` and `test_group.csv` in the same folder as the script (or edit
the paths at the bottom of the script).

## Files

```
├── ANALYSIS.md      # metric explanations, full code, full results
├── README.md
└── .gitignore
```
