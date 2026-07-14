# A/B Test Analysis: Feature Rollout — Metrics, Code & Results

## 1. The metric tree

The raw data only has counts (impressions, clicks, cart adds, purchases). None of the
metrics used for the actual decision exist yet — they're engineered here as **rates**, so
that a day with more total traffic isn't automatically read as "better," and control vs.
treatment days become comparable regardless of daily volume swings.

```
Impressions --ctr--------> Website Clicks --cart_rate----------> Added to Cart --purchase_from_cart--> Purchases
                                   \\_____________________ conversion_rate (PRIMARY) ____________________/
```

| Metric | Formula | Role | What it tells you |
|---|---|---|---|
| `ctr` | Website Clicks / Impressions | Secondary | Exposure → engagement: did the change make people click? |
| `cart_rate` | Added to Cart / Website Clicks | Secondary | Engagement → activation: did clickers show purchase intent? |
| **`conversion_rate`** | **Purchases / Website Clicks** | **Primary (north star)** | Of everyone who engaged, how many converted — decides ship/no-ship |
| `purchase_from_cart` | Purchases / Added to Cart | Secondary | Activation → conversion: checkout-flow friction, isolated from top-of-funnel |
| `cpa` | Amount Spent / Purchases | Guardrail | Cost per acquisition — must not blow up even if conversion improves |
| `cost_per_click` | Amount Spent / Website Clicks | Guardrail | Cost efficiency of driving traffic |

**Why a primary metric plus separate secondary and guardrail metrics, instead of one
blended score?** A single score hides *why* something moved and can hide a cost
regression behind a revenue win. Splitting them lets the decision rule check "did the
thing we actually care about improve" (primary) separately from "did we break something
else in the process" (guardrails); secondary metrics explain the story behind the primary
result.

**Why rates instead of raw counts?** Raw counts (e.g. total purchases) conflate "the
funnel got better" with "more people happened to see it that day." Dividing by the
previous funnel stage's count isolates the actual conversion behavior at each step.

**Statistical choices, briefly:**
- **Welch's t-test** (not Student's) — no assumption of equal variance between arms,
  since a redesigned funnel can change variance as well as the mean.
- **Mann-Whitney U** alongside it — a non-parametric check that doesn't rely on
  normality, run as a robustness cross-check on every metric.
- **Benjamini-Hochberg FDR correction** — six metrics are tested from the same
  experiment at once; without correction, the false-positive rate across the set
  inflates well past 5%.
- **Sample Ratio Mismatch (SRM) check** — a chi-square test (stricter alpha = 0.005)
  confirming the control/treatment split matches the intended allocation. If this fires,
  nothing else can be trusted — it means randomization or logging is broken.
- **Power analysis, both directions** — *retrospective* (given the effect size we
  actually saw, how likely were we to detect it with this sample size?) and *prospective*
  (how large a sample would we need to reliably detect a given lift?).
- **Guardrail breach rule** — a guardrail is only breached if it moved in the harmful
  direction beyond a tolerance (10%) *and* that move is statistically significant. Noise
  inside tolerance doesn't block a launch; a real regression does.

## 2. Full code

```python
"""
ab_test_analysis.py
--------------------
End-to-end A/B test analysis for a feature rollout: data prep, metric
engineering, significance testing, power analysis, guardrail evaluation,
and a final ship / hold / no-ship decision.

Run:
    python ab_test_analysis.py
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import TTestIndPower

# ---------------------------------------------------------------------------
# 1. DATA LOADING & CLEANING
# ---------------------------------------------------------------------------

RAW_COLUMNS = [
    "Campaign Name", "Date", "Amount Spent", "Impressions", "Reach",
    "Website Clicks", "Searches Received", "Content Viewed",
    "Added to Cart", "Purchases",
]


def load_and_clean(path: str, group: str) -> pd.DataFrame:
    """Load a raw semicolon-delimited CSV, standardize columns, drop
    incomplete rows, tag the experiment arm (control / treatment)."""
    df = pd.read_csv(path, sep=";")
    df.columns = RAW_COLUMNS
    df = df.dropna().reset_index(drop=True)
    df["Date"] = pd.to_datetime(df["Date"], format="%d.%m.%Y")
    df["group"] = group
    return df


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Ratio with divide-by-zero -> NaN. We never fill this with a mean --
    that would quietly distort the variance the significance tests rely on."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = numerator / denominator
    return ratio.replace([np.inf, -np.inf], np.nan)


def engineer_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the funnel metric tree from the raw counts:

        Impressions --ctr--> Website Clicks --cart_rate--> Added to Cart --purchase_from_cart--> Purchases
                                      \\____________ conversion_rate (PRIMARY) ____________/

    New metrics created here, and why each one exists:

      - ctr (Website Clicks / Impressions)
            Click-through rate. Measures whether the change made the
            experience more or less compelling to people who saw it at all.
            This is the "exposure -> engagement" step of the funnel.

      - cart_rate (Added to Cart / Website Clicks)
            Of the people who clicked through, how many showed purchase
            intent? Measures "engagement -> activation."

      - conversion_rate (Purchases / Website Clicks)  <-- PRIMARY METRIC
            The north-star metric: of everyone who engaged, how many
            actually converted? This is what the ship/no-ship call is
            ultimately based on -- it's the metric closest to revenue
            without being as noisy as raw purchase counts.

      - purchase_from_cart (Purchases / Added to Cart)
            Of people who showed intent (added to cart), how many finished
            checkout? Isolates checkout-flow friction from top-of-funnel
            engagement -- useful for explaining *why* conversion_rate moved.

      - cpa (Amount Spent / Purchases)
            Cost per acquisition. A GUARDRAIL metric: even if conversion
            improves, the change shouldn't make each sale drastically more
            expensive to acquire.

      - cost_per_click (Amount Spent / Website Clicks)
            Cost efficiency of driving traffic. A second GUARDRAIL metric,
            independent of whether people convert once they click.

    None of these are in the raw data -- they're all engineered here as
    rates so that a day with more traffic isn't automatically treated as
    "better"; rates make control and treatment days comparable regardless
    of daily volume swings.
    """
    df = df.copy()
    df["ctr"] = _safe_ratio(df["Website Clicks"], df["Impressions"])
    df["cart_rate"] = _safe_ratio(df["Added to Cart"], df["Website Clicks"])
    df["conversion_rate"] = _safe_ratio(df["Purchases"], df["Website Clicks"])
    df["purchase_from_cart"] = _safe_ratio(df["Purchases"], df["Added to Cart"])
    df["cpa"] = _safe_ratio(df["Amount Spent"], df["Purchases"])
    df["cost_per_click"] = _safe_ratio(df["Amount Spent"], df["Website Clicks"])
    return df


# ---------------------------------------------------------------------------
# 2. METRIC ROLES (which metric decides ship/no-ship, which are diagnostic,
#    which must not regress)
# ---------------------------------------------------------------------------

PRIMARY_METRIC = "conversion_rate"

SECONDARY_METRICS = ["ctr", "cart_rate", "purchase_from_cart"]

# direction: "lower_is_better" or "higher_is_better"
GUARDRAIL_METRICS = {
    "cpa": "lower_is_better",
    "cost_per_click": "lower_is_better",
}

ALL_METRICS = [PRIMARY_METRIC] + SECONDARY_METRICS + list(GUARDRAIL_METRICS)


# ---------------------------------------------------------------------------
# 3. RANDOMIZATION HEALTH CHECK (Sample Ratio Mismatch)
# ---------------------------------------------------------------------------

def srm_check(n_control: int, n_treatment: int, expected_ratio: float = 0.5,
              alpha: float = 0.005) -> dict:
    """
    Is the observed split between arms consistent with the intended
    allocation (default 50/50)? Tested at alpha=0.005 (not 0.05) since even
    small allocation bugs are worth flagging aggressively.

    A significant SRM invalidates every metric result below -- it means
    randomization or logging is broken, not that the feature had no effect.
    """
    total = n_control + n_treatment
    expected = [total * expected_ratio, total * (1 - expected_ratio)]
    chi2, p_value = stats.chisquare(f_obs=[n_control, n_treatment], f_exp=expected)
    return {"n_control": n_control, "n_treatment": n_treatment,
            "chi2": chi2, "p_value": p_value, "srm_detected": p_value < alpha}


# ---------------------------------------------------------------------------
# 4. SIGNIFICANCE TESTING
# ---------------------------------------------------------------------------

def bootstrap_ci_diff(control: np.ndarray, treatment: np.ndarray,
                       n_boot: int = 10_000, alpha: float = 0.05,
                       seed: int = 42) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for (treatment_mean - control_mean)."""
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        c = rng.choice(control, size=len(control), replace=True)
        t = rng.choice(treatment, size=len(treatment), replace=True)
        diffs[i] = t.mean() - c.mean()
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def welch_ttest(control: np.ndarray, treatment: np.ndarray, metric: str) -> dict:
    """
    Welch's t-test (unequal variances assumed) as the primary significance
    test, with a Mann-Whitney U test alongside as a non-parametric
    robustness check, plus a bootstrap CI and Cohen's d effect size.
    """
    control = control[~np.isnan(control)]
    treatment = treatment[~np.isnan(treatment)]

    t_stat, p_value = stats.ttest_ind(treatment, control, equal_var=False)
    _, mw_p = stats.mannwhitneyu(treatment, control, alternative="two-sided")

    control_mean, treatment_mean = control.mean(), treatment.mean()
    abs_lift = treatment_mean - control_mean
    pct_lift = abs_lift / control_mean if control_mean != 0 else np.nan

    pooled_sd = np.sqrt(((len(control) - 1) * control.var(ddof=1) +
                          (len(treatment) - 1) * treatment.var(ddof=1)) /
                         (len(control) + len(treatment) - 2))
    cohens_d = abs_lift / pooled_sd if pooled_sd != 0 else 0.0
    ci = bootstrap_ci_diff(control, treatment)

    return {
        "metric": metric, "control_mean": control_mean, "treatment_mean": treatment_mean,
        "abs_lift": abs_lift, "pct_lift": pct_lift, "t_stat": t_stat, "p_value": p_value,
        "mann_whitney_p": mw_p, "cohens_d": cohens_d, "ci_95": ci, "n_control": len(control),
        "n_treatment": len(treatment),
    }


def benjamini_hochberg(p_values: list) -> tuple:
    """
    Benjamini-Hochberg FDR correction, returned in the ORIGINAL order of
    p_values. Applied because we test six metrics from the same experiment
    at once -- without correction, the false-positive rate across the whole
    set inflates well past 5%.
    """
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adjusted_sorted = ranked * n / np.arange(1, n + 1)
    adjusted_sorted = np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
    adjusted_sorted = np.clip(adjusted_sorted, 0, 1)
    adjusted = np.empty(n)
    adjusted[order] = adjusted_sorted
    return adjusted, adjusted < 0.05


# ---------------------------------------------------------------------------
# 5. POWER ANALYSIS
# ---------------------------------------------------------------------------

def achieved_power(cohens_d: float, nobs_per_group: int, alpha: float = 0.05) -> float:
    """Retrospective power: given the effect size we actually observed and
    the sample size we actually had, how likely were we to detect it?"""
    return TTestIndPower().power(effect_size=abs(cohens_d), nobs1=nobs_per_group,
                                  alpha=alpha, ratio=1.0)


def required_sample_size(cohens_d: float, power: float = 0.8, alpha: float = 0.05) -> float:
    """Prospective planning: n per group needed to reliably (80% power)
    detect the given effect size."""
    return TTestIndPower().solve_power(effect_size=abs(cohens_d), power=power,
                                        alpha=alpha, ratio=1.0)


def minimum_detectable_effect(nobs_per_group: int, power: float = 0.8,
                               alpha: float = 0.05) -> float:
    """The smallest Cohen's d we could reliably detect at the sample size
    we actually had."""
    return TTestIndPower().solve_power(nobs1=nobs_per_group, power=power,
                                        alpha=alpha, ratio=1.0)


# ---------------------------------------------------------------------------
# 6. GUARDRAIL EVALUATION
# ---------------------------------------------------------------------------

def evaluate_guardrail(result: dict, direction: str, tolerance_pct: float = 0.10,
                        alpha: float = 0.05) -> dict:
    """
    A guardrail is BREACHED only if the metric moved in the harmful
    direction by MORE than `tolerance_pct` AND that move is statistically
    significant. Noise within tolerance doesn't block a launch; a
    significant regression does, even on a "secondary" cost metric.
    """
    pct_lift = result["pct_lift"]
    harmful = ((direction == "lower_is_better" and pct_lift > tolerance_pct) or
               (direction == "higher_is_better" and pct_lift < -tolerance_pct))
    breached = bool(harmful and result["p_value"] < alpha)

    if breached:
        rationale = (f"{result['metric']} moved {pct_lift:+.1%} (beyond {tolerance_pct:.0%} "
                      f"tolerance) and is significant (p={result['p_value']:.4f}) -- BREACH.")
    elif harmful:
        rationale = (f"{result['metric']} moved {pct_lift:+.1%} in the harmful direction "
                      f"but is NOT significant (p={result['p_value']:.4f}) -- treated as noise.")
    else:
        rationale = f"{result['metric']} did not move meaningfully in the harmful direction."

    return {"metric": result["metric"], "breached": breached, "rationale": rationale}


# ---------------------------------------------------------------------------
# 7. SHIP / HOLD / NO-SHIP DECISION
# ---------------------------------------------------------------------------

def make_decision(primary_result: dict, guardrail_verdicts: list,
                   power: float, srm_detected: bool, min_power: float = 0.80) -> dict:
    """
    Decision priority:
      1. SRM detected                    -> INVALID, fix randomization
      2. Any guardrail breached          -> NO-SHIP
      3. Primary significant & positive  -> SHIP
      4. Not significant & underpowered  -> INCONCLUSIVE, extend test
      5. Not significant & well powered  -> HOLD (real null result)
      6. Primary significant & negative  -> NO-SHIP
    """
    rationale = []

    if srm_detected:
        rationale.append("SRM detected: control/treatment split doesn't match the intended "
                          "allocation. Fix randomization/logging before trusting anything else.")
        return {"verdict": "INVALID - FIX RANDOMIZATION", "rationale": rationale}

    breached = [v for v in guardrail_verdicts if v["breached"]]
    if breached:
        rationale += [v["rationale"] for v in breached]
        return {"verdict": "NO-SHIP", "rationale": rationale}

    rationale.append(
        f"Primary metric ({primary_result['metric']}): {primary_result['pct_lift']:+.1%} lift, "
        f"p={primary_result['p_value']:.4f}, 95% CI of absolute diff "
        f"[{primary_result['ci_95'][0]:.4f}, {primary_result['ci_95'][1]:.4f}], "
        f"achieved power={power:.1%}."
    )
    rationale += [v["rationale"] for v in guardrail_verdicts]

    if primary_result["p_value"] < 0.05 and primary_result["abs_lift"] > 0:
        rationale.append("Primary metric improved significantly, no guardrails breached.")
        return {"verdict": "SHIP", "rationale": rationale}

    if primary_result["p_value"] < 0.05 and primary_result["abs_lift"] < 0:
        rationale.append("Primary metric regressed significantly.")
        return {"verdict": "NO-SHIP", "rationale": rationale}

    if power < min_power:
        rationale.append(f"Not significant, and achieved power ({power:.1%}) is below the "
                          f"{min_power:.0%} convention -- inconclusive, not 'no effect'.")
        return {"verdict": "INCONCLUSIVE - EXTEND TEST / COLLECT MORE DATA", "rationale": rationale}

    rationale.append(f"Not significant, and the test was adequately powered ({power:.1%}) to "
                      "detect the observed effect size -- reasonable to conclude no real difference.")
    return {"verdict": "HOLD - NO SIGNIFICANT DIFFERENCE", "rationale": rationale}


# ---------------------------------------------------------------------------
# 8. MAIN: RUN THE FULL PIPELINE
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    control = engineer_metrics(load_and_clean("control_group.csv", "control"))
    treatment = engineer_metrics(load_and_clean("test_group.csv", "treatment"))

    print(f"Control days: {len(control)}, Treatment days: {len(treatment)}\n")

    # -- Randomization health check --
    srm = srm_check(len(control), len(treatment))
    print(f"SRM check: n_control={srm['n_control']}, n_treatment={srm['n_treatment']}, "
          f"chi2={srm['chi2']:.4f}, p_value={srm['p_value']:.4f}, "
          f"srm_detected={bool(srm['srm_detected'])}\n")

    # -- Significance tests across the full metric tree --
    results = {m: welch_ttest(control[m].values, treatment[m].values, m) for m in ALL_METRICS}

    pvals = [results[m]["p_value"] for m in ALL_METRICS]
    adj_p, reject = benjamini_hochberg(pvals)

    print(f"{'metric':<20}{'ctrl mean':>12}{'trt mean':>12}{'% lift':>10}"
          f"{'p-value':>10}{'BH p-adj':>10}{'sig?':>7}")
    for m, adj, sig in zip(ALL_METRICS, adj_p, reject):
        r = results[m]
        print(f"{m:<20}{r['control_mean']:>12.4f}{r['treatment_mean']:>12.4f}"
              f"{r['pct_lift']*100:>9.1f}%{r['p_value']:>10.4f}{adj:>10.4f}{str(bool(sig)):>7}")

    # -- Power analysis on the primary metric --
    primary = results[PRIMARY_METRIC]
    power = achieved_power(primary["cohens_d"], min(primary["n_control"], primary["n_treatment"]))
    n_needed = required_sample_size(primary["cohens_d"])
    mde = minimum_detectable_effect(min(primary["n_control"], primary["n_treatment"]))

    print(f"\nPrimary metric ({PRIMARY_METRIC}) power analysis:")
    print(f"  Cohen's d observed        : {primary['cohens_d']:.3f}")
    print(f"  Achieved power (n={primary['n_control']})    : {power:.1%}")
    print(f"  n/group needed for 80% power at this effect size : {n_needed:.0f}")
    print(f"  Minimum detectable effect at n={primary['n_control']}, 80% power   : {mde:.2f}")

    # -- Guardrail evaluation --
    print("\nGuardrail evaluation:")
    guardrail_verdicts = [evaluate_guardrail(results[m], d) for m, d in GUARDRAIL_METRICS.items()]
    for v in guardrail_verdicts:
        print(" ", v["rationale"])

    # -- Final decision --
    decision = make_decision(primary, guardrail_verdicts, power, srm["srm_detected"])
    print(f"\nDECISION: {decision['verdict']}")
    for r in decision["rationale"]:
        print(" -", r)
```

## 3. Full results (actual run against `control_group.csv` / `test_group.csv`)

```
Control days: 29, Treatment days: 30

SRM check: n_control=29, n_treatment=30, chi2=0.0169, p_value=0.8964, srm_detected=False

metric                 ctrl mean    trt mean    % lift   p-value  BH p-adj   sig?
conversion_rate           0.1148      0.0923    -19.6%    0.1428    0.2142  False
ctr                       0.0510      0.1024    101.0%    0.0003    0.0013   True
cart_rate                 0.2782      0.1579    -43.2%    0.0004    0.0013   True
purchase_from_cart        0.4572      0.6179     35.2%    0.0084    0.0169   True
cpa                       5.0523      5.8996     16.8%    0.1946    0.2335  False
cost_per_click            0.4949      0.4687     -5.3%    0.6193    0.6193  False

Primary metric (conversion_rate) power analysis:
  Cohen's d observed        : -0.391
  Achieved power (n=29)    : 31.0%
  n/group needed for 80% power at this effect size : 104
  Minimum detectable effect at n=29, 80% power   : 0.75

Guardrail evaluation:
  cpa moved +16.8% in the harmful direction but is NOT significant (p=0.1946) -- treated as noise.
  cost_per_click did not move meaningfully in the harmful direction.

DECISION: INCONCLUSIVE - EXTEND TEST / COLLECT MORE DATA
 - Primary metric (conversion_rate): -19.6% lift, p=0.1428, 95% CI of absolute diff [-0.0522, 0.0059], achieved power=31.0%.
 - cpa moved +16.8% in the harmful direction but is NOT significant (p=0.1946) -- treated as noise.
 - cost_per_click did not move meaningfully in the harmful direction.
 - Not significant, and achieved power (31.0%) is below the 80% convention -- inconclusive, not 'no effect'.
```

## 4. Interpretation

The redesigned funnel drove a large, statistically significant increase in **click-through
rate** (+101%) and **purchase-from-cart rate** (+35%), but **cart-add rate fell** (-43%),
and the **primary conversion-rate metric moved in the negative direction** (-19.6%, not
statistically significant).

Critically, this 30-day test only had **31% power** to detect the primary metric's effect
size — well below the 80% convention — and would have needed roughly **104 days per arm**
to reliably detect an effect this size. So "not significant" here means **inconclusive**,
not "no effect."

**Automated decision: `INCONCLUSIVE — EXTEND TEST / COLLECT MORE DATA`**

**Recommendation:** don't ship on this data alone. Either (a) extend the test to reach
adequate power on the primary metric, or (b) if the business wants to move faster,
consciously redefine the primary metric to `ctr` or `purchase_from_cart` — where the test
was clearly powered and clearly positive — but that's a metric-definition decision to make
*before* looking at more data, not after.

### Limitations
- Data is aggregated to the day level (29–30 observations per arm), not user-level, which
  caps statistical power and rules out a true user-level SRM check.
- A day-level design confounds the treatment effect with day-of-week/seasonality; a
  paired or time-series-aware test (e.g. difference-in-differences, CUPED) would be a
  natural refinement with real telemetry.
- The guardrail tolerance (10%) and FDR threshold (5%) are illustrative defaults — in a
  real rollout these should be set with stakeholders *before* the experiment runs, not
  chosen after seeing results.
