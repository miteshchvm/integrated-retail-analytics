# Integrated Retail Analytics for Store Optimization and Demand Forecasting

**Anomaly detection, segmentation, market-basket inference and weekly demand forecasting on 143 weeks of Walmart store-department sales**

*Module 8  ·  Advanced Machine Learning  ·  Project 97  ·  Project Report*

**Author:** Mitesh Chavan  
**Date:** December 2026  
**GitHub repository:** https://github.com/miteshchvm/integrated-retail-analytics  
**Presentation video:** Link to be added  
**Notebook:** `notebooks/Integrated_Retail_Analytics.ipynb` (executed)  
**Saved model:** `models/best_model.joblib`

---

## Contents

- Executive summary
- 1\. Business context and problem statement
- 2\. Data, provenance and quality
- 3\. Exploratory data analysis
- 4\. Time-series characterisation
- 5\. Preprocessing and feature engineering
- 6\. Anomaly detection and anomaly handling
- 7\. Store and department segmentation
- 8\. Market-basket / association analysis
- 9\. External factors and markdown effectiveness
- 10\. Demand forecasting
- 11\. Strategy and recommendations
- 12\. Limitations, challenges and future work
- 13\. Conclusion
- Appendix A. Reproducibility, repository and commands
- Appendix B. Metric definitions
- Appendix C. Repository contents

## Executive summary

This report covers an integrated retail analytics study on **421,570 weekly store–department sales records** from 45 stores and 81 departments over 143 weeks (2010-02-05 to 2012-10-26). The data is the Walmart retail dataset supplied with the course. The brief asks for anomaly detection, feature engineering, segmentation, market-basket inference, demand forecasting with external factors, and a practical strategy. I built all of them in one notebook, which produces the 34 figures, the result tables and the saved Random Forest model used here.

**Result in ordinary weeks.** A Random Forest (RF-3: 100 trees, depth 18, minimum leaf 10, 24 origin-safe features) forecasts 75,472 store–department–weeks in the 26-week holdout (2012-05-04 to 2012-10-26) with a **WMAE of $1,244**. Repeating last week's sales gives $1,652, so the model is 24.7% better. Repeating the same week last year (the seasonal-naive baseline) gives $1,781, and the model is 30.2% better than that. Holdout MAE is $1,223, WAPE 7.57% and R² 0.9866. Summed to the whole chain, MAPE is 1.82% with a bias of +0.13%, while repeating last year gives 2.50% at that level. The test weeks run from May to October 2012 and contain no Thanksgiving or Christmas.

**Result in the peak season.** In a separate backtest on November and December 2011 the same model **lost** to a simple rule. Its WMAE was $3,972, against $2,692 for repeating the same week last year, and it forecast Thanksgiving week 24% too low. I therefore recommend the model for ordinary weeks only. Thanksgiving to New Year should be planned from last year's weeks, adjusted for recent growth (Section 10.8).

Four other findings shape the recommendations:

1. **The holiday flag misses the peak.** The two largest weeks in the data are the pre-Christmas weeks ending 24 Dec 2010 ($80.9M, +58% vs adjacent weeks) and 23 Dec 2011 ($77.0M, +45%). Neither is flagged as a holiday. The week flagged as Christmas is the one after it, and it is among the weakest of the year (−25% to −35%). Anomaly rules and stock plans that rely on `IsHoliday` alone will focus on the wrong weeks.
2. **An anomaly detector has to know the calendar.** A robust z-score that ignores the calendar flags 4,415 rows, 60.9% of them in November–December, and its top dates are the pre-Christmas peaks. An Isolation Forest flags 2,608 rows, 95.6% of them in holiday weeks. A detector that compares each week with last year flags 1,564 rows (6.0 per 1,000 rows with a year of history) and is the best of the three at setting expected seasonal demand aside. It has a known flaw: its baseline creates false alarms in the week after Christmas (Section 6.1).
3. **External factors describe regions better than they predict weeks.** Local unemployment change is weakly associated with store sales growth (Spearman ρ = −0.31, p = 0.041, which would not survive a correction for several tests), and climate is linked to store format and December sales. Removing the external features from the forecast changes holdout WMAE by only +$4.4 (+0.35%). At store–department–week level, last week and last year carry most of the information.
4. **Cleaning the anomalies did not help the forecast.** Winsorizing the target raises holdout WMAE by $11.1. Excluding flagged anomalies changes it by −$3.5 (0.3%, within noise). The model therefore trains on the raw data, and the flags are used to decide which rows a person should look at.

**Table 1. Main results. WMAE weights holiday weeks 5x, and WAPE = Σ|error| / Σ|actual|.**

| Dimension | Result |
|---|---|
| Dataset | 421,570 rows · 45 stores · 81 departments · 143 weeks · 2010-02-05 to 2012-10-26 · $6.74B sales |
| Anomaly detection | D1 4,415 flags (60.9% Nov–Dec) · D2 1,564 flags (15.3% holiday) · D3 2,608 flags (95.6% holiday) |
| Store segmentation | k=4 · silhouette 0.19 (lowest of k = 2 to 8, chosen for planning use) · bootstrap ARI 0.55 · 10 flagship / 18 mainstream / 8 holiday-dependent / 9 small-efficient |
| Department segmentation | k=4 · 70 of 81 departments · silhouette 0.243 · ARI 0.737 |
| Market-basket inference | 6,435 store-week baskets · 2,278 pairs (support ≥ 5%) · top lift 3.20 (24↔33) · 49/50 top rules replicate on held-out stores, but the median lift falls from 2.18 to 1.14 within the same calendar week |
| Markdown analysis | $0.64 same-week sales per $1 markdown (SE $0.21 conventional, $0.26 clustered by store, $1.20 clustered by week, within R² 0.0041) · 33/69 department elasticities positive |
| Forecast model | Random Forest RF-3 · 24 origin-safe features · 185,611 training rows · 35.2 MB artifact |
| Test performance, May–Oct 2012 (no Thanksgiving or Christmas) | WMAE $1,244 · MAE $1,223 · RMSE $2,558 · WAPE 7.57% · R² 0.9866 |
| Improvement vs baselines, same weeks | −24.7% WMAE vs last value · −30.2% vs seasonal naive |
| Chain-level accuracy | MAPE 1.82% · bias +0.13% · worst week 5.94% · same week last year 2.50% MAPE |
| Peak-season backtest, Nov–Dec 2011 | Model WMAE $3,972 · same week last year $2,692 · last week $7,027 · Thanksgiving week −24.0%: the model loses in the peak |

**Scope.** This is a student analytics project on a public 2010–2012 dataset and not a production planning system. The holdout ends on 26 October 2012, so it contains Labor Day but no Thanksgiving and no pre-Christmas weeks. The accuracy above describes ordinary weeks only, and the separate 2011 backtest shows that the model is weak in the peak. Association rules are inferred from weekly store sales, because there are no customer baskets. Markdown effects are observational and say nothing certain about cause. The dataset carries no licence text and is used for coursework, with source and access date documented. Section 12 lists every limitation, and Section 11 describes the tests needed before any recommendation is scaled up.

## 1. Business context and problem statement

### 1.1 The retail problem

A retail chain plans at three horizons at once. For next week, store managers decide replenishment, staffing and promotions. For next quarter, category and supply-chain teams decide assortment, markdown calendars and peak-season stock. For next year, finance and real-estate teams compare store formats and decide where to invest. Each decision needs a different view of the same data: what is selling, where demand is changing, which weeks are exceptional, which stores behave alike, which departments move together, and how much outside conditions matter.

The dataset behind this project is a 45-store, 81-department chain observed weekly from **5 February 2010 to 26 October 2012**, which is 143 consecutive Fridays. It includes weekly sales per store and department, a holiday flag, store format and floor size, weekly temperature and fuel price, five markdown categories, and regional CPI and unemployment. It is the *Walmart Recruiting – Store Sales Forecasting* dataset from Kaggle, redistributed through the course's project data folder.

### 1.2 Objectives mapped to the brief

The brief defines eight components. Table 2 shows where each one is covered in this report.

**Table 2. Brief components and where they are addressed.**

| Brief component | What this project does | Report section |
|---|---|---|
| Anomaly detection in sales data | Three detectors (calendar-blind robust z, seasonal-adjusted robust z, Isolation Forest). Cause attribution. Handling policy tested by forecasting ablation | Section 6 |
| Time-based anomaly detection | Week-of-year profile, 13-week trend, ACF/PACF, holiday lift, seasonal-adjusted residuals | Sections 4, 6 |
| Preprocessing & feature engineering | Merges, structural markdown missingness, calendar/holiday features, store attributes, lags, rolling stats, external features, leakage rules | Sections 2, 5 |
| Customer segmentation | Store segmentation (45 stores, 11 features) and department segmentation (70 departments). Quality evaluation by silhouette/DB/CH, bootstrap ARI and Kruskal–Wallis | Section 7 |
| Market basket analysis | Store-week basket inference, 2,278 pair rules, triple rules, held-out-store validation, same-week check, residual co-movement | Section 8 |
| Demand forecasting | One-week-ahead, origin-safe Random Forest for 3,331 store–department series. Baselines, Ridge/HGB/RF comparison. 1/2/4-week direct horizons. Chain-level ETS/SARIMAX benchmarks. A separate Nov–Dec 2011 peak backtest | Section 10 |
| Impact of external factors | Cross-sectional and time-series tests for unemployment, CPI, fuel and temperature. Forecast ablation | Sections 9, 10 |
| Personalisation & strategy | Segment playbooks, ABC/XYZ inventory framework, markdown test plan, cross-sell bundles, operating cadence, implementation risks | Section 11 |

### 1.3 Scope, definitions and what is out of scope

- **Store** means one of 45 physical stores, **department** one of 81 anonymised merchandise departments, and **series** one store–department pair (3,331 in total).
- **Customer segmentation** here means grouping stores and departments by format and demand pattern. There are no customer identifiers, baskets or loyalty records, so the data cannot support a customer-level persona model. Section 11 explains what data would change that.
- **Market basket** is inferred from departments that have strong weeks in the same store. The rules are ideas for shelf and bundle tests and do not prove that customers buy the items together.
- **Forecasting** means weekly, store–department-level, origin-safe forecasts: every input is known at the start of the forecast week. I chose the final model on validation weeks before using the holdout. Other candidates and the ablations were also scored on the holdout for comparison, so it is not a perfectly untouched test.
- **Out of scope:** pricing optimisation, margin and profit modelling, assortment optimisation, online demand, causal inference of markdown ROI, and production deployment.

## 2. Data, provenance and quality

### 2.1 Source and provenance

The brief links a Google Drive folder (*Retail Datsets*) containing three CSV files. The folder was accessed on **21 December 2026** and the files were used as supplied:

**Table 3. Source files and local names.**

| File in course folder | Local file | Rows | Columns |
|---|---|---|---|
| `sales data-set.csv` | `data/train.csv` | 421,570 | Store, Dept, Date, Weekly_Sales, IsHoliday |
| `Features data set.csv` | `data/features.csv` | 8,190 | Store, Date, Temperature, Fuel_Price, MarkDown1–5, CPI, Unemployment, IsHoliday |
| `stores data-set.csv` | `data/stores.csv` | 45 | Store, Type, Size |

The data is the public **Walmart Recruiting – Store Sales Forecasting** dataset (Kaggle, 2014), redistributed by the course. Dates are `DD/MM/YYYY` and are parsed with `dayfirst=True` (the third row is 19/02/2010, which rules out month-first). The files come without an open-source licence text and are used here for coursework. For that reason the raw files are not published in the GitHub repository. `data/README.md` there gives the download links, the expected file names and the SHA-256 checksums. The feature table runs to 2013-07-26, 39 weeks beyond the last sales week (2012-10-26). Those future rows contain no sales and are never used for training.

### 2.2 Data-quality audit

I checked completeness, uniqueness, validity and coverage before any modelling. Table 4 summarises the audit, and the machine-readable version is `reports/results/data_quality_checks.csv`.

**Table 4. Data-quality audit (from the executed notebook).**

| Check | Result | Interpretation |
|---|---|---|
| Sales rows | 421,570 | one row per store-dept-week |
| Feature rows | 8,190 | 45 stores x 182 weeks |
| Store rows | 45 | one per store |
| Weeks with sales | 143 | 2010-02-05 -> 2012-10-26 (143 consecutive Fridays) |
| Feature-only future weeks | 39 | 2012-11-02 -> 2013-07-26; no sales, excluded from training |
| Stores | 45 | IDs 1-45 |
| Departments | 81 | IDs 1-99 with gaps; 70 carry >= $10k/week |
| Store-department series | 3,331 | not a full 45 x 81 grid |
| Duplicate (Store, Dept, Date) rows | 0 | none |
| Duplicate (Store, Date) feature rows | 0 | none |
| Negative Weekly_Sales rows | 1,285 (0.30%) | returns / reversals; retained as real values |
| Zero Weekly_Sales rows | 73 | no sales recorded in the week |
| Rows with any markdown (sales window) | 2,295 of 6,435 (35.7%) | all store-weeks from 2011-11-11 onward; missing before = no markdown programme |
| CPI / Unemployment missing in sales window | 0 | all 585 missing rows are future weeks after 2013-05-03 |
| Holiday weeks in sales window | 10 | Super Bowl, Labor Day, Thanksgiving, Christmas (2012 Christmas after data end) |

![Figure 1. Data coverage: (A) share of stores reporting any markdown by week, starting on 2011-11-11, (B) missing values by column across all 8,190 feature rows. The gaps follow the calendar and are not random.](figures/fig_01_data_coverage.png)

The audit leads to five points, and the second and fifth matter most for the rest of the work:

1. **The sales table is clean.** It has no duplicate keys and no missing target. The 421,570 rows form 3,331 store–department series over 143 consecutive Fridays. 10 weeks are flagged as holidays: Super Bowl, Labor Day, Thanksgiving and the post-Christmas week in 2010–2011, and the first two in 2012, because the data ends before Thanksgiving 2012.
2. **Missing markdowns have a structural cause.** All 2,295 store-weeks from 2011-11-11 to the end of the sales data have at least one markdown value (35.7% of sales-window store-weeks). Everything before is `NaN` because the markdown programme had not started. I filled these with zero and added a `markdown_era` flag. Imputing a mean would invent promotions that never happened.
3. **CPI and unemployment are missing only in the future.** All 585 missing rows belong to 13 feature-only weeks from 2013-05-03 onward, outside the sales window. There are 0 missing values inside the sales window.
4. **1,285 rows (0.3%) have negative sales.** These are returns and reversals concentrated in a few departments (for example Dept 47 and Dept 32), and another 73 rows are zero. They are valid accounting values, so I kept them. They are also the reason a log target does not fit.
5. **The holiday flag does not mark the peak.** The `IsHoliday` "Christmas" flag falls on the week after Christmas. Section 3 shows why this changes how anomaly detection, WMAE weighting and peak-season planning should be read.

## 3. Exploratory data analysis

The charts follow the decisions they inform: what demand looks like over time, which weeks are exceptional, how store formats differ, and how concentrated sales are.

### 3.1 The chain over time: the peak weeks are not the holiday weeks

![Figure 2. Weekly chain sales, 143 weeks. The Thanksgiving and pre-Christmas weeks stand out, and the flagged ‘Christmas’ weeks are post-Christmas dips. Sales over the 143 weeks total ~$6.74B.](figures/fig_02_weekly_chain_sales.png)

The chain sells roughly $46–48M in a typical week (mean $47.1M). The two largest weeks in the dataset are not flagged as holidays:

- **Pre-Christmas weeks:** the week ending 24 Dec 2010 sold $80.9M (+58.3% vs adjacent weeks) and the week ending 23 Dec 2011 sold $77.0M (+45.1%). Neither carries `IsHoliday = TRUE`.
- **Thanksgiving weeks**, which include Black Friday, rose 38.5% in 2010 and 39.0% in 2011. These are flagged.
- **The week flagged as Christmas comes after it.** The week ending 31 Dec 2010 was -34.6% against its neighbours, and the week ending 30 Dec 2011 was -24.5%. Shopping is already done by then.

This matters for everything that follows. The calendar features (week of year and 52-week lags) let the model learn the pre-Christmas ramp. The official WMAE metric is a different matter: it gives flagged holiday weeks a 5x weight, so it puts extra weight on the dip after Christmas and none on the peak before it. Any holiday analysis that uses only `IsHoliday` misses the biggest weeks of the year. I return to this in the anomaly section, where calendar-blind rules flag the peak weeks, and in the strategy, where stock is planned for the weeks before Christmas.

### 3.2 Monthly seasonality and holiday effects

![Figure 3. Seasonality index: average weekly chain sales by month divided by the 2010–2011 average week. December (1.22) and November (1.09) carry the pre-Christmas and Thanksgiving ramp, and January (0.86) is the trough.](figures/fig_03_monthly_seasonality.png)

December is the strongest month (index 1.22, driven by the ramp in weeks 49 to 51) and January the weakest (0.86). November is raised by Thanksgiving, and every other month sits within 7% of the average week. The swing from December to January is the largest predictable seasonal effect in the chain, which is why calendar features and 52-week lags matter so much in Section 10.

![Figure 4. Holiday effects: (A) chain-level lift vs adjacent weeks for each flagged holiday, (B) median vs mean store–department lift. A few gift departments and very small series pull the mean away from the median, which is why anomalies are judged on medians.](figures/fig_04_holiday_lift.png)

**Table 5. Holiday lift for the ten flagged holiday weeks (chain level and store–department distribution).**

| Holiday week | Chain sales | Chain lift | Median store–dept lift | Mean store–dept lift |
|---|---|---|---|---|
| 12 Feb 2010 | $48.3M | -1.4% | -1.2% | +12.6% |
| 10 Sep 2010 | $45.6M | +1.1% | +0.1% | +3.7% |
| 26 Nov 2010 | $65.8M | +38.5% | +13.2% | +37.1% |
| 31 Dec 2010 | $40.4M | -34.6% | -31.7% | -30.8% |
| 11 Feb 2011 | $47.3M | -0.2% | -1.1% | -1.5% |
| 09 Sep 2011 | $46.8M | +4.9% | +3.0% | +7.4% |
| 25 Nov 2011 | $66.6M | +39.0% | +13.0% | +46.8% |
| 30 Dec 2011 | $46.0M | -24.5% | -23.3% | -23.2% |
| 10 Feb 2012 | $50.0M | +3.9% | +4.2% | +7.7% |
| 07 Sep 2012 | $48.3M | +5.8% | +3.6% | +11.8% |

**Definition.** Holiday lift compares a week with the average of the week before and the week after. For stores, the reported lift is the mean over the ten flagged weeks. For departments (Section 7.3) it is defined differently: average sales in the ten flagged weeks against all other weeks.

The chain-level effects are large and easy to see: Thanksgiving +38.5%/+39.0%, post-Christmas −34.6%/−24.5%, Labor Day +1.1% to +5.8%, Super Bowl −1.4% to +3.9%. At store–department level the mean is much noisier than the median. On 25 Nov 2011 the mean is +46.8% and the median +13.0%, because a few gift and seasonal series multiply their sales and ratios explode for very small series. The lesson for anomaly detection is that a calendar-blind detector will label real Black Friday and pre-Christmas spikes as anomalies, and that averages of percentage lifts can mislead.

### 3.3 Sales distribution, store formats and concentration

![Figure 5. (A) Weekly sales per store–department on a log scale: median $7,612, mean $15,981, right-skewed. (B) Store-week totals by format: Type A/C medians differ by roughly 4x.](figures/fig_05_sales_distribution.png)

![Figure 6. Store size vs average weekly sales by format. Size explains most scale differences (Pearson r = 0.85), which is why size must not dominate segmentation.](figures/fig_06_store_format.png)

Sales are heavily right-skewed. Median store–department weekly sales are $7,612, the mean is $15,981, and the largest row reaches $693,099. Formats A (22 stores, ~177k sq ft average), B (17 stores, ~101k sq ft) and C (6 stores, ~41k sq ft) explain most of the scale, and store size correlates r = 0.85 with average weekly sales. Size is useful for forecasting the level of sales. In a segmentation it would dominate every cluster, so Section 7 combines scale with efficiency, growth, volatility, seasonality, markdown intensity and the local labour market.

![Figure 7. Top 12 departments by total sales. The top 12 account for ~51% of chain sales and Department 92 alone for ~7%.](figures/fig_07_top_departments.png)

Demand is concentrated. The top 12 departments account for ~51.3% of chain sales, and Department 92 alone for ~7%. Store totals range from $37.2M to $301.4M over 143 weeks, an 8x spread. The largest departments also dominate the absolute forecast error (Section 10.6), so service-level targets should follow department value instead of being the same everywhere.

### 3.4 Correlations between variables

![Figure 8. Pearson correlations at store-week level for the markdown-programme weeks (November 2011 to October 2012).](figures/fig_33_raw_correlation_heatmap.png)

Only store size has a strong linear link with store-week sales (r = 0.81). Total markdown shows 0.44, which Section 9.2 traces mostly to timing: markdowns are given in busy weeks. Temperature, fuel price, CPI and unemployment are all between −0.10 and −0.04.

![Figure 9. Pair plot of the 45 store averages, coloured by store format.](figures/fig_34_pairplot.png)

The pair plot adds the shapes. Sales rise with size, and the formats overlap at the edges. Within a format, no external variable shows a clear slope against sales. CPI splits into two groups, near 130 and above 180, which reflects regional price levels and not inflation.

## 4. Time-series characterisation

### 4.1 Week-of-year profile and trend, and why not STL

With 143 weeks, or 2.75 annual cycles, a 52-week STL decomposition is unreliable. I tested it. The seasonal component absorbed the level difference between years (seasonal half-amplitude ≈ $21M), the trend collapsed to a near-flat $47–48.5M line, and 29 residual "anomalies" clustered across 2011. That is a side effect of too few cycles and not a finding. I used a fixed week-of-year profile estimated from the two complete years (2010–2011) plus a 13-week centred moving average for the trend. Both are stable and easy to explain to a planner.

![Figure 10. (A) Week-of-year seasonal profile (2010–2011 average): week 51 = $79.0M, week 47 = $66.2M, week 52 = $43.2M, weeks 1–4 ≈ $40–41M. (B) Same weeks across years: 2011 ran above 2010, and 2012 tracked 2011.](figures/fig_08_week_of_year_profile.png)

- **Week 51 (pre-Christmas) averages $79.0M**, the strongest week and ~67% above the average week. Week 47 (Thanksgiving) averages $66.2M, and weeks 49–50 build the ramp.
- **Week 52 (flagged, after Christmas) averages $43.2M.** Weeks 1–4 are the weakest of the year ($39.6M at week 4).
- **The trend is almost flat.** The 13-week moving average starts at $46.4M and ends at $46.3M (range $43.8M–$52.4M, highest around December–January). Sales move with the season, and there is no strong long-term growth.
- **Growth on matched weeks is small.** In weeks 1–43, 2012 ran 2.57% above 2011, and 2011 ran above 2010. The 52-week lags and week-of-year terms give the forecast this level information.

### 4.2 Autocorrelation and differencing

![Figure 11. ACF/PACF of weekly chain sales and first differences. Levels show moderate short-run persistence (lag 1 = 0.34) and a clear annual echo (lag 52 = 0.48). After differencing, lag 1 is −0.41 and lag 4 is +0.38.](figures/fig_09_acf_pacf.png)

Weekly levels show moderate short-run persistence (lag-1 autocorrelation 0.337) and a clear annual echo at lag 52 (0.479). After first differencing, lag 1 turns strongly negative (-0.412) and lag 4 is positive (0.381, consistent with Easter timing). This is what I would expect from a seasonal business that returns to its usual level after a jump. It supports a yearly seasonal structure in the chain-level models (Holt-Winters and SARIMAX, period 52) and the 52- and 53-week lags in the machine-learning features. It also means that a random train/test split would put the same seasonal cycle in both folds, so all evaluation in this project is chronological.

### 4.3 External drivers over time

![Figure 12. External drivers: CPI rises steadily, unemployment falls as the recovery takes hold, fuel climbs to about $4 by April 2012, temperature follows a strong annual cycle.](figures/fig_10_external_factors.png)

The lines are averages over the 45 stores. In the sales window CPI rises from about 168 to 177, unemployment falls from about 8.6% to 7.0%, fuel climbs from about $2.70 to a high of $4.00 a gallon in April 2012, and temperature is strongly seasonal. The series are regional. Stores differ from each other in the same week, so the series can describe where a store trades. They move slowly, so they cannot explain week-to-week spikes. I use them as background for segmentation and store growth, and as slow-moving level information for the whole chain. Section 9 tests both uses.

## 5. Preprocessing and feature engineering

### 5.1 Design principles and leakage rules

1. **Never use information that is not available at forecast time.** Every lag and rolling feature for target week *t* uses sales strictly before *t*. Current-week markdowns and macro variables belong to the target week, so the main model (F1) uses lagged values and can run at the start of the week with data already in hand. Section 10 tests the full-information variant (F2).
2. **Treat structural gaps as information.** A missing markdown means "no promotion", which is different from "unknown". I fill zeros and keep a `markdown_era` flag (from 2011-11-11).
3. **Give the model the calendar in several forms.** Week of year, month, sin/cos annual terms, `IsHoliday` and a holiday-type label let trees separate Thanksgiving, Labor Day, Super Bowl and the post-Christmas week without hand-coded effects.
4. **Describe each store by format and size, and keep its ID.** Store and department IDs let trees learn department-specific levels, while `Size` and `Type` describe format. The lags already encode each series' own level, so a separate store average is unnecessary and would risk leakage.

### 5.2 Preprocessing decisions

**Table 6. Preprocessing steps and rationale.**

| Step | Treatment | Reason |
|---|---|---|
| Merge sales × features × stores | Left joins on (Store, Date) and Store. Row count asserted unchanged | Feature table has future rows. Sales drives the frame |
| Markdown missing values | Fill 0. Add markdown_era flag (from 2011-11-11) | Missing = no markdown programme. Zero is economically correct |
| CPI / unemployment missing | None inside the sales window. The 13 future-only weeks are not used | Verified in Section 2 |
| Duplicates / invalid rows | None found. Negative sales retained | Returns are real values. Log target avoided |
| Target | Raw Weekly_Sales (no log) | Log undefined for 1,358 non-positive rows |
| Lags and rolling stats | lag_1..4, lag_52, lag_53. Rolling mean 4/13, SD 13, all shifted before target | Level, momentum and annual seasonality without leakage |
| Holiday | IsHoliday, holiday_type (Super Bowl / Labor Day / Thanksgiving / Christmas), week sin/cos | Effects differ by holiday and week |
| Markdown | MarkDown1..5, total_markdown, lagged total | Promotions are planned. Current and lagged versions tested |
| External | Temperature, fuel, CPI, unemployment (current and lagged) | Economic and weather context |

The modelling frame has 421,570 rows and 40 columns, and 261,083 rows (61.9%) have a 52-week history. The earliest such week is 2011-02-04, so the lag models train on 185,611 rows whose target weeks run from February 2011 to April 2012. That is 65 weeks and one Christmas. A 52-row lag is not exactly 52 weeks old in 5.6% of holdout rows, because some series have missing weeks. It is always in the past, so this adds noise and not leakage.

### 5.3 Feature groups

**Table 7. Feature groups, availability and role in the main model.**

| Group | Feature(s) | Definition | When available | Usage in F1 |
|---|---|---|---|---|
| Calendar | week, month, quarter, week_sin, week_cos | Week-of-year and annual Fourier terms | Known in advance | Origin-safe |
| Calendar | IsHoliday, holiday_type | Holiday flag and type (Super Bowl / Labor Day / Thanksgiving / Christmas) | Known in advance | Origin-safe |
| Store format | Size, Type, Store, Dept | Floor area, format, store ID and department ID | Known in advance | Origin-safe |
| Autoregressive | lag_1, lag_2, lag_3, lag_4 | Sales 1-4 weeks before the target week | Observed history | Origin-safe |
| Autoregressive | lag_52, lag_53 | Sales 52 and 53 weeks before the target week (annual echo) | Observed history | Origin-safe |
| Autoregressive | roll_mean_4, roll_mean_13, roll_std_13 | Rolling mean (4 and 13 weeks) and SD (13 weeks) ending the week before target | Observed history | Origin-safe |
| Markdown | MarkDown1..5, total_markdown | Same-week markdown spend by category and total | Promotion calendar | Target-week only |
| Markdown | total_markdown_lag1 | Total markdown one week before target | Observed history | Origin-safe |
| External | Temperature, Fuel_Price, CPI, Unemployment | Same-week weather and economic indicators | Weather forecast / macro release (CPI & unemployment published with a lag) | Target-week only |
| External | Temperature_lag1, Fuel_Price_lag1, CPI_lag1, Unemployment_lag1 | Lagged external indicators (one week before target) | Observed history | Origin-safe |

### 5.4 Which features correlate with sales?

![Figure 13. Correlation of candidate features with weekly sales (training window, rows with 52-week history). Same week last year (0.98) and last week (0.95) dominate.](figures/fig_11_feature_correlation.png)

The strongest signals are the same week last year (`lag_52`, r = 0.98) and last week (`lag_1`, r = 0.95), followed by the rolling averages (0.95–0.96). Store size has a moderate linear correlation. Markdowns (0.07), CPI (-0.02) and unemployment (-0.03) are almost uncorrelated with sales in levels. One reason is that their relationship is non-linear and seasonal. Another is that markdowns are concentrated in busy weeks, a confound that Section 9 addresses. This is why I used a tree ensemble for the forecast and judged external features by ablation instead of correlation.

## 6. Anomaly detection and anomaly handling

### 6.1 Three detectors and what each one calls unusual

A retail anomaly is a store–department–week whose sales are far from what the store's own history and the calendar would predict. There are three very different kinds: real demand events (Black Friday, pre-Christmas, clearance), data or accounting effects (returns, reversals, closed departments), and unexplained deviations (a sudden collapse in an otherwise stable series). A simple "delete rows beyond 3 SD" rule removes the Black Friday spikes and damages the forecast. I compared three detectors:

- **D1, calendar-blind robust z-score:** median and MAD per store–department series, |z| > 8. It is simple and common, and I included it to show how it fails.
- **D2, seasonal-adjusted robust z-score:** residual of `log(sales / mean(lag_52, lag_53))` around the series' own median, scaled by its MAD, with a materiality floor (|z| > 4 and |log ratio − median| > 0.5). The floor stops series with a very small MAD from flagging a 3% move.
- **D3, Isolation Forest:** 200 trees, contamination 1%, on sales level, YoY ratio, markdown spend, holiday flag, store, department and week. The holiday flag and the week are inputs, so a high holiday share in its flags is partly expected.

![Figure 14. (A) Anomaly flags per week (4-week average), (B) anomaly rate by holiday vs non-holiday group. D1 and D3 spike around November–December, while D2 rises much less.](figures/fig_12_anomaly_counts.png)

**Table 8. Anomaly detector comparison. Baseline: 6.6% of rows with a seasonal base are flagged holiday weeks and 12.7% fall in Nov–Dec.**

| Detector | Flags | Rate per 1,000 | Holiday share | Nov–Dec share | Overlap with D2 |
|---|---|---|---|---|---|
| D1 calendar-blind robust z (/z/>8) | 4,415 | 10.5 | 16.7% | 60.9% | 2.8% |
| D2 seasonal-adjusted robust z (/z/>4, /delta/>0.5) | 1,564 | 3.7 | 15.3% | 21.5% | 100.0% |
| D3 Isolation Forest (contamination 1%) | 2,608 | 10.0 | 95.6% | 81.2% | 4.7% |

**What the comparison shows.** D1 flags 4,415 rows. 60.9% fall in November–December (baseline 12.7%) and 16.7% in flagged holiday weeks (baseline 6.6%). Its top dates are the pre-Christmas weeks of 24 Dec 2010 (656 flags) and 23 Dec 2011 (597 flags), which are the largest and most predictable demand weeks of the year. D3 flags 2,608 rows, 95.6% of them in holiday weeks (84 flags per 1,000 holiday rows vs 0.3 per 1,000 non-holiday rows), so the Isolation Forest mostly rediscovers the calendar. D2 flags 1,564 rows. That is 3.7 per 1,000 of all rows, or 6.0 per 1,000 of the rows with a year of history, the only ones it can score. Its holiday share falls to 15.3% and its Nov–Dec share to 21.5%, about twice the 10.0% share of those weeks among the rows it can score.

**A flaw in D2.** Its largest cluster is 30 December 2011, with 150 flags. In 112 of them sales were *higher* than in the same week a year earlier. The baseline averages lag 52 (31 December 2010) with lag 53 (24 December 2010, the Christmas peak), so a normal week looks like a collapse. In Store 10, Department 7, for example, sales were $90,747 against $61,732 a year earlier, but the baseline was $234,360. A baseline of lag 52 alone gives 1,479 flags, of which 874 are the same.

**All three detectors are retrospective.** Each series' median and MAD use all 143 weeks, so a flag in 2011 uses information from 2012. That is acceptable for a review of the past. With training weeks only, D2 raises 1,196 training-period flags instead of 1,319, and 969 are the same. A live alarm would need statistics that use only the past.

> **What I take from this:** In retail, an unusual week is often a good week. A detector must first separate expected calendar demand from unexpected deviations, or it will send planners to investigate the busiest weeks of the year. I use D2 as the working rule and D3 as a second signal. D1 stays in the comparison only as a warning.

### 6.2 Examples and cause attribution

![Figure 15. Two of the largest positive-sales D2 anomalies: a sharp upward YoY deviation (left) and a collapse (right), with the series median and D2 flags. A planner should inspect events like these.](figures/fig_13_anomaly_examples.png)

The examples and the top-cases table show positive-sales anomalies only, because returns and zero rows are already covered in the cause table. One row per series is kept so that a single recurring pattern does not fill the table.

![Figure 16. (A) What explains the 1,564 D2 anomalies: 67.1% unexplained, 15.1% holiday, 12.4% heavy markdown, 2.9% returns/zero, 2.5% low-volume. (B) Holiday-week share of each detector's flags versus the 6.6% baseline.](figures/fig_14_anomaly_causes.png)

**Table 9. Cause attribution for the 1,564 D2 anomalies.**

| Cause | Anomalies | Share |
|---|---|---|
| Unexplained deviation | 1,050 | 67.1% |
| Holiday week | 236 | 15.1% |
| Heavy markdown week | 194 | 12.4% |
| Returns / zero sales | 45 | 2.9% |
| Low-volume series | 39 | 2.5% |

**Table 10. Largest D2 anomaly cases (positive-sales, one per series).**

| Store | Dept | Week | Sales | Seasonal base | YoY ratio | Cause |
|---|---|---|---|---|---|---|
| 18 | 98 | 2011-04-15 | $17 | $581 | 0.03 | Unexplained deviation |
| 16 | 80 | 2011-08-12 | $3 | $34 | 0.08 | Low-volume series |
| 22 | 94 | 2011-06-10 | $2,440 | $3 | 711.23 | Unexplained deviation |
| 17 | 49 | 2012-08-31 | $70 | $3 | 23.47 | Low-volume series |
| 18 | 91 | 2011-09-30 | $68 | $6,620 | 0.01 | Unexplained deviation |
| 35 | 54 | 2012-02-03 | $53 | $4 | 13.62 | Heavy markdown week |
| 45 | 49 | 2012-06-22 | $20 | $6 | 3.08 | Low-volume series |
| 43 | 72 | 2012-06-22 | $27 | $376 | 0.07 | Low-volume series |
| 5 | 49 | 2012-09-28 | $66 | $3 | 22.22 | Low-volume series |
| 18 | 97 | 2011-08-19 | $79 | $4,565 | 0.02 | Unexplained deviation |

About two-thirds of D2 anomalies are unexplained, and these are the ones a planner should check first. Holiday weeks (15.1%), heavy-markdown weeks (12.4%), returns or zero sales (2.9%) and low-volume series (2.5%) account for the rest. D2 still flags some holiday rows. In those weeks sales moved sharply away from the same week a year earlier, and it rarely flags the routine pre-Christmas ramp. The 30 December 2011 cluster is an effect of the baseline, as explained above.

### 6.3 Anomaly-handling policy and evidence

The brief asks for "anomaly handling strategies to clean the data for further analysis". The evidence here speaks against deleting rows, so the policy is:

- **Keep every row**, including holidays, returns and low-volume series. Deleting or capping them is a modelling choice and the data does not require it.
- **Attach the D2 flag** as an indicator, so later analysis can inspect or exclude anomalies without losing data.
- **Use medians, IQRs and MAD** for store and department profiles, so series with many anomalies do not distort segment averages.
- **Test whether cleaning helps the forecast.** Winsorizing the non-holiday upper tail (median + 8·MAD, 3,638 rows, 0.86%) raises holdout WMAE by $11.1. Excluding the 1,564 D2-flagged rows changes it by −$3.5 (0.3%, within noise). Neither justifies discarding data. Two cautions apply. First, 47% of the capped rows fall in the two weeks before Christmas, a cost that this May–October holdout cannot show. Second, the caps use full-series medians, a small look-ahead that would favour the capped variant, which still did not win.
- **Send unexplained deviations to a person** with the seasonal baseline, markdown context and recent history attached. Do not overwrite the values silently.

## 7. Store and department segmentation

### 7.1 Store features and clustering design

Clustering stores on sales volume alone just rediscovers store size. I combined four themes across 11 standardised features. **Scale and productivity** covers average weekly sales, sales per 1,000 sq ft, department count and department concentration (HHI). **Momentum** is sales growth from 2011 to 2012 on matched weeks 1–43. **Demand shape** covers weekly CV, mean holiday lift and the December index. **Promotion and local economy** covers markdown spend per $1M sales, average unemployment, and the change in average unemployment from weeks 1–43 of 2011 to 2012.

I compared K-Means, Ward hierarchical clustering and a diagonal Gaussian mixture across k = 2–8 with silhouette, Davies–Bouldin and Calinski–Harabasz. Stability was checked with 30 bootstrap resamples of 80% of stores (adjusted Rand index, ARI).

**Table 11. Store k-selection (K-Means, k = 2–8).**

| k | Silhouette | Davies–Bouldin | Calinski–Harabasz | Cluster sizes |
|---|---|---|---|---|
| 2 | 0.436 | 0.974 | 27.6 | 36/9 |
| 3 | 0.257 | 1.435 | 19.5 | 8/9/28 |
| 4 | 0.194 | 1.479 | 16.5 | 10/18/9/8 |
| 5 | 0.232 | 1.197 | 15.3 | 10/20/9/4/2 |
| 6 | 0.216 | 1.109 | 14.6 | 18/1/8/2/6/10 |
| 7 | 0.216 | 1.048 | 13.5 | 8/5/17/2/1/10/2 |
| 8 | 0.220 | 1.145 | 13.9 | 4/10/8/1/4/12/2/4 |

**Table 12. Algorithm comparison (silhouette) and bootstrap stability of K-Means.**

| k | K-Means | Ward | Gaussian mixture | Bootstrap ARI (mean ± SD) |
|---|---|---|---|---|
| 3 | 0.257 | 0.215 | 0.268 | 0.555 ± 0.245 |
| 4 | 0.194 | 0.234 | 0.190 | 0.554 ± 0.192 |
| 5 | 0.232 | 0.223 | 0.226 | 0.629 ± 0.182 |

**Choosing k.** Silhouette is highest at k = 2 (0.436), but that split only separates large stores from everyone else, which is too coarse for separate playbooks. k = 5 looks better on paper (silhouette 0.23, bootstrap ARI 0.629) but splits off a 2-store and a 4-store cluster, too small to manage separately. I chose **K-Means with k = 4**. Its silhouette is 0.194, the lowest of every k from 2 to 8, so the statistics alone would not pick it. The reasons are practical: balanced groups (10 / 18 / 9 / 8 stores), bootstrap ARI 0.554, and four clearly different business profiles. Ward clustering scores slightly higher on silhouette at k = 4 (0.23 vs 0.19), but I kept K-Means because its groups are balanced and easier to plan for.

**How good are the segments?** The brief asks for a quality evaluation. I looked at homogeneity (silhouette, DB = 1.479, CH = 16.5), stability (bootstrap ARI) and business differences (Kruskal–Wallis below). The groups are planning units and not natural clusters. When two feature definitions are changed (markdown measured in programme weeks only, unemployment on matched weeks), the flagship group merges with most of the mainstream group and 17 of the 45 stores change segment (ARI 0.44).

![Figure 17. Store segments in PCA space (PC1 44.8% + PC2 13.8% of variance). PC1 is scale/efficiency and PC2 separates seasonal, markdown-heavy stores from stable everyday formats.](figures/fig_15_store_segments_pca.png)

![Figure 18. Store segment profiles (segment means vs the 45-store average, in standard deviations).](figures/fig_16_store_segment_profiles.png)

![Figure 19. Share of chain sales by store segment over time: holiday-dependent stores expand in November–December.](figures/fig_17_store_segment_trends.png)

### 7.2 Store segments and profiles

**Table 13. Store segment profiles (means). Growth is matched-week 2012 vs 2011. Markdown is per $1M of weekly sales, averaged over all 182 feature weeks. In the programme weeks only, markdown is 1.4%, 1.9%, 2.3% and 0.6% of sales in the same order.**

| Segment | Stores | Size (sq ft) | Weekly sales | Sales / 1k sq ft | Growth | CV | Holiday lift | Markdown / $1M | Unemp. |
|---|---|---|---|---|---|---|---|---|---|
| Flagship anchors | 10 | 183k | $1.83M | $10.3k | +1.9% | 0.14 | +2.6% | $7.3k | 7.0% |
| Mainstream mid-market | 18 | 150k | $1.00M | $6.9k | +3.8% | 0.13 | +3.3% | $9.7k | 7.3% |
| Holiday-dependent value stores | 8 | 121k | $0.85M | $7.2k | +1.4% | 0.18 | +8.5% | $11.8k | 9.5% |
| Small efficient everyday stores | 9 | 40k | $0.43M | $10.7k | +3.8% | 0.09 | -0.3% | $3.0k | 8.3% |

**Table 14. Kruskal–Wallis tests: do the four store segments differ on each profiling variable?**

| Feature | Kruskal–Wallis H | p-value | Interpretation |
|---|---|---|---|
| Avg weekly sales | 31.6 | <0.0001 | Significant |
| Sales per 1,000 sq ft | 22.4 | <0.0001 | Significant |
| Matched-wk growth 2012 vs 2011 (%) | 2.2 | 0.5217 | Not significant |
| Weekly sales CV | 21.8 | <0.0001 | Significant |
| Holiday lift (%) | 19.9 | 0.0002 | Significant |
| Markdown per $1M sales | 32.5 | <0.0001 | Significant |
| Avg unemployment (%) | 11.6 | 0.0087 | Significant |

**Reading the segments:**

- **Flagship anchors (10 stores)** are the largest stores (~183k sq ft, ~$1.83M/week). They have a sales density of ~$10.3k per 1,000 sq ft, +1.9% matched growth, low markdown for their scale (~$7.3k per $1M), the lowest local unemployment (7.0%) and a holiday lift of 2.6%.
- **Mainstream mid-market (18 stores)** averages ~150k sq ft and ~$1.00M/week. It has the lowest sales density (~$6.9k per 1,000 sq ft), the strongest growth (+3.8%, tied with the small format) and ~$9.7k markdown per $1M.
- **Holiday-dependent value stores (8 stores)** average ~121k sq ft and ~$0.85M/week. They have the highest holiday lift (+8.5%), the highest markdown intensity (~$11.8k per $1M), the most volatile sales (CV 0.18), the highest local unemployment (9.5%) and the slowest growth (+1.4%). Seven of the eight are Type B.
- **Small efficient everyday stores (9 stores)** average ~40k sq ft and ~$0.43M/week. They have the highest sales density (~$10.7k per 1,000 sq ft), the lowest volatility (CV 0.09), no December lift (0.99), the lowest markdown (~$3.0k per $1M) and +3.8% growth. Six of the nine are Type C.

Kruskal–Wallis tests show that the segments differ on weekly sales, sales density, volatility, holiday lift, markdown intensity and local unemployment (all p ≤ 0.01). They do not differ on matched-week growth (p = 0.52). Growth is similar across formats, so it is a useful store KPI but a weak way to separate stores. The tests are generous, because the same variables built the clusters. The bootstrap ARI of 0.55 says the assignment is soft at the boundaries, particularly between mainstream and flagship, so the segments should support a decision and not make it.

### 7.3 Department segmentation

I limited department clustering to the 70 departments with at least $10k average weekly sales and at least 20 stores. The 11 excluded departments (39, 43, 45, 47, 50, 51, 54, 65, 77, 78, 99) are tiny, negative or single-store lines and together make up ~0.2% of sales. The features are log volume, weekly CV, December and November index, holiday lift, markdown co-movement (correlation of department-week sales with markdown spend since the programme started) and matched-week growth. They are winsorised at the 2nd/98th percentile to limit the influence of extreme seasonal lines.

**Table 15. Department k-selection (K-Means) and chosen k = 4.**

| k | Silhouette | Davies–Bouldin | Calinski–Harabasz | Cluster sizes |
|---|---|---|---|---|
| 2 | 0.541 | 0.890 | 38.9 | 7/63 |
| 3 | 0.228 | 1.415 | 31.2 | 35/7/28 |
| 4 | 0.243 | 1.237 | 27.6 | 28/35/2/5 |
| 5 | 0.213 | 1.182 | 26.9 | 17/20/2/26/5 |
| 6 | 0.251 | 1.040 | 26.4 | 21/5/13/2/27/2 |
| 7 | 0.257 | 1.130 | 26.0 | 3/11/5/13/2/25/11 |

**Table 16. Department segment profiles. `avg_weekly_total` is the department's average weekly chain-wide sales.**

| Segment | Depts | Avg weekly total | Share of sales | CV | Dec index | Holiday lift | MD corr. | Growth |
|---|---|---|---|---|---|---|---|---|
| Everyday core | 35 | $1.02M | 76.1% | 0.20 | 1.05 | -4.1% | -0.08 | +2.7% |
| Holiday & gift seasonal | 5 | $0.96M | 10.2% | 0.62 | 2.22 | +66.2% | +0.28 | -6.4% |
| Seasonal & promo mid-tier | 28 | $0.22M | 12.9% | 0.28 | 1.43 | +11.2% | +0.09 | +2.2% |
| Extreme seasonal / clearance | 2 | $0.14M | 0.6% | 1.44 | 4.73 | +104.8% | +0.16 | -6.7% |

![Figure 20. (A) Department demand shapes: December index vs holiday lift, bubble = average weekly sales. (B) Department segment profiles (z-scores).](figures/fig_18_dept_segments.png)

**Reading the department segments:**

- **Everyday core** (35 departments, 76.14% of chain sales) is stable across the year (CV 0.20), with a slightly negative holiday lift (-4.1%) and slightly negative markdown co-movement. These departments should never run out of stock.
- **Holiday & gift seasonal** (5 departments: 5, 6, 7, 55, 72, 10.17% of sales) has December sales ~2.2x its average, +66% holiday lift and the highest markdown co-movement (+0.28). That lift is the average of the ten flagged weeks against all other weeks, capped at the 2nd and 98th percentile. In the two Thanksgiving weeks alone these departments sell about three to five times a normal week, so peak-season stock and staffing matter most here.
- **Seasonal & promo mid-tier** (28 departments, 12.91% of sales) has a milder peak (+11% holiday lift, 1.43 December index) and a modest positive markdown co-movement.
- **Extreme seasonal / clearance** (departments 18 and 59, 0.6% of sales) has a December index of 4.7 and +105% holiday lift, both capped at the 98th percentile. The volume is tiny and highly concentrated, so these lines suit clearance or pop-up space better than everyday shelves.

All separability tests give p < 0.001. The k = 4 solution has silhouette 0.243 and bootstrap ARI 0.737. The k = 2 split has a higher silhouette (0.54) but only isolates 7 departments, which is not useful for planning.

## 8. Market-basket / association analysis

### 8.1 The constraint and the inference strategy

The dataset contains **no customer transactions**, only weekly sales by store and department. A literal market-basket analysis, meaning which products are bought together in one visit, is therefore impossible. The brief acknowledges this and asks for product associations to be inferred from sales data.

I defined a **store-week basket**. For each of the 6,435 store-weeks, a department is in the basket if its sales that week exceed its own 70th percentile in that store, so it is having an above-normal week. This picks up what sells strongly at the same time, removes permanent differences in store size, and gives an average basket of 19.7 departments. I then mined pairwise association rules with the standard measures: **support** (share of store-weeks where both are in the basket), **confidence** (P(B | A)) and **lift** (P(A and B) / (P(A)·P(B))).

> **How to read these rules:** They describe departments that move together in weekly totals. They are not customer purchases. A pair with lift 3.2 means the two departments tend to have strong weeks together, which may come from a shared season, location or promotion. That makes it an idea for a shelf or bundle test and does not prove that shoppers buy the two together.

### 8.2 Rules, triples and out-of-sample validation

I mined the rules on stores 1–30 (4,290 store-weeks, 2,329 discovery pairs) and checked them on held-out stores 31–45 (2,145 store-weeks, 2,044 pairs), so that they do not only describe noise in one set of stores. Across all stores there are 2,278 pairs with support ≥ 5%.

**Table 17. Top 12 association rules (all stores) with held-out-store validation. Rule A → B is the higher-confidence direction. Support and lift are symmetric.**

| Rule | Support | Confidence | Lift | Validation lift | Validation support | Replicated |
|---|---|---|---|---|---|---|
| 33 -> 24 | 20.4% | 80.9% | 3.20 | 4.49 | 13.7% | yes |
| 18 -> 1 | 18.4% | 78.0% | 2.60 | 2.67 | 18.3% | yes |
| 90 -> 92 | 23.0% | 76.5% | 2.54 | 2.66 | 24.1% | yes |
| 35 -> 34 | 14.8% | 59.9% | 2.41 | 3.65 | 9.6% | yes |
| 55 -> 5 | 18.4% | 70.3% | 2.37 | 2.14 | 12.5% | yes |
| 18 -> 27 | 14.7% | 62.2% | 2.37 | 2.36 | 11.0% | yes |
| 56 -> 16 | 19.5% | 71.3% | 2.37 | 2.14 | 14.8% | yes |
| 18 -> 26 | 14.7% | 62.4% | 2.33 | 2.14 | 10.6% | yes |
| 18 -> 28 | 15.6% | 66.0% | 2.31 | 2.13 | 12.4% | yes |
| 29 -> 27 | 14.9% | 60.0% | 2.29 | 2.98 | 9.8% | yes |
| 24 -> 31 | 16.3% | 64.5% | 2.27 | 2.48 | 11.0% | yes |
| 18 -> 44 | 13.6% | 57.7% | 2.26 | 2.35 | 9.8% | yes |

**Table 18. Top triple rules for the 15 most frequent departments (support ≥ 8%).**

| Triple | Support | Lift |
|---|---|---|
| 2 + 4 + 13 | 14.7% | 5.41 |
| 2 + 4 + 95 | 14.6% | 5.38 |
| 4 + 13 + 95 | 13.1% | 4.81 |
| 2 + 13 + 95 | 13.0% | 4.80 |
| 2 + 4 + 40 | 11.7% | 4.31 |
| 2 + 4 + 8 | 11.7% | 4.29 |

![Figure 21. (A) Top 12 rules by lift, coloured by replication in held-out stores, (B) lift in discovery vs held-out stores for the top 50 rules. 49 of 50 replicate (lift > 1.2, support ≥ 3%). Median lift goes from 2.10 to 2.14, with a correlation of 0.50. The held-out stores share the same calendar weeks.](figures/fig_20_association_rules.png)

**What the rules say.** The strongest association is between Departments 24 and 33 (lift 3.20, support 20.4%). When 33 has a strong week, 24 does too in 80.9% of cases, and the reverse is 80.5%, so the pair behaves almost like one block of demand. The next strongest pairs are 1 and 18 (lift 2.60, confidence 78.0% from 18 to 1), 90 and 92 (2.55, 76.5%), 34 and 35 (2.41, 59.9%), 5 and 55 (2.37, 70.3% from 55 to 5) and 16 and 56 (2.37, 71.3% from 56 to 16). Triples such as {2, 4, 13} (support 14.7%, lift 5.41) and {2, 4, 95} (14.6%, 5.38) show small groups that peak together. I treat them as exploratory, because support for three departments is always lower.

**Test 1, held-out stores.** 49 of the top 50 discovery rules replicate in the 15 held-out stores with lift > 1.2 and support ≥ 3% (98.0%). The median lift is almost unchanged (2.10 against 2.14) and the lift correlation is 0.50. This test is weaker than it looks: 60% of all discovery pairs pass it, because the held-out stores live through the same calendar.

**Test 2, the same calendar week.** When stores are compared only within the same week, the shared season drops out. The median lift of the top 50 pairs falls from 2.18 to 1.14, and 18 of 50 stay above 1.2. Among the leading pairs, 90 and 92 (1.49), 24 and 33 (1.34) and 34 and 35 (1.27) hold up. The pair 1 and 18 falls to 1.02, so it is almost entirely a shared season.

![Figure 22. Department co-movement after removing annual seasonality and trend (top 20 departments, hierarchical order). Strong residual pairs: 46–82 (0.98), 7–14 (0.91), 92–90 (0.91), 7–21 (0.91).](figures/fig_19_dept_affinity_heatmap.png)

The residual co-movement check removes a trend and a smooth yearly curve. The strongest residual pairs are 46–82 (r = 0.98), 7–14 (0.91), 92–90 (0.91) and 7–21 (0.91). Department 7 (holiday & gift) also moves with mid-tier departments. A smooth curve cannot remove one-week holiday spikes, so these values are too high. On 52-week changes, a stricter adjustment, 46–82 falls to 0.63, 7–14 to 0.61 and 90–92 to 0.60, which is a moderate link and no longer a near-perfect one.

### 8.3 Business interpretation

The two tests suggest two groups with different commercial uses:

- **Shared season:** departments 18 and 59 (the extreme-seasonal pair) move with seasonal mid-tier departments (18 with 26, 27, 28 and 44). They are candidates for a shared Q4 promotion calendar, end-of-aisle displays and clearance bundles.
- **Pairs to test first:** 90 and 92, 24 and 33, and 34 and 35 stay strong within the same week. They are candidates for adjacent placement or a small bundle in test stores. The data cannot show that customers buy them together.

Because the data is aggregated, every rule needs a store-level experiment before rollout. A bundle also depends on margins and cannibalisation, and the anonymised department IDs hide both. Section 11 turns these pairs into a test plan.

## 9. External factors and markdown effectiveness

### 9.1 Two different questions

The brief asks how external factors (CPI, unemployment, fuel, regional climate) influence sales and how to use them. That is really two questions, and mixing them leads to bad decisions. The **cross-sectional** question is whether stores in areas with higher unemployment or CPI sell less or grow more slowly. It informs where to invest and how to segment. The **time-series** question is whether weekly changes in the economy or the weather predict sales beyond season and momentum. It decides what the forecast needs. I answer both, and Section 10 adds the ablation.

**Table 19. External-factor associations (Spearman and Pearson). Store-level n = 45. Chain-level n = 91 overlapping weeks.**

| Relationship | Spearman ρ | p | Pearson r | p | Level |
|---|---|---|---|---|---|
| Unemployment change (pp) vs matched-week sales growth | -0.306 | 0.0409 | -0.250 | 0.0983 | Store (n=45) |
| Average unemployment (%) vs sales per 1,000 sq ft | -0.013 | 0.9339 | +0.033 | 0.8316 | Store (n=45) |
| Average unemployment (%) vs matched-week growth | -0.275 | 0.0670 | -0.031 | 0.8388 | Store (n=45) |
| Average CPI vs sales per 1,000 sq ft | -0.072 | 0.6389 | -0.026 | 0.8637 | Store (n=45) |
| Average fuel price vs matched-week growth | -0.156 | 0.3073 | -0.069 | 0.6544 | Store (n=45) |
| Average temperature (F) vs sales per 1,000 sq ft | +0.302 | 0.0438 | +0.285 | 0.0582 | Store (n=45) |
| Average temperature (F) vs December index | -0.409 | 0.0053 | -0.462 | 0.0014 | Store (n=45) |
| CPI vs chain YoY sales growth | +0.426 | <0.0001 | +0.396 | 0.0001 | Chain (91 weeks) |
| Unemployment vs chain YoY sales growth | -0.432 | <0.0001 | -0.352 | 0.0006 | Chain (91 weeks) |
| Fuel_Price vs chain YoY sales growth | -0.009 | 0.9356 | +0.042 | 0.6922 | Chain (91 weeks) |
| Temperature vs chain YoY sales growth | -0.078 | 0.4607 | -0.035 | 0.7427 | Chain (91 weeks) |

![Figure 23. External relationships: (A) local unemployment change vs matched-week sales growth, (B) temperature vs sales density, (C) temperature vs December seasonality, (D) chain YoY growth vs average unemployment.](figures/fig_21_external_store_relationships.png)

**Cross-sectional findings.** Stores in areas where unemployment fell less (or rose) from 2011 to 2012 grew more slowly: Spearman ρ = -0.31, p = 0.041 (Pearson r = -0.25, p = 0.10). The effect is modest, 45 stores is a small sample, and it would not survive a correction for the seven store-level tests in Table 19. I read it as something to monitor and make no causal claim. Average unemployment is not associated with sales density (ρ = −0.01, p = 0.93), and its link with matched-week growth is weak (ρ = −0.28, p = 0.067). Climate matters for format and seasonality. Warmer regions have higher sales per sq ft (ρ = +0.30, p = 0.044) and a smaller December peak (ρ = -0.41, p = 0.005), so stores in cold regions depend more on the holidays.

**Chain-level findings.** Year-over-year sales growth correlates with CPI (Spearman +0.43 / Pearson +0.40) and unemployment (Spearman −0.43 / Pearson −0.35) over 91 weeks. Both series are trended, so this is only a description. Fuel and temperature show almost no chain-level YoY association (Pearson +0.04 and -0.04).

![Figure 24. Department temperature sensitivity: 48 of 81 departments correlate negatively with temperature. The strongest cold-weather departments are 28 (−0.78), 27 (−0.59), 40 (−0.52), 18, 55 and 5. The strongest warm-weather ones are 12 (+0.85), 9 (+0.78), 95 (+0.74), 42, 16 and 96.](figures/fig_22_temperature_sensitivity.png)

**Climate and assortment.** 48 of 81 departments correlate negatively with temperature and sell more in cold weather (for example Depts 28, 27, 40, 18, 55 and 5). The rest correlate positively (12, 9, 95, 42, 16, 96). This mostly reflects the season and does not prove a weather effect. It is still useful for planning: warmer regions can carry a different assortment and need shallower December markdowns.

### 9.2 Markdown effectiveness: an association with weak evidence

Markdowns are concentrated in busy weeks. Flagged-holiday store-weeks carry about $36,588 of markdown against $15,956 in non-holiday weeks (~2.3x), and November and February are the heaviest months (Figure 25A). The raw positive correlation between markdowns and sales (~0.44 at store-week level since the programme started) therefore says more about timing than about whether promotions work.

![Figure 25. (A) Average markdown spend per store-week by month (from November 2011), (B) markdown elasticity by department (store + week fixed effects).](figures/fig_23_markdown_analysis.png)

After controlling for store and week fixed effects, each additional $1 of markdown is associated with about **$0.64 of same-week sales** (conventional SE ≈ $0.21, t ≈ 3.0, p ≈ 0.003). The within-R² is only 0.0041, so markdowns explain under 0.5% of the week-to-week variation that is left. The conventional standard error assumes independent errors. Clustered by store it is $0.26 (p = 0.017). Clustered by week it is $1.20, and the estimate can no longer be told apart from zero. Stores and weeks also receive markdowns for reasons the data does not show, such as clearance, competition or stock levels, so the coefficient is **not** a causal ROI.

**Department-level elasticities** (store and week fixed effects per department) vary widely: 33 of 69 are positive and 36 negative, with a median of -0.0009. The six most positive are Depts 59 (+0.24), 18 (+0.22), 72 (+0.18), 5 (+0.16), 55 (+0.15) and 6 (+0.13). The most negative are 16 (−0.20), 56 (−0.16), 85 (−0.06), 35 (−0.05) and 9 (−0.05). Departments 18 and 59 are the two extreme-seasonal lines, and 72, 5, 55 and 6 are holiday-gift lines. This fits markdowns being used to move seasonal stock more than to lift everyday demand.

**Table 20. Most and least markdown-responsive departments (store + week fixed-effects elasticity).**

| Rank | Dept | Elasticity | Segment | Mean weekly sales |
|---|---|---|---|---|
| +1 | 59 | +0.243 | Extreme seasonal / clearance | $529 |
| +2 | 18 | +0.224 | Extreme seasonal / clearance | $8,147 |
| +3 | 72 | +0.183 | Holiday & gift seasonal | $51,063 |
| +4 | 5 | +0.156 | Holiday & gift seasonal | $20,902 |
| +5 | 55 | +0.150 | Holiday & gift seasonal | $10,463 |
| +6 | 6 | +0.129 | Holiday & gift seasonal | $4,123 |
| −1 | 9 | -0.048 | Everyday core | $20,639 |
| −2 | 35 | -0.048 | Everyday core | $2,896 |
| −3 | 85 | -0.062 | Seasonal & promo mid-tier | $2,178 |
| −4 | 56 | -0.164 | Everyday core | $3,612 |
| −5 | 16 | -0.197 | Everyday core | $13,334 |

**What this means for strategy.** Markdowns should be tested in selected departments before any chain-wide use. The next step is a matched store-level test on the six departments with the highest elasticity, measuring margin and units as well as revenue. The observational elasticity is only good enough to decide what to test first. Section 11.3 sets out the design.

## 10. Demand forecasting

### 10.1 Task, split and metrics

I forecast weekly sales for every store–department series, one week ahead, and score the forecasts over 26 consecutive weeks. The model is trained once, and the lags for each week use the actual sales of the weeks before it. Horizons of two and four weeks are tested in Section 10.5. The split is chronological:

**Table 21. Chronological evaluation design.**

| Split | Weeks | Dates | Rows | Purpose |
|---|---|---|---|---|
| Training for model choice | 104 | 2010-02-05 to 2012-01-27 | 147,894 with 52-week history | Fit the candidate models |
| Validation | 13 | 2012-02-03 to 2012-04-27 | 37,717 | Compare the candidates and select one |
| Refit | 117 | 2010-02-05 to 2012-04-27 | 185,611 with 52-week history (344,667 total) | Refit the selected model on both windows |
| Holdout | 26 | 2012-05-04 to 2012-10-26 | 75,472 | Final evaluation of the model already chosen. Other candidates and ablations are shown for comparison |

**Metrics.** I report MAE, RMSE, **WMAE** (the official Walmart competition metric, in which absolute error on flagged holiday weeks counts 5x), **WAPE** (Σ|error| / Σ|actual|, which is stable when some rows have low volume) and R². Row-level MAPE breaks down when weekly sales can be near zero or negative, so MAPE appears only at store-week and chain level. The holdout contains Labor Day (2012-09-07) but not Thanksgiving or the pre-Christmas weeks, because sales end on 2012-10-26. This is a serious limitation, and Section 10.8 tests the peak separately.

**Feature sets** (defined in Section 5 and tested by ablation). F0 has calendar, store format and IDs only, for a series with no history. **F1, the main and origin-safe set**, adds lags 1–4, 52 and 53, rolling 4- and 13-week statistics, lagged external features and lagged markdown. F2 (full information) adds same-week external and same-week markdown features to F1.

### 10.2 Candidate models and selection

I compared Ridge, HistGradientBoosting and Random Forest on F1 (plus RF-3 on F0 as a cold-start reference), tuned them on the 13-week validation window, and selected the model with the lowest validation WMAE **subject to a 40 MB limit on the compressed file**. The limit is my own choice and the brief does not require it. It keeps the model easy to store on GitHub, which warns above 50 MB and blocks files above 100 MB. The three Random Forest configurations are almost tied on validation WMAE ($1,541 / $1,542 / $1,544). Without the limit RF-1 would win (160 trees of depth 20), but it takes ~124 MB on disk, and RF-2 takes ~54 MB. **RF-3** (100 trees, depth 18, leaf 10, mtry 0.6) takes ~30 MB when fitted on the validation window and 35 MB as the delivered model, refitted on all weeks to 27 April 2012. It costs only $3.5 (0.2%) more validation WMAE. Calendar-only F0 is far worse (~$2,337), so the series' own history is the strongest signal.

![Figure 26. Model selection on the 13-week validation window. Random Forest beats Ridge and HistGradientBoosting. The three forests are nearly tied, and RF-3 is the one under the 40 MB limit.](figures/fig_24_model_validation.png)

**Table 22. Validation results (13 weeks, 37,717 rows). Artifact size is the compressed joblib size when fitted on the validation training window.**

| Model | Features | MAE | RMSE | WMAE | WAPE | Artifact (MB) |
|---|---|---|---|---|---|---|
| Random Forest RF-1 (160 trees, depth 20, leaf 3, mtry 0.7) | F1 | 1,512 | 3,561 | 1,541 | 9.31% | 124.2 |
| Random Forest RF-2 (120 trees, depth 18, leaf 5, mtry 0.6) | F1 | 1,512 | 3,546 | 1,542 | 9.31% | 54.1 |
| Random Forest RF-3 (100 trees, depth 18, leaf 10, mtry 0.6) | F1 | 1,516 | 3,569 | 1,544 | 9.34% | 30.2 |
| HistGradientBoosting (600 trees, lr 0.05, 127 leaves) | F1 | 1,641 | 3,882 | 1,718 | 10.11% | 3.9 |
| HistGradientBoosting (400 trees, lr 0.06, 63 leaves) | F1 | 1,673 | 3,990 | 1,755 | 10.31% | 1.3 |
| Ridge (alpha = 10) | F1 | 1,821 | 4,019 | 1,847 | 11.22% | 0.0 |
| F0 RF-3 (calendar + store/dept only) | F0 | 2,317 | 4,471 | 2,337 | 14.27% | 53.2 |

### 10.3 Holdout results

The selected model is refitted on the full 117-week training window and evaluated on the 26-week holdout (75,472 rows). All candidates and baselines are shown on the same rows. The test weeks run from May to October 2012 and contain no Thanksgiving or Christmas, so these figures describe ordinary weeks.

**Table 23. Holdout performance, May to October 2012 (26 weeks, no Thanksgiving or Christmas, 75,472 store–department–weeks). WMAE weights flagged holiday weeks 5x.**

| Model | Validation WMAE | MAE | RMSE | WMAE | WAPE | R² | vs last value |
|---|---|---|---|---|---|---|---|
| Random Forest RF-2 (120 trees, depth 18, leaf 5, mtry 0.6) | 1,542 | 1,221 | 2,549 | 1,240 | 7.56% | 0.9867 | -24.9% |
| Random Forest RF-1 (160 trees, depth 20, leaf 3, mtry 0.7) | 1,541 | 1,225 | 2,552 | 1,244 | 7.59% | 0.9867 | -24.7% |
| Random Forest RF-3 (100 trees, depth 18, leaf 10, mtry 0.6) | 1,544 | 1,223 | 2,558 | 1,244 | 7.57% | 0.9866 | -24.7% |
| HistGradientBoosting (600 trees, lr 0.05, 127 leaves) | 1,718 | 1,269 | 2,679 | 1,292 | 7.86% | 0.9853 | -21.8% |
| HistGradientBoosting (400 trees, lr 0.06, 63 leaves) | 1,755 | 1,277 | 2,681 | 1,305 | 7.91% | 0.9853 | -21.0% |
| Ridge (alpha = 10) | 1,847 | 1,373 | 2,809 | 1,419 | 8.50% | 0.9839 | -14.1% |
| Last value baseline (lag_1) | 1,977 | 1,574 | 3,474 | 1,652 | 9.75% | 0.9754 | - |
| Seasonal naive baseline (lag_52) | 2,102 | 1,771 | 3,633 | 1,781 | 10.97% | 0.9731 | 7.8% |
| F0 RF-3 (calendar + store/dept only) | 2,337 | 2,167 | 4,104 | 2,212 | 13.42% | 0.9656 | 33.9% |
| Training mean baseline | - | 15,294 | 22,136 | 15,362 | 94.72% | -0.0003 | 830.1% |

**Main result.** RF-3 reaches MAE $1,223, RMSE $2,558, **WMAE $1,244**, WAPE 7.57% and R² 0.9866. Repeating last week has WMAE $1,652, so the model improves on it by 24.7% (MAE improves by 22.3%). The seasonal-naive baseline has WMAE $1,781, and the improvement there is 30.2%. RF-2 has a slightly lower holdout WMAE (1,240.2 vs 1,243.6), but it is over the file limit and the difference is within noise (0.3%). RF-1 ties RF-3 on holdout WMAE at 124 MB versus 35 MB. The three forests should be read as equally accurate.

![Figure 27. Chain-level weekly forecast vs actuals in the holdout: RF aggregate (1.82% MAPE), SARIMAX + external regressors (1.81%), Holt-Winters (2.01%) and the same week last year (2.50%). The forest predicts one week ahead, while the two time-series models predict all 26 weeks from April 2012.](figures/fig_25_chain_forecast.png)

**Aggregation.** Many errors cancel at higher levels. At store-week level the WMAE is $33,996 and MAPE is 3.31%. At chain level MAPE is 1.82% with a bias of +0.13% and a worst week of 5.94% (range −5.9% to +4.4%). At this level almost any seasonal method is close: SARIMAX with external regressors 1.81% MAPE, the RF aggregate 1.82%, Holt-Winters 2.01%, and the same week last year 2.50%.

**These are not equal tasks.** The forest sees last week's actual sales every week. Holt-Winters and SARIMAX forecast all 26 weeks from April 2012, and the SARIMAX regressors use the actual future CPI, fuel, unemployment and temperature, which nobody would have in practice. The comparison shows that chain sales are easy to forecast outside the peak. It does not show that one method wins. SARIMAX without external regressors scores 7.87%, while Holt-Winters reaches 2.01% without external data, so external variables are not needed for an accurate chain forecast.

**Table 24. Chain-level time-series benchmarks (26-week holdout).**

| Model | MAE | RMSE | MAPE | Max abs error | Bias |
|---|---|---|---|---|---|
| Seasonal naive (lag 52) | $1,181,619 | $1,455,381 | 2.50% | 6.62% | -2.00% |
| Holt-Winters ETS (additive trend + seasonal, period 52) | $945,195 | $1,151,286 | 2.01% | 5.59% | +0.65% |
| SARIMAX (1,0,1)(1,0,0,52), no external regressors | $3,687,511 | $3,880,582 | 7.87% | 12.13% | -7.87% |
| SARIMAX (1,0,1)(1,0,0,52) + external regressors | $853,598 | $1,033,394 | 1.81% | 5.04% | -0.13% |
| Random Forest F1 aggregated from store-department forecasts | $855,543 | $1,150,776 | 1.82% | 5.95% | +0.11% |

### 10.4 Ablations: external factors, markdowns and anomaly handling

**Table 25. Holdout ablation: what does each feature group add? Main model = RF-3 on F1.**

| Feature set | Features | MAE | RMSE | WMAE | Δ WMAE vs main | Δ % |
|---|---|---|---|---|---|---|
| F1 origin-safe - main model | 24 | 1,223 | 2,558 | 1,244 | +0.0 | +0.00% |
| F1 minus lagged external (CPI, unemployment, fuel, temperature) | 20 | 1,226 | 2,568 | 1,248 | +4.4 | +0.35% |
| F1 minus lagged markdown | 23 | 1,219 | 2,544 | 1,240 | -3.9 | -0.31% |
| F2 full current-week external + markdown | 34 | 1,230 | 2,551 | 1,250 | +6.3 | +0.51% |
| F2 minus current-week external | 30 | 1,232 | 2,562 | 1,251 | +7.4 | +0.59% |
| F2 minus current-week markdown | 28 | 1,220 | 2,547 | 1,241 | -2.4 | -0.19% |

**Table 26. Anomaly-handling variants: does cleaning or excluding anomalies help the forecast?**

| Training target / rows | Rows | MAE | RMSE | WMAE | Δ WMAE vs raw |
|---|---|---|---|---|---|
| Raw target (main model) | 185,611 | 1,223 | 2,558 | 1,244 | +0.0 |
| Winsorized target (non-holiday outliers capped at median + 8*MAD) | 185,611 | 1,238 | 2,678 | 1,255 | +11.1 |
| Exclude D2 anomaly rows from training | 184,292 | 1,221 | 2,551 | 1,240 | -3.5 |

The ablations lead to four findings.

1. **History matters most.** F0 has validation WMAE $2,337 versus $1,544 for the selected lag model, a 51% penalty. Removing the lags hurts far more than removing any external variable.
2. **Economic and weather data add little at this level.** Removing lagged external features changes holdout WMAE by +$4.4 (+0.35%). Adding same-week external data and markdowns (F2) makes it +$6.3 (+0.51%) worse. Together with Section 9, this says that CPI, unemployment, fuel and temperature help to describe regions and seasons but are weak predictors of next week's store–department sales.
3. **Markdowns add as little.** Removing lagged markdown improves WMAE by $3.9, and same-week markdown adds noise. Endogeneity is the likely reason, since markdowns are given in weeks that are already busy.
4. **Cleaning anomalies does not pay.** Winsorizing raises WMAE by $11.1, and excluding D2-flagged rows changes it by −$3.5 (0.3%, within noise). The flags help people review the data, but removing rows automatically is risky when some of the "outliers" are real peak events.

### 10.5 Multi-horizon direct forecasts

To see how accuracy falls with the horizon, I built direct origin-safe models for h = 1, 2 and 4 weeks. For a target week *t*, all lags and rolling statistics use sales only up to the origin *t − h*. External and markdown features take their origin-week values, and the target week's calendar and store attributes are known in advance. h = 1 reproduces the main model exactly (WMAE $1,244).

**Table 27. Direct multi-horizon forecasts (RF-3, origin-safe). Each horizon predicts the same 75,472 holdout rows using only information available h weeks earlier.**

| Horizon | MAE | RMSE | WMAE | Last-known value WMAE | Seasonal-naive WMAE |
|---|---|---|---|---|---|
| 1 week | $1,223 | $2,558 | $1,244 | $1,652 | $1,781 |
| 2 weeks | $1,316 | $2,694 | $1,321 | $2,006 | $1,781 |
| 4 weeks | $1,391 | $2,813 | $1,388 | $2,072 | $1,781 |

![Figure 28. Error by horizon: WMAE rises +6.2% at 2 weeks and +11.6% at 4 weeks, and the RF still beats the last-known and seasonal-naive benchmarks at every horizon.](figures/fig_29_horizon_decay.png)

Relative to one week ahead, WMAE rises by 6.2% at two weeks and 11.6% at four weeks, and the RF beats both benchmarks at every horizon. I did not test longer horizons. The advantage over seasonal profiles probably shrinks beyond four weeks, so I would use last year's weeks there instead of the model.

![Figure 29. Holdout comparison: selected RF-3, baselines, feature ablations and anomaly-handling variants. The model beats the last-value baseline by 24.7% WMAE on May–October 2012.](figures/fig_30_model_comparison.png)

### 10.6 Error analysis

![Figure 30. Forecast examples: the largest series, a holiday-dependent store and a small efficient store. The model tracks level and seasonality but reacts late to sharp level shifts and one-off spikes.](figures/fig_26_forecast_examples.png)

![Figure 31. (A) Chain forecast error by week (worst −5.9%, best +4.4%), (B) store-week WMAE by week, with the Labor Day week highlighted.](figures/fig_27_forecast_error_by_week.png)

Forecast errors are stable across the 26 holdout weeks, with a small rise around Labor Day. Holiday-week rows (2,909) have WMAE $1,377 and WAPE 8.3%, against $1,217 and 7.55% for the other rows. The median absolute error across all rows is $499.7.

**Table 28. Holdout error by store segment and store type.**

| Segment | Rows | Actual ($M) | Predicted ($M) | Bias | MAE | WMAE | WAPE |
|---|---|---|---|---|---|---|---|
| Flagship anchors | 18,329 | $467.8 | $470.6 | +0.6% | $1,856 | $1,861 | 7.3% |
| Holiday-dependent value stores | 14,041 | $170.7 | $170.2 | -0.2% | $1,117 | $1,166 | 9.2% |
| Mainstream mid-market | 31,751 | $478.7 | $477.0 | -0.4% | $1,140 | $1,157 | 7.6% |
| Small efficient everyday stores | 11,351 | $101.3 | $101.5 | +0.2% | $566 | $585 | 6.3% |

**Table 29. Holdout error by store format (Type A = largest stores).**

| Type | Rows | Actual ($M) | MAE | WMAE | WAPE | Share of abs. error |
|---|---|---|---|---|---|---|
| A | 38,543 | $784.1 | $1,473 | $1,490 | 7.2% | 61.5% |
| B | 29,365 | $358.7 | $1,068 | $1,091 | 8.7% | 34.0% |
| C | 7,564 | $75.7 | $551 | $583 | 5.5% | 4.5% |

![Figure 32. (A) WMAE by store format, where dollar errors scale with store size. (B) Departments contributing most to total absolute error. The top 10 account for 39.5%.](figures/fig_31_error_breakdown.png)

**Table 30. Top 10 departments by share of total absolute error.**

| Dept | Segment | Rows | Actual ($M) | MAE | WMAE | WAPE | Share of abs. error |
|---|---|---|---|---|---|---|---|
| 38 | Everyday core | 1,170 | $70.7 | $5,489 | $5,515 | 9.1% | 7.0% |
| 72 | Holiday & gift seasonal | 1,092 | $45.8 | $4,494 | $4,369 | 10.7% | 5.3% |
| 92 | Everyday core | 1,170 | $90.9 | $3,677 | $3,869 | 4.7% | 4.7% |
| 95 | Everyday core | 1,170 | $85.9 | $3,674 | $3,651 | 5.0% | 4.7% |
| 11 | Everyday core | 1,170 | $17.8 | $2,714 | $2,547 | 17.9% | 3.4% |
| 16 | Everyday core | 1,170 | $20.4 | $2,493 | $2,340 | 14.3% | 3.2% |
| 9 | Everyday core | 1,170 | $27.5 | $2,421 | $2,450 | 10.3% | 3.1% |
| 7 | Holiday & gift seasonal | 1,170 | $24.6 | $2,298 | $2,186 | 10.9% | 2.9% |
| 3 | Everyday core | 1,170 | $16.8 | $2,065 | $2,681 | 14.4% | 2.6% |
| 5 | Holiday & gift seasonal | 1,170 | $18.6 | $2,025 | $1,964 | 12.7% | 2.6% |

**Where the errors are.** The departments with the highest volume have the largest errors: 38 (7.0% of total absolute error), 72 (5.3%), 92 (4.7%), 95 (4.7%) and 11 (3.4%). The top 10 account for 39.5% of absolute error. Large stores also have larger errors (Type A WMAE $1,490 vs Type C $583), because dollar errors scale with sales. Forecast bias by segment is small (flagship +0.6%, holiday −0.2%, mainstream −0.4%, small +0.2%), so no segment is systematically over- or under-forecast.

**Turning points are the main weakness.** The worst single miss is Store 13, Dept 3 on Labor Day 2012, with actual sales of $114,231 and a forecast of $42,505, a gap of $71,725. In 2011 this department peaked in the last week of August. In 2012 the peak came two weeks later, so last year's value ($27,062) pulled the forecast down. The holdout has no Thanksgiving or pre-Christmas weeks, so none of these figures describe the peak. Section 10.8 tests it.

**Table 31. Ten largest absolute forecast errors in the holdout.**

| Store | Dept | Week | Actual | Forecast | Abs. error | Holiday |
|---|---|---|---|---|---|---|
| 13 | 3 | 2012-09-07 | $114,231 | $42,505 | $71,726 | Labor Day |
| 14 | 95 | 2012-08-24 | $113,004 | $176,797 | $63,793 | none |
| 14 | 92 | 2012-08-24 | $145,010 | $203,386 | $58,377 | none |
| 16 | 9 | 2012-10-19 | $111,246 | $64,847 | $46,400 | none |
| 22 | 11 | 2012-06-22 | $60,651 | $14,807 | $45,844 | none |
| 35 | 11 | 2012-06-01 | $76,321 | $32,110 | $44,211 | none |
| 28 | 92 | 2012-09-07 | $153,062 | $108,876 | $44,186 | Labor Day |
| 10 | 3 | 2012-08-03 | $120,828 | $77,269 | $43,559 | none |
| 20 | 72 | 2012-10-19 | $63,571 | $106,960 | $43,388 | none |
| 14 | 72 | 2012-10-19 | $69,389 | $109,729 | $40,340 | none |

### 10.7 Feature importance

![Figure 33. Permutation importance on 5,000 holdout rows (ΔMAE when shuffled). Last week and the same week last year matter about ten times more than anything else.](figures/fig_28_feature_importance.png)

**Table 32. Permutation importance, top 10 features (5,000 holdout rows, 3 repeats, scoring = −MAE).**

| Feature | Δ MAE ($) | SD |
|---|---|---|
| lag_1 | $8,131.8 | 60.5 |
| lag_52 | $5,683.5 | 62.4 |
| roll_mean_4 | $589.7 | 17.9 |
| lag_53 | $104.3 | 4.3 |
| roll_mean_13 | $100.0 | 2.3 |
| lag_4 | $46.6 | 2.6 |
| lag_2 | $39.7 | 5.4 |
| roll_std_13 | $16.1 | 0.8 |
| lag_3 | $11.9 | 3.4 |
| Dept | $4.9 | 0.5 |

`lag_1` (ΔMAE ≈ $8,132) and `lag_52` (≈ $5,684) dominate by a wide margin, followed by the 4-week rolling mean ($590), `lag_53` ($104) and the 13-week rolling mean ($100). The trees use calendar features for seasonal turns, but these add little beyond the 52-week lag, and markdown and external features contribute only a few dollars of MAE. In these 26 weeks, a good forecast mostly needs the right level and the right yearly shape.

### 10.8 Peak-season backtest, November and December 2011

The holdout ends in October, so it cannot say how the model behaves in the busiest weeks. The only peak season with a full prior year in this data is November and December 2011. This experiment is separate from the results above and changes none of them. It trains the same configuration (RF-3, feature set F1) on data up to **28 October 2011** and scores the nine weeks from 4 November to 30 December 2011. The model is scored one week ahead and four weeks ahead against simple baselines, and one variant adds the 2010 rows. Nothing was tuned on these weeks, and Table 33 shows every result.

![Figure 34. Peak-season backtest. (A) Weekly chain sales, the model one week ahead, and the same week last year. (B) WMAE by method.](figures/fig_32_peak_backtest.png)

**Table 33. Peak-season backtest results (26,046 store–department–weeks).**

| Weeks ahead | Method | MAE | WMAE | WAPE | Chain MAPE | Chain bias | Worst chain week |
|---|---|---|---|---|---|---|---|
| 1 | Last value (lag 1) | $4,962 | $7,027 | 26.0% | 20.3% | +3.3% | +67.1% |
| 1 | Same week last year (lag 52) | $2,603 | $2,692 | 13.6% | 4.5% | -3.1% | -11.6% |
| 1 | Same week last year x recent chain growth | $2,625 | $2,773 | 13.7% | 3.2% | -0.6% | -13.9% |
| 1 | Selected model (RF-3, F1), trained to Oct 2011 | $2,903 | $3,972 | 15.2% | 9.4% | -2.2% | -24.0% |
| 1 | RF-3, F1, training rows without 52-week history added | $2,714 | $3,734 | 14.2% | 4.3% | -1.1% | -11.7% |
| 4 | Last known value (lag 4) | $4,317 | $5,099 | 22.6% | 11.3% | -9.7% | -31.0% |
| 4 | Same week last year (lag 52) | $2,603 | $2,692 | 13.6% | 4.5% | -3.1% | -11.6% |
| 4 | Selected model (RF-3), trained to Oct 2011 | $2,816 | $3,480 | 14.7% | 6.8% | -5.5% | -21.4% |

**Table 34. Chain sales by week in the backtest, one week ahead.**

| Week ending | Actual | Model | Model error | Same week last year | Last-year error |
|---|---|---|---|---|---|
| 2011-11-04 | $48.6M | $47.0M | -3.4% | $45.4M | -6.7% |
| 2011-11-11 | $48.5M | $47.5M | -2.0% | $45.9M | -5.3% |
| 2011-11-18 | $46.4M | $47.1M | +1.4% | $44.8M | -3.5% |
| 2011-11-25 | $66.5M | $50.5M | -24.0% | $64.9M | -2.3% |
| 2011-12-02 | $49.4M | $53.1M | +7.6% | $48.3M | -2.2% |
| 2011-12-09 | $55.5M | $52.8M | -4.9% | $54.2M | -2.3% |
| 2011-12-16 | $60.0M | $57.4M | -4.3% | $61.0M | +1.6% |
| 2011-12-23 | $76.9M | $66.3M | -13.7% | $80.5M | +4.6% |
| 2011-12-30 | $46.0M | $56.6M | +23.1% | $40.7M | -11.6% |

**The model loses to last year's sales in the peak.** Its WMAE is $3,972 against $2,692 for the same week last year. It forecast Thanksgiving week at $50.5M and the chain sold $66.5M. It was 13.7% too low in the week before Christmas and 23.1% too high in the week after it. Four weeks ahead it scores $3,480, still behind last year's sales. In the ordinary weeks around the peak it does better, with a lower WAPE in five of the nine weeks.

**Why.** A forest averages past outcomes. Its training targets here run from February to October 2011 and contain no peak, and it relies on last week's sales, which is the wrong guide when sales jump by 40%. Adding the 2010 rows shows it one peak and lowers the WMAE to $3,734, which is still not enough.

**What it means.** The delivered model was trained to April 2012 and has seen one peak as a target, so it may do better in 2012. There is no data to check that. The safe plan is to use the model in ordinary weeks and last year's weeks, adjusted for recent growth, from Thanksgiving to New Year. The growth adjustment needs care: in this test it brought the chain bias close to zero but did not lower the WMAE ($2,773 against $2,692).

**Table 35. Peak-season error by department segment, one week ahead.**

| Department segment | Actual sales | Model bias | Model WAPE | Last-year WAPE |
|---|---|---|---|---|
| Everyday core | $334.4M | -0.7% | 9.9% | 9.5% |
| Extreme seasonal / clearance | $11.3M | -21.2% | 40.0% | 72.6% |
| Holiday & gift seasonal | $81.5M | -16.0% | 31.6% | 20.4% |
| Not segmented | $0.5M | +8.2% | 17.4% | 42.0% |
| Seasonal & promo mid-tier | $70.1M | -2.4% | 17.4% | 15.5% |

### 10.9 Method checks

Several results depend on a definition or an assumption, and Table 36 re-tests them. The checks change none of the reported results. They show how far each reading can be trusted.

**Table 36. Method checks (from the executed notebook, Section 6.7).**

| Topic | Check | Result | Reading |
|---|---|---|---|
| Anomaly D2 | Flags on 2011-12-30 that sold MORE than the same week in 2010 | 112 of 150 | This cluster is caused by the baseline, which mixes in the 2010 Christmas peak; it is not a sales collapse |
| Anomaly D2 | Flags if the baseline is lag 52 only (as run: mean of lag 52 and 53) | 1,479 vs 1,564; 874 in both | The rule is sensitive to how the seasonal baseline is defined |
| Anomaly D2 | Training-period flags with training-only medians (as run: full series) | 1,196 vs 1,319; 969 in both | Detection is retrospective: the scale of each series uses later weeks, so live flags would differ |
| Winsorizing | Share of capped rows in the two weeks before Christmas | 47% of 3,638 | The cap mostly removes real Christmas demand, and the May-October holdout cannot show that cost |
| Store segments | Rank of k = 4 on silhouette among k = 2 to 8 | 7 of 7 (0.194) | k = 4 is a planning choice (balanced, usable groups), not a statistical optimum |
| Store segments | Agreement (ARI) if markdown uses programme weeks only and 2012 unemployment uses matched weeks | 0.44 | Sensitive to definitions: the flagship group and 13 of 18 mainstream stores merge, so 17 of 45 stores change segment |
| External factors | Unemployment change vs growth with matched 2012 weeks | rho = -0.30, p = 0.044 | Same conclusion as the reported -0.31 and p = 0.041 |
| Basket rules | Share of ALL discovery pairs that pass the same replication test | 60% (top 50: 98%) | Held-out stores share the same calendar weeks, so replication is a weak test |
| Basket rules | Median lift of the top 50 pairs, before and after comparing stores within the same calendar week | 2.18 to 1.14; 18 of 50 stay above 1.2 | Most of the co-movement is a shared calendar; only the pairs that stay high are worth a bundle test first |
| Co-movement | Departments 46 and 82: correlation of residuals vs correlation of 52-week changes | 0.98 vs 0.63 | Part of the residual correlation is holiday spikes that smooth seasonal terms do not remove |
| Co-movement | Departments 7 and 14: correlation of residuals vs correlation of 52-week changes | 0.91 vs 0.61 | Part of the residual correlation is holiday spikes that smooth seasonal terms do not remove |
| Co-movement | Departments 90 and 92: correlation of residuals vs correlation of 52-week changes | 0.91 vs 0.60 | Part of the residual correlation is holiday spikes that smooth seasonal terms do not remove |
| Markdown | Standard error clustered by store / by week (conventional: 0.21) | 0.26 / 1.20 on a coefficient of 0.64 | Significant with store clustering, not significant with week clustering: the evidence is fragile |
| Lags | Holdout rows whose 52-row lag is not exactly 52 weeks earlier | 4,247 of 75,472 (5.6%) | Series with missing weeks; the value is always from the past, so this is noise and not leakage |
| Training window | Distinct target weeks in the lag-model training rows | 65 (from 2011-02-04) | The first 52 weeks only supply lags, so the final model has seen one Christmas as a target |

### 10.10 Where the forecast can be used

The model gives point forecasts for ordinary weeks and was tested on May to October 2012 at store–department level. It should not be used alone from Thanksgiving to New Year, where last year's weeks were better. It was not tested for new departments without a year of history, or for structural breaks such as store closures, format changes or price shocks.

## 11. Strategy and recommendations

This section turns the evidence into a playbook for each store segment, a stock framework for departments, a markdown and personalisation plan, and a roadmap with its risks. The recommendations give a direction and still need controlled tests. I claim no dollar savings, because none were measured.

### 11.1 Store-segment playbook

**Table 37. Store-segment playbook (numbers from Section 7).**

| Segment | Role and profile | Inventory & operations | Markdown & promotion | Marketing & cross-sell |
|---|---|---|---|---|
| Flagship anchors (10) | ~$1.83M/wk, $10.3k per 1,000 sq ft, +1.9% growth, lowest unemployment (7.0%) | Protect availability in top departments (92, 95, 38, 72). Weekly replenishment. High service level on everyday core | Low markdown intensity for their scale (~$7.3k per $1M). Avoid blanket discounts | Loyalty offers in large departments. Test 90↔92 and 24↔33 side by side. Local events |
| Mainstream mid-market (18) | ~$1.00M/wk, lowest density ($6.9k per 1,000 sq ft), +3.8% growth | Standard replenishment. Focus on seasonal & promo mid-tier. Safety stock for Nov–Dec | Better use of markdowns is the main opportunity (~$9.7k per $1M). Test depth on responsive departments | Seasonal campaigns and family bundles. Use department pairs for shelf placement |
| Holiday-dependent value stores (8) | +8.5% holiday lift, highest markdown intensity (~$11.8k per $1M), CV 0.18, unemployment 9.5% | Set peak stock from last year's weeks. Gift stock in place before the pre-Christmas ramp. Temporary space and staff for Depts 5, 6, 7, 55, 72. Clear stock in January | Plan the markdown steps before the peak. Avoid late clearance | Value messages, early-bird offers, community events, holiday-gift bundles |
| Small efficient everyday stores (9) | Highest density ($10.7k per 1,000 sq ft), CV 0.09, no December lift, +3.8% growth | Lean, frequent replenishment. No deep seasonal stock. Protect everyday core | Minimal markdown (~$3.0k per $1M). Everyday low prices | Convenience and repeat-visit offers |

### 11.2 Department playbook and inventory framework

1. **Classify departments on two axes:** share of sales (ABC) and predictability of demand (XYZ). The everyday core (35 departments, 76% of sales) is class A/X, with tight safety stock, a high service level and simple replenishment. Holiday & gift seasonal (5 departments: 5, 6, 7, 55, 72, 10% of sales) and extreme seasonal / clearance (departments 18 and 59, 0.6% of sales) are the Z end. They need stock built up in advance, planned markdown steps and wider forecast ranges. Seasonal & promo mid-tier (28 departments, 13% of sales) needs a lighter version of the same treatment.
2. **Review forecasts by value.** Departments 38, 72, 92, 95 and 11 cause a large share of the absolute error, and the top 10 account for 39.5%. A weekly review of exceptions in the top 20 departments would cover most of the dollar risk, and planning meetings should start there.
3. **Plan with the 4-week model and execute with the 1-week model.** WMAE rises only ~6% at two weeks and ~12% at four. Beyond four weeks, rely on seasonal profiles and last year's weeks. From Thanksgiving to New Year, start from last year's weeks adjusted for recent growth, because that beat the model in the 2011 backtest. Re-forecast weekly and reconcile the store–department forecasts with the store and chain plans.
4. **Plan the peak around the weeks before Christmas.** The two biggest weeks end 24 December 2010 and 23 December 2011 (+58% and +45% vs adjacent weeks). The week with the `IsHoliday` "Christmas" flag (ending 30–31 December) is 25–35% below its neighbours. Thanksgiving (+38–39%) needs stock and staff before the week starts. After the pre-Christmas build-up, stock should be run down and reset in early January.
5. **Set safety stock from the error distribution.** Use the observed error quantiles by store and department (for example the 80th or 90th percentile of weekly absolute error) in place of one global buffer, and re-estimate them after each peak season. Holiday-gift and extreme-seasonal lines may need their own buffers.

### 11.3 Markdown and personalisation plan

- **Test before scaling.** Run matched store-level tests (10–15 treatment stores vs matched controls for 6–8 weeks) on the six departments with the highest elasticity (59, 18, 72, 5, 55, 6), and measure margin and units as well as revenue.
- **Time markdowns around demand.** Markdowns already cluster in high-demand weeks (holiday store-weeks carry ~2.3x the markdown spend). They are better used to clear slow seasonal lines after the peak. Gift lines should not be discounted before their peak has passed.
- **Personalise within the limits of the data.** Without customer IDs, personalisation can only work by segment and by basket: store-segment assortments, department-segment promotions, and cross-sell tests that start with the pairs that stay strong within the same week (90↔92, 24↔33, 34↔35). Pairs such as 1↔18 mostly share a season and belong in the promotion calendar. A customer-level programme needs loyalty or transaction data that this dataset does not contain.
- **Adapt the assortment to the climate.** Temperature-sensitive departments (cold-weather 28, 27, 40, 18, 55, 5 and warm-weather 12, 9, 95, 42, 16, 96) should be planned differently across regions. Warmer regions also have a smaller December peak, so December markdowns should be shallower there.

### 11.4 Forecasting operating model and roadmap

**Table 38. Recommended operating cadence and 90-day roadmap.**

| Horizon | Action | Owner | Success measure |
|---|---|---|---|
| Weekly | Generate origin-safe 1-week and 4-week store–department forecasts from the latest 52+ weeks. Publish them with ranges from past error quantiles | Demand planning / data science | Outside the peak: WMAE near the $1,244 test level and below both simple baselines |
| Weekly | Exception review: flag store–dept–weeks where the forecast moves away from the prior week or the same week last year beyond a threshold. Attach the seasonal baseline, markdown calendar and recent anomalies | Store operations / category planners | ≥ 80% of top-20 error departments reviewed, with overrides logged |
| Monthly | Monitor WMAE, bias and drift by store, department and segment. Compare with the last-value and seasonal-naive baselines | Data science | Model within 5% of baseline expectation, with an alert on drift |
| Quarterly | Refit and re-validate the model, refresh the segments, review markdown test results and update safety-stock settings | Data science + finance | Rolling-origin WMAE stable or improving, with a documented model card |
| Peak season (Nov–Dec) | Switch the base forecast to last year's matched weeks adjusted for recent growth. Build stock before Thanksgiving and before Christmas. Run the model beside it as a second opinion | Supply chain + store ops | Peak WMAE of the model and of last year's weeks tracked side by side |
| Next 90 days | Set up the store-level markdown test (6 departments, 10–15 stores) and add customer-level data needs to the data roadmap | Marketing + data | Test design signed off, first results after 6–8 weeks |

### 11.5 Real-world challenges and mitigations

**Table 39. Implementation challenges and mitigations.**

| Challenge | Why it matters here | Mitigation |
|---|---|---|
| No customer transaction data | Real market-basket analysis and individual personalisation are impossible | Use store-week baskets and segment playbooks, and invest in loyalty or transaction data |
| Short, dated history (2010–2012, 143 weeks) | Only 2.75 yearly cycles, and the holdout misses the peak | Extend the history, re-validate on a Nov–Jan holdout and use wider ranges around the peak |
| Weak peak-season forecast | The holdout ends 2012-10-26, and in the Nov–Dec 2011 backtest the model lost to last year's sales | Plan the peak from last year's weeks and run the model as a shadow forecast until it has seen more peaks |
| Holiday flag misses the peak | WMAE 5x weight applies to the post-Christmas week and not to the pre-Christmas peak | Add calendar features (week of year, pre-Christmas dummies) and plan the peak around weeks 49–51 |
| External data lags | CPI and unemployment are published with a delay | The main model uses lagged externals, so current-week economic data is optional |
| Markdown endogeneity | Markdowns are assigned to stores and weeks for unobserved reasons, so the association is not a causal ROI | Matched-store experiments, evaluation on margin, and a record of why each markdown was given |
| Anonymised department IDs | Cross-sell rules cannot be mapped to product names or margins | Map IDs to the merchandise hierarchy and check the rules with category managers |
| 45 stores, small cross-section | Segment boundaries are soft and correlations have wide confidence intervals | Use segments as decision aids, re-cluster periodically and combine them with format and size rules |
| Model decay / assortment changes | New stores, formats, promotions and e-commerce change how the data behaves | Monitor drift and WMAE, refit, and keep simple baselines as sanity checks |
| Over-reliance on point forecasts | A 7.6% WAPE still hides large relative errors on low-volume rows | Use error-based safety stock, exception review and human sign-off for high-stakes decisions |

## 12. Limitations, challenges and future work

### 12.1 Limitations of this study

1. **Scope of the data.** The study covers 45 stores, 81 anonymous departments and 143 weeks (2010-02-05 to 2012-10-26) in one country. The results may not transfer to other retailers, formats or periods.
2. **The model is weak in the peak, and the holiday flag is misleading.** The last 26 weeks are May–October 2012, and the only flagged holiday week is Labor Day. Thanksgiving (+38–39%) and the pre-Christmas weeks (+45–58%, the largest of the year) are outside the holdout. In the separate 2011 backtest the model lost to last year's sales there (WMAE $3,972 against $2,692), so it should not be used alone for peak plans. The `IsHoliday` "Christmas" flag falls on the week after Christmas, which is 25–35% down, so WMAE's 5x holiday weight does not cover the main shopping weeks.
3. **Cold-start rows are excluded.** 1,431 holdout rows (1.9%) belong to store–department series without a 52-week history and cannot be scored by the lag models. F0 is only a reference for that case. A new department should start from a department-level average.
4. **One split, one period.** The holdout is a single 26-week window. A rolling-origin evaluation over several windows would give a more reliable error estimate. Validation and holdout WMAE differ ($1,544 vs $1,244), partly because validation covers February–April and the holdout is calmer.
5. **Forecast accuracy is not business value.** WMAE is a statistical metric. The project does not measure lost sales, waste, markdown cost or working capital, and a business case would need unit economics and controlled experiments.
6. **Anomaly detection is heuristic.** D2 needs 52 weeks of history, and averaging two prior weeks creates false flags after Christmas. All detectors use full-series medians, so they review the past. D1 and D3 mostly rediscover peak and holiday weeks, and D2's materiality floor is a judgement call. None of them has calibrated false-positive rates. The "unexplained" group (67% of D2 flags) is a list to check and not a verdict.
7. **Segments are descriptive and only modestly separated.** Store silhouette at k = 4 is 0.19 (0.26 at k = 3, 0.44 for a size-only k = 2 split) with bootstrap ARI 0.55. Department silhouette is 0.24 at k = 4 (ARI 0.74). The store silhouette at k = 4 is the lowest of k = 2 to 8, and 17 stores change segment when two feature definitions change. 45 stores limit statistical power, and the Kruskal–Wallis tests are in-sample.
8. **Association rules are not customer baskets.** Departments can move together because of a shared season, local demand or promotions. Replication in held-out stores (49/50 top rules) is a weak test, because all stores share the calendar. Within the same week most of the lift disappears.
9. **Markdown effects are observational.** The store-week fixed-effects association is $0.64 per $1 with within-R² 0.004. It is significant with store-clustered errors and not with week-clustered errors. Elasticities differ between departments and endogeneity is likely, so I make no causal claim.
10. **External factors are coarse.** CPI and unemployment are slow-moving regional series, temperature is a store-week average, and fuel is a regional weekly price. Local competition, online demand, price changes, stock-outs and marketing spend are major drivers that this dataset does not contain.
11. **Point forecasts only.** There are no prediction intervals, and uncertainty is probably larger for high-volume and holiday weeks. A real deployment should add quantile or conformal intervals.
12. **No deployment.** The saved model is a research artifact. This repository has no API, monitoring, retraining pipeline or governance process.
13. **Data licensing.** The dataset comes through the course folder without an open-source licence. It is used for coursework with source and access date documented, and the raw files are not republished.

### 12.2 Future work

- **Data:** three or more full years of history, customer or loyalty transactions for real basket analysis and personalisation, a mapping of departments to categories and margins, and data on competitor prices, stock-outs, online sales, local events and marketing spend.
- **Forecasting:** a holiday-specific model, forecast ranges (quantile regression or conformal prediction), other learners such as LightGBM, CatBoost or a temporal neural network, reconciliation of store–department forecasts with store and chain plans, and rolling-origin evaluation across several seasons.
- **Anomaly detection:** control limits on seasonal residuals per series, a review step by a person, and separate models for events and data errors.
- **Segmentation:** consensus clustering, mixture models that express uncertainty, and a check of the segments against outcomes such as growth and margin.
- **Causal markdown evaluation:** store-level A/B tests or geo experiments, uplift modelling, and optimisation on margin.
- **Deployment:** scheduled scoring, dashboards for WMAE and bias, drift alerts, a log of overrides, and a model card with sign-off.

## 13. Conclusion

The brief asked for one system that explains sales, groups stores and departments, infers product links, forecasts demand and turns the results into a strategy. I built it on 143 weeks of Walmart data and tested each part to see where it works and where it does not.

1. **The calendar explains most extreme sales.** The biggest weeks are the ones before Christmas, and the dataset's holiday flag marks the week after. A plan built on the flag prepares for the wrong week.
2. **Anomalies are better flagged than deleted.** Capping raised the test error by $11, and nearly half of the capped rows were real Christmas demand.
3. **Four store groups and four department groups are workable planning units.** The store groups are weakly separated, so managers should review the borderline cases.
4. **Three department pairs are worth a store test first:** 90 and 92, 24 and 33, and 34 and 35. Most other pairs only share a season.
5. **External factors describe regions better than next week's sales.** Removing them changes the forecast error by 0.35%. The markdown link is an association with weak evidence.
6. **The forecast works in ordinary weeks and fails in the peak.** From May to October 2012 it cut the weighted error by 24.7% against last week's sales. In November and December 2011 it lost to last year's sales.

The recommendation follows from the last point. Forecast weekly with the model and review the departments with the largest errors. From Thanksgiving to New Year, switch to last year's weeks adjusted for recent growth. Test markdowns and department pairs in a few stores before spending more. The next piece of work is a peak model that predicts the change from last year, with a range around each forecast.

---

*End of report*

## Appendix A. Reproducibility, repository and commands

The notebook produces every figure, every results table and the saved model in about four minutes, with random seeds fixed at 42. This report reads its numbers from the files the notebook writes. Two commands matter for a reader of the repository. The first needs the three data files in `data/`, and the second works without them.

```text
python scripts/build_notebook.py    # rebuild and run the notebook: figures, results, model
python scripts/predict_example.py   # score 12 example rows with the saved model
```

**Repository layout.** `data/` holds the download instructions and checksums, `notebooks/` the executed notebook, `src/retail_pipeline.py` the helper functions for loading and scoring the model, and `scripts/` the two commands above. `models/` holds the saved model with its metadata and comparison tables, `reports/` this report, the 34 figures and the result tables, and `slides/` the presentation.

**Checks.** Package versions are listed in `requirements.txt` and recorded in `models/model_metadata.json`. I checked that the data files match their checksums, that the notebook ran from start to end without errors, and that the saved model reproduces the stored holdout predictions on the 12 example rows.

## Appendix B. Metric definitions

**Table B1. Metric definitions used throughout the report.**

| Metric | Definition | Why it is used |
|---|---|---|
| MAE | mean /actual − forecast/ | Interpretable dollar error per store–department–week |
| RMSE | sqrt(mean((actual − forecast)²)) | Penalises large misses |
| WMAE | Σ w·/actual − forecast/ / Σ w, w = 5 on flagged holiday weeks, 1 otherwise | Official Walmart competition metric, weights holiday weeks 5x |
| WAPE | Σ/actual − forecast/ / Σ/actual/ × 100 | Scale-free and stable on low-volume rows, where MAPE explodes |
| MAPE | mean(/actual − forecast/ / /actual/) × 100 | Reported only at store-week and chain aggregation levels |
| R² | 1 − Σ(actual − forecast)² / Σ(actual − mean(actual))² | Share of variance explained, high here because each series keeps its level |
| Silhouette | mean((b − a) / max(a, b)) over samples | Cluster cohesion vs separation (higher is better) |
| Davies–Bouldin | mean over clusters of worst-case similarity ratio | Lower is better, complements silhouette |
| Calinski–Harabasz | between-cluster / within-cluster variance ratio | Higher is better, favours well-separated clusters |
| Bootstrap ARI | adjusted Rand index between full-data and 80%-subsample clusterings | Stability of segment assignment (1 = identical) |
| Support / Confidence / Lift | P(A∩B) / P(B/A) / P(A∩B)/(P(A)P(B)) | Association-rule strength and direction |

## Appendix C. Repository contents

**Table C1. Where to find each deliverable.**

| Deliverable | Location |
|---|---|
| Executed notebook on the course template | `notebooks/Integrated_Retail_Analytics.ipynb` |
| This report in Markdown, Word and PDF | `reports/Integrated_Retail_Analytics_Report.md` / `.docx` / `.pdf` |
| Figures (34 PNGs) | `reports/figures/` |
| Result tables | `reports/results/` |
| Peak-season backtest and method checks | `reports/results/peak_backtest*.csv`, `reports/results/method_checks.csv` |
| Saved model and metadata | `models/best_model.joblib` (35 MB), `models/model_metadata.json` |
| Model comparison, feature importance, example rows | `models/model_comparison.csv`, `models/feature_importance.csv`, `models/sample_features.csv` |
| Slides | `slides/Integrated_Retail_Analytics_Slides.pptx` |
| Data download steps and checksums | `data/README.md` |

**Links.**

- **Author:** Mitesh Chavan
- **Date:** December 2026
- **GitHub:** https://github.com/miteshchvm/integrated-retail-analytics
- **Presentation video:** Link to be added
- **Dataset:** course Google Drive folder (accessed 2026-12-21), originally Kaggle "Walmart Recruiting – Store Sales Forecasting" (2014)
