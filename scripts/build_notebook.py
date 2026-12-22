"""Build and execute the Module 8 retail analytics notebook.

Usage
-----
    python scripts/build_notebook.py

Outputs
-------
    notebooks/Integrated_Retail_Analytics.ipynb   (executed, clean outputs)
    reports/figures/*.png                          (all charts)
    reports/results/*.csv, highlights.json         (tables used by the report)
    models/best_model.joblib, model_metadata.json, model_comparison.csv,
    models/holdout_predictions.csv, models/feature_importance.csv

Every number in the report and slides comes from this notebook. The script
builds the cells, runs them with the Python that started it and exits non-zero
if any cell fails. It needs train.csv, features.csv and stores.csv in data/
(see data/README.md).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "Integrated_Retail_Analytics.ipynb"
KERNEL_NAME = "python3"

CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("markdown", text.strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", text.strip("\n")))


# =============================================================================
# SECTION 0 - TITLE AND PROJECT SUMMARY
# =============================================================================
md(r"""
# **Project Name** - Integrated Retail Analytics for Store Optimization and Demand Forecasting
""")

md(r"""
##### **Project Type** - Unsupervised learning (anomaly detection, clustering, association rules) and regression (weekly demand forecasting)
##### **Contribution** - Individual
##### **Team Member 1** - Mitesh Chavan

MS in Computer Science: Machine Learning & AI Engineering, AlmaBetter. Module 8: Advanced Machine Learning, Project ID 97. December 2026.
""")

md(r"""
# **Project Summary -**

A retailer with 45 stores and 81 departments has to decide, every week, how much stock each department needs, which stores should be planned the same way, which promotions to run, and which unusual sales deserve attention. This notebook works through those decisions with one dataset: 143 weeks of Walmart sales by store and department, with store format and size, markdowns, temperature, fuel price, consumer price index and unemployment.

**What I did**

1. **Prepared the data.** Merged three tables, checked keys and missing values, treated missing markdowns as "no programme yet", kept negative sales as returns, and built calendar, lag, rolling, markdown and economic features that use only past information.
2. **Detected anomalies three ways.** A calendar-blind robust score, a seasonally adjusted robust score, and an Isolation Forest. The calendar explains most extreme weeks. Cleaning the data did not improve the forecast, so anomalies are flagged and not deleted.
3. **Segmented stores and departments.** Four store groups and four department groups, checked with silhouette, Davies-Bouldin, Calinski-Harabasz, bootstrap stability and Kruskal-Wallis tests. The store groups are only weakly separated.
4. **Inferred basket associations.** There are no customer transactions, so departments that have strong weeks together are treated as candidate pairs, tested on 15 held-out stores and re-tested within the same calendar week.
5. **Measured external factors and markdowns.** Unemployment change is weakly linked with store growth. Macro data adds almost nothing to the weekly forecast. The link between markdowns and sales is an association with weak evidence.
6. **Forecast demand.** A Random Forest forecasts each store-department one week ahead. On 26 weeks from May to October 2012 its weighted error (WMAE) is $1,244, against $1,652 for repeating last week and $1,781 for repeating the same week last year.
7. **Tested the peak season separately.** The holdout has no Thanksgiving or Christmas. In a backtest on November and December 2011 the same model lost to last year's sales, with a WMAE of $3,972 against $2,692, and it under-forecast Thanksgiving week by 24%.

**What it means.** Use the model for ordinary weeks. Plan Thanksgiving to New Year from last year's weeks, adjusted for recent growth. Segments, basket pairs and markdown effects are starting points for store tests and do not prove causes.
""")

md(r"""
# **GitHub Link -**

https://github.com/miteshchvm/integrated-retail-analytics

**Presentation video:** Link to be added
""")

md(r"""
# **Problem Statement**

**Use machine learning and data analysis to optimise store performance, forecast demand, and support inventory, marketing and store-level decisions, using anomaly detection, segmentation and time-series analysis.**

| What the brief asks for | Where it is in this notebook |
|---|---|
| Anomaly detection in sales data, likely causes, handling | Section 6.1 |
| Time-based anomaly detection and seasonality | Sections 4 and 6.1 |
| Preprocessing and feature engineering, including missing MarkDown values | Sections 3 and 5 |
| Customer segmentation (stores and departments) and its quality | Section 6.2 |
| Market basket analysis | Section 6.3 |
| Demand forecasting with CPI, unemployment and fuel, short and longer horizons | Section 6.5 |
| Peak-season reliability of the forecast | Section 6.6 |
| Impact of external factors | Sections 6.4 and 6.5 |
| Personalisation, inventory and store optimisation strategy | Section 7 |
| Real-world challenges and limitations | Sections 7.5 and 8 |
""")

md(r"""
# ***Let's Begin !***
""")

# =============================================================================
# SECTION 1 - SETUP
# =============================================================================
md(r"""
## ***1. Know Your Data***

### Import Libraries

The first two cells load the libraries, fix random seeds, configure plotting and define the metric helpers used throughout the notebook. `WMAE` is the official Walmart competition metric: absolute error on holiday weeks is weighted five times, because a stock-out on Black Friday or Christmas costs more than a stock-out in a normal week.
""")

code(r"""
# --- imports -----------------------------------------------------------------
import json
import platform
import time
import warnings
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    r2_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")

SEED = 42
np.random.seed(SEED)

# --- paths -------------------------------------------------------------------
# The notebook can be opened from notebooks/ (normal) or from the project root.
ROOT = Path.cwd()
if not (ROOT / "data").exists() and (ROOT.parent / "data").exists():
    ROOT = ROOT.parent
DATA = ROOT / "data"
FIG = ROOT / "reports" / "figures"
RES = ROOT / "reports" / "results"
MODELS = ROOT / "models"
for _p in (FIG, RES, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

# --- plotting style ----------------------------------------------------------
NAVY = "#1B2A41"
TEAL = "#2A9D8F"
CORAL = "#E76F51"
AMBER = "#E9C46A"
SLATE = "#6B7280"
LIGHT = "#F4F6F8"
CLUSTER_COLORS = ["#2A9D8F", "#E76F51", "#4C6FFF", "#E9C46A", "#8E6BBF", "#6B7280"]

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 160,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#9AA3AF",
    "axes.labelcolor": "#1F2937",
    "axes.titlecolor": NAVY,
    "axes.grid": True,
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#374151",
    "ytick.color": "#374151",
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# highlight dictionary, written to reports/results/highlights.json at the end
H = {}
""")


code(r"""
# --- helpers -----------------------------------------------------------------
def savefig(fig, name: str) -> str:
    # Save a figure to reports/figures, display it inline in the notebook, and close it.
    path = FIG / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    try:
        from IPython.display import Image as _IPImage, display as _display
        _display(_IPImage(filename=str(path)))
    except Exception:
        pass
    return name


def save_table(df: pd.DataFrame, name: str) -> str:
    # Save a results table to reports/results and return its file name.
    path = RES / name
    df.to_csv(path, index=False)
    return name


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def wmae(y, p, holiday) -> float:
    # Walmart weighted MAE: holiday weeks carry weight 5, all other weeks weight 1.
    y, p, h = np.asarray(y, dtype=float), np.asarray(p, dtype=float), np.asarray(holiday, dtype=bool)
    w = np.where(h, 5, 1)
    return float(np.sum(w * np.abs(y - p)) / np.sum(w))


def wape(y, p) -> float:
    # Weighted absolute percentage error = sum|e| / sum|y|, expressed as a percentage.
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return float(np.sum(np.abs(y - p)) / np.sum(np.abs(y)) * 100)


def mape(y, p) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    mask = np.abs(y) > 1e-9
    return float(np.mean(np.abs((y[mask] - p[mask]) / y[mask])) * 100)


def r2(y, p) -> float:
    return float(r2_score(np.asarray(y), np.asarray(p)))


def money(v, nd=0) -> str:
    return f"${v:,.{nd}f}"


print("Python     :", platform.python_version())
print("pandas     :", pd.__version__)
print("numpy      :", np.__version__)
print("scikit-learn:", __import__("sklearn").__version__)
print("statsmodels:", __import__("statsmodels").__version__)
print("Project root:", ROOT)
""")

# =============================================================================
# SECTION 2 - DATA
# =============================================================================
md(r"""
### Dataset Loading

#### Source and provenance

The brief links a Google Drive folder ("Retail Datsets") containing three CSV files. That folder was accessed on 2026-12-21 and the files were downloaded as supplied:

| File supplied | Local name | Rows | Columns |
|---|---|---:|---|
| `sales data-set.csv` | `data/train.csv` | 421,570 | Store, Dept, Date, Weekly_Sales, IsHoliday |
| `Features data set.csv` | `data/features.csv` | 8,190 | Store, Date, Temperature, Fuel_Price, MarkDown1–5, CPI, Unemployment, IsHoliday |
| `stores data-set.csv` | `data/stores.csv` | 45 | Store, Type, Size |

This is the Walmart Recruiting – Store Sales Forecasting dataset (Kaggle, 2014), redistributed through the course folder. Dates are in `DD/MM/YYYY` format and are parsed with `dayfirst=True` (the third row is 19/02/2010, which rules out month-first). The files come without an open-source licence and are used here for coursework, so the raw copies are not published in the GitHub repository. `data/README.md` gives the download links, the expected file names and the SHA-256 checksums.

#### What each table gives us

- **Sales**: weekly sales per store and department (the target), plus a flag for the four holiday weeks per year (Super Bowl, Labor Day, Thanksgiving, Christmas).
- **Features**: store-week weather (temperature), fuel price, five markdown categories, regional CPI and unemployment. Markdowns start only on 2011-11-11. CPI and unemployment are missing only for future feature-only weeks after sales end.
- **Stores**: store format (A/B/C) and floor size (sq ft), the two structural attributes that should explain scale differences.

`features.csv` runs to 2013-07-26, 39 weeks beyond the last sales week (2012-10-26). Those future rows contain no sales and are never used for training. They exist so that a deployed forecaster could be given the future calendar and economic data. The next cell checks this.
""")

code(r"""
# --- load the three tables ---------------------------------------------------
sales = pd.read_csv(DATA / "train.csv", parse_dates=["Date"], dayfirst=True)
feat = pd.read_csv(DATA / "features.csv", parse_dates=["Date"], dayfirst=True)
stores = pd.read_csv(DATA / "stores.csv")
MD_COLS = ["MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5"]

print("sales   :", sales.shape, "|", sales["Date"].min().date(), "->", sales["Date"].max().date())
print("features:", feat.shape, "|", feat["Date"].min().date(), "->", feat["Date"].max().date())
print("stores  :", stores.shape)
print()
print("sales columns  :", list(sales.columns))
print("feature columns:", list(feat.columns))
print("store columns  :", list(stores.columns))
print()
print(sales.head(3).to_string(index=False))
print()
print(feat.head(3).to_string(index=False))
print()
print(stores.head(3).to_string(index=False))
""")

md(r"""
### Dataset First View
""")

code(r"""
# --- first view ---------------------------------------------------------------
for name, tbl in [("sales", sales), ("features", feat), ("stores", stores)]:
    print(name); display(tbl.head())
""")

md(r"""
### Dataset Rows & Columns count
""")

code(r"""
# --- shape --------------------------------------------------------------------
print(pd.DataFrame({"Table": ["sales", "features", "stores"], "Rows": [len(sales), len(feat), len(stores)],
                    "Columns": [sales.shape[1], feat.shape[1], stores.shape[1]]}).to_string(index=False))
""")

md(r"""
### Dataset Information
""")

code(r"""
# --- column types and non-null counts -----------------------------------------
sales.info(); print(); feat.info(); print(); stores.info()
""")

md(r"""
#### Duplicate Values
""")

code(r"""
# --- duplicates ----------------------------------------------------------------
print("Duplicate sales keys (Store, Dept, Date):", int(sales.duplicated(["Store", "Dept", "Date"]).sum()))
print("Duplicate feature keys (Store, Date):    ", int(feat.duplicated(["Store", "Date"]).sum()))
print("Duplicate stores:                        ", int(stores.duplicated("Store").sum()))
""")

md(r"""
#### Missing Values/Null Values
""")

code(r"""
# --- missing values, whole feature table and inside the sales window -----------
in_win = feat["Date"] <= sales["Date"].max()
miss = pd.DataFrame({"All feature rows": feat.isna().sum(), "Inside sales window": feat[in_win].isna().sum()})
print("Missing in sales:", int(sales.isna().sum().sum()), "| missing in stores:", int(stores.isna().sum().sum()))
print(miss[miss["All feature rows"] > 0].to_string())
""")

md(r"""
### Data-quality checks

I check completeness, uniqueness, validity and coverage before fitting any model. A clean-looking table can still hide markdowns that are missing for a reason, negative values that are valid returns, or future rows that look usable but are not.
""")

code(r"""
# --- data quality audit ------------------------------------------------------
n_sales, n_feat, n_stores = len(sales), len(feat), len(stores)
sales_weeks = sales["Date"].nunique()
feat_weeks = feat["Date"].nunique()
future_weeks = feat_weeks - sales_weeks
holiday_dates = sorted(sales.loc[sales["IsHoliday"], "Date"].unique())
holiday_dates = [pd.Timestamp(d) for d in holiday_dates]

# markdown coverage within the sales window
feat_sales_window = feat[feat["Date"] <= sales["Date"].max()]
md_any = feat_sales_window[MD_COLS].notna().any(axis=1)
md_start = feat.loc[feat[MD_COLS].notna().any(axis=1), "Date"].min()
md_rows_in_window = int(md_any.sum())
md_share = md_rows_in_window / len(feat_sales_window)

# missing CPI / unemployment: only future feature-only weeks?
cpi_missing = feat.loc[feat["CPI"].isna(), "Date"]
cpi_missing_in_window = int((cpi_missing <= sales["Date"].max()).sum())

neg_rows = int((sales["Weekly_Sales"] < 0).sum())
zero_rows = int((sales["Weekly_Sales"] == 0).sum())

checks = pd.DataFrame([
    ("Sales rows", f"{n_sales:,}", "one row per store-dept-week", "OK"),
    ("Feature rows", f"{n_feat:,}", "45 stores x 182 weeks", "OK"),
    ("Store rows", f"{n_stores}", "one per store", "OK"),
    ("Weeks with sales", f"{sales_weeks}", "2010-02-05 -> 2012-10-26 (143 consecutive Fridays)", "OK"),
    ("Feature-only future weeks", f"{future_weeks}", "2012-11-02 -> 2013-07-26; no sales, excluded from training", "Noted"),
    ("Stores", f"{sales['Store'].nunique()}", "IDs 1-45", "OK"),
    ("Departments", f"{sales['Dept'].nunique()}", "IDs 1-99 with gaps; 70 carry >= $10k/week", "Noted"),
    ("Store-department series", f"{sales.groupby(['Store', 'Dept']).ngroups:,}", "not a full 45 x 81 grid", "Noted"),
    ("Duplicate (Store, Dept, Date) rows", f"{int(sales.duplicated(['Store', 'Dept', 'Date']).sum())}", "none", "OK"),
    ("Duplicate (Store, Date) feature rows", f"{int(feat.duplicated(['Store', 'Date']).sum())}", "none", "OK"),
    ("Negative Weekly_Sales rows", f"{neg_rows:,} ({neg_rows / n_sales * 100:.2f}%)", "returns / reversals; retained as real values", "Noted"),
    ("Zero Weekly_Sales rows", f"{zero_rows}", "no sales recorded in the week", "Noted"),
    ("Rows with any markdown (sales window)", f"{md_rows_in_window:,} of {len(feat_sales_window):,} ({md_share * 100:.1f}%)", f"all store-weeks from {md_start.date()} onward; missing before = no markdown programme", "Noted"),
    ("CPI / Unemployment missing in sales window", f"{cpi_missing_in_window}", "all 585 missing rows are future weeks after 2013-05-03", "OK"),
    ("Holiday weeks in sales window", f"{len(holiday_dates)}", "Super Bowl, Labor Day, Thanksgiving, Christmas (2012 Christmas after data end)", "Noted"),
], columns=["Check", "Result", "Interpretation", "Status"])
save_table(checks, "data_quality_checks.csv")

H["data"] = {
    "sales_rows": int(n_sales), "feature_rows": int(n_feat), "stores": int(n_stores),
    "weeks": int(sales_weeks), "future_weeks": int(future_weeks),
    "series": int(sales.groupby(["Store", "Dept"]).ngroups),
    "depts": int(sales["Dept"].nunique()),
    "start": str(sales["Date"].min().date()), "end": str(sales["Date"].max().date()),
    "holiday_weeks": len(holiday_dates),
    "neg_rows": neg_rows, "neg_share_pct": round(neg_rows / n_sales * 100, 2),
    "zero_rows": zero_rows,
    "md_rows": md_rows_in_window, "md_share_pct": round(md_share * 100, 1),
    "md_start": str(md_start.date()),
    "cpi_missing_in_window": cpi_missing_in_window,
    "future_features_start": str(feat.loc[feat["Date"] > sales["Date"].max(), "Date"].min().date()),
    "future_features_end": str(feat["Date"].max().date()),
    "total_sales_bn": round(sales["Weekly_Sales"].sum() / 1e9, 2),
}
print(checks.to_string(index=False))
""")

md(r"""
**What the audit tells us**

1. **The sales table is clean.** It has no duplicate keys and no missing target. The 421,570 rows form 3,331 store–department series over 143 consecutive Fridays.
2. **Missing markdowns have a structural cause.** All 4,050 store-weeks from 2011-11-11 to the end of the feature table have at least one markdown value (2,295 of them are inside the sales window). Everything before is `NaN` because the markdown programme had not started. I fill these with zero and add a "markdown era" flag. Imputing a mean would invent promotions that never happened.
3. **CPI and unemployment are missing only for 13 future weeks in 2013**, outside the sales window. Those weeks are not used anywhere in this project.
4. **1,285 rows (0.30%) have negative sales.** They are returns and reversals concentrated in a few departments (for example Dept 47 and Dept 32). They are valid accounting values, so they stay. They are also why a log target does not fit.
5. **The data ends on 2012-10-26**, so the 2012 holiday season (Thanksgiving, Christmas) is not in the sales data. A holdout that ends in October cannot test peak-season accuracy. Section 6.6 tests the peak separately, and Section 8 returns to this limitation.
""")

code(r"""
# --- markdown coverage & missingness figure ---------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))

ax = axes[0]
md_weekly = feat.groupby("Date")[MD_COLS].apply(lambda d: d.notna().any(axis=1).mean() * 100)
ax.fill_between(md_weekly.index, md_weekly.values, color=TEAL, alpha=0.25)
ax.plot(md_weekly.index, md_weekly.values, color=TEAL, lw=2.2)
ax.axvline(md_start, color=CORAL, ls="--", lw=1.4)
ax.text(md_start, 55, " markdowns start\n 2011-11-11", color=CORAL, fontsize=9, va="center")
ax.set_title("A. Share of stores reporting any markdown, by week")
ax.set_ylabel("% of 45 stores")
ax.set_ylim(-3, 108)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))

ax = axes[1]
miss = pd.DataFrame({
    "column": ["MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5", "CPI", "Unemployment", "Temperature", "Fuel_Price"],
    "missing_pct": [
        feat["MarkDown1"].isna().mean() * 100, feat["MarkDown2"].isna().mean() * 100,
        feat["MarkDown3"].isna().mean() * 100, feat["MarkDown4"].isna().mean() * 100,
        feat["MarkDown5"].isna().mean() * 100, feat["CPI"].isna().mean() * 100,
        feat["Unemployment"].isna().mean() * 100, feat["Temperature"].isna().mean() * 100,
        feat["Fuel_Price"].isna().mean() * 100,
    ],
})
colors = [CORAL if v > 0 else TEAL for v in miss["missing_pct"]]
ax.barh(miss["column"][::-1], miss["missing_pct"][::-1], color=colors[::-1], height=0.62)
for i, v in enumerate(miss["missing_pct"][::-1]):
    ax.text(v + 1.2, i, f"{v:.1f}%", va="center", fontsize=8.5, color="#374151")
ax.set_xlim(0, 75)
ax.set_title("B. Missing values by column, all 8,190 feature rows")
ax.set_xlabel("% missing")
ax.grid(axis="y", visible=False)
fig.suptitle("Data coverage: structural markdown gaps, no missingness in the sales window", fontsize=13, fontweight="bold", color=NAVY, y=1.03)
fig.tight_layout()
savefig(fig, "fig_01_data_coverage.png")
print("saved fig_01_data_coverage.png")
""")

# =============================================================================
# SECTION 3 - EDA
# =============================================================================
md(r"""
## ***2. Understanding Your Variables***
""")

code(r"""
# --- columns --------------------------------------------------------------------
print("sales   :", list(sales.columns)); print("features:", list(feat.columns)); print("stores  :", list(stores.columns))
""")

code(r"""
# --- describe -------------------------------------------------------------------
display(sales[["Weekly_Sales"]].describe().T)
display(feat.drop(columns=["Store"]).describe(include="number").T)
display(stores[["Size"]].describe().T)
""")

md(r"""
### Variables Description

| Variable | Table | Meaning |
|---|---|---|
| `Store`, `Dept` | sales | Anonymous store (1-45) and department IDs. Treated as categories, not quantities |
| `Date` | all | Friday that ends the sales week |
| `Weekly_Sales` | sales | Target: sales in dollars for one department in one store in one week. Negative values are returns |
| `IsHoliday` | sales, features | True for the weeks of the Super Bowl, Labor Day, Thanksgiving and the week *after* Christmas |
| `Temperature`, `Fuel_Price` | features | Regional average temperature (F) and fuel price in that week |
| `MarkDown1` to `MarkDown5` | features | Dollars of promotional markdown in five anonymous categories, recorded from 11 Nov 2011 |
| `CPI`, `Unemployment` | features | Regional consumer price index and unemployment rate (%) |
| `Type`, `Size` | stores | Store format (A, B, C) and floor area in square feet |
""")

md(r"""
### Check Unique Values for each variable.
""")

code(r"""
# --- unique values --------------------------------------------------------------
uniq = pd.concat([sales.nunique().rename("sales"), feat.nunique().rename("features"), stores.nunique().rename("stores")], axis=1)
print(uniq.astype("Int64").to_string())
print("\nStore formats:", stores["Type"].value_counts().to_dict(), "| holiday weeks in the sales window:", int(sales.loc[sales["IsHoliday"], "Date"].nunique()))
""")

md(r"""
## 3. ***Data Wrangling***
""")

md(r"""
### Data Wrangling Code
""")

code(r"""
# --- one tidy store-department-week table, with every step checked ---------------
wr = sales.merge(feat.drop(columns=["IsHoliday"]), on=["Store", "Date"], how="left", validate="many_to_one")
wr = wr.merge(stores, on="Store", how="left", validate="many_to_one")
assert len(wr) == len(sales), "the joins must not add or drop sales rows"

flag_check = sales.merge(feat[["Store", "Date", "IsHoliday"]], on=["Store", "Date"], suffixes=("_s", "_f"))
print("Holiday flag agrees in both tables:", bool((flag_check["IsHoliday_s"] == flag_check["IsHoliday_f"]).all()))

md_present = wr[MD_COLS].notna().any(axis=1)
print("Markdown rows before 2011-11-11:", int(md_present[wr["Date"] < "2011-11-11"].sum()), "| after:", f"{md_present[wr['Date'] >= '2011-11-11'].mean() * 100:.0f}% have at least one value")
wr[MD_COLS] = wr[MD_COLS].fillna(0)
wr["markdown_era"] = (wr["Date"] >= "2011-11-11").astype(int)
print("Negative markdown values:", int((wr[MD_COLS] < 0).any(axis=1).sum()), "rows | missing values left:", int(wr.isna().sum().sum()))
print("Rows, columns:", wr.shape, "| negative sales rows:", int((wr["Weekly_Sales"] < 0).sum()), "| total sales:", f"${wr['Weekly_Sales'].sum() / 1e9:.2f}B")
display(wr.head(3))
""")

md(r"""
### What all manipulations have you done and insights you found?

- **Dates** are parsed day-first and joined on `(Store, Date)`. The join keeps exactly 421,570 sales rows.
- **The holiday flag** is identical in the two tables, so one copy is dropped.
- **Missing markdowns** are filled with zero and a `markdown_era` flag is added. They are missing because the programme had not started, so an average or a nearest-neighbour value would invent promotions.
- **CPI and unemployment** have no gaps in the sales window, so nothing is imputed.
- **Negative sales** stay. They are returns, and removing them would overstate department totals.
- **Insight:** the data ends in October 2012. It holds two complete Christmas seasons, which limits what any model can learn about the peak.
""")

md(r"""
## ***4. Data Vizualization, Storytelling & Experimenting with charts : Understand the relationships between variables***

Each chart below answers the template's three questions. Charts that belong to a model, such as segment profiles and forecast errors, are in Section 6 beside the code that produces them.
""")

md(r"""
#### Chart - 1: Weekly chain sales
""")

code(r"""
# --- weekly chain total ------------------------------------------------------
chain = sales.groupby("Date")["Weekly_Sales"].sum().rename("Weekly_Sales")
chain_df = chain.to_frame()
chain_df["rolling_4w"] = chain_df["Weekly_Sales"].rolling(4, center=False).mean()
chain_df["IsHoliday"] = chain_df.index.isin(holiday_dates)
chain_df["year"] = chain_df.index.year

fig, ax = plt.subplots(figsize=(13, 5.0))
for y in sorted(chain_df["year"].unique()):
    sub = chain_df[chain_df["year"] == y]
    ax.plot(sub.index, sub["Weekly_Sales"] / 1e6, color=TEAL if y != 2012 else CORAL, lw=2.2, label=str(y))
    ax.scatter(sub.loc[sub["IsHoliday"]].index, sub.loc[sub["IsHoliday"], "Weekly_Sales"] / 1e6,
               s=42, zorder=5, color=NAVY if y != 2012 else CORAL, edgecolor="white", linewidth=0.8,
               label="Flagged holiday week" if y == 2010 else None)
for ds, off in [("2010-11-26", (0, 12)), ("2010-12-24", (0, 11)), ("2011-11-25", (0, 12)), ("2011-12-23", (0, 11))]:
    d = pd.Timestamp(ds)
    ax.annotate(f"${chain_df.loc[d, 'Weekly_Sales'] / 1e6:.1f}M\n{d.strftime('%d %b %Y')}",
                xy=(d, chain_df.loc[d, "Weekly_Sales"] / 1e6), xytext=off, textcoords="offset points",
                ha="center", fontsize=7.8, color=NAVY, fontweight="bold")
ax.annotate("post-Christmas week\n(flagged holiday)", xy=(pd.Timestamp("2010-12-31"), 40.4), xytext=(0, -36),
            textcoords="offset points", ha="center", fontsize=7.6, color=CORAL)
ax.set_title("Weekly chain sales: Thanksgiving and the pre-Christmas weeks dominate; the flagged 'Christmas' weeks are post-Christmas dips")
ax.set_ylabel("Weekly sales ($ millions)")
ax.set_xlabel("")
ax.legend(title="Year", ncol=2, loc="upper left", fontsize=8.5)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
ax.set_ylim(33, 89)
fig.tight_layout()
savefig(fig, "fig_02_weekly_chain_sales.png")

peak_week = chain.idxmax()
trough_week = chain.idxmin()
# the two pre-Christmas shopping weeks are NOT flagged as holidays - quantify their lift
prechristmas = {}
for ds in ["2010-12-24", "2011-12-23"]:
    d = pd.Timestamp(ds)
    i = list(chain.index).index(d)
    adj = (chain.iloc[i - 1] + chain.iloc[i + 1]) / 2
    prechristmas[ds] = {"sales_m": round(float(chain.loc[d] / 1e6), 1), "lift_pct": round(float((chain.loc[d] / adj - 1) * 100), 1)}
H["eda"] = {
    "chain_mean_m": round(chain.mean() / 1e6, 2),
    "chain_peak_date": str(peak_week.date()), "chain_peak_m": round(chain.max() / 1e6, 1),
    "chain_trough_date": str(trough_week.date()), "chain_trough_m": round(chain.min() / 1e6, 1),
    "weekly_min_m": round(chain.min() / 1e6, 1), "weekly_max_m": round(chain.max() / 1e6, 1),
    "prechristmas": prechristmas,
}
print(f"Chain sales: mean ${chain.mean()/1e6:.2f}M/week, peak ${chain.max()/1e6:.1f}M on {peak_week.date()}, "
      f"trough ${chain.min()/1e6:.1f}M on {trough_week.date()}")
print("Pre-Christmas weeks (NOT holiday-flagged):", prechristmas)
""")

md(r"""
##### 1. Why did you pick the specific chart?

A line chart over all 143 weeks shows level, trend and exceptional weeks at once, and lets me overlay the holiday flag to test whether it marks the real peaks.

##### 2. What is/are the insight(s) found from the chart?

The chain sells roughly $46–48M in a typical week. The two largest weeks in the dataset are not the weeks it flags as holidays:

- **Pre-Christmas weeks:** the week ending 24 Dec 2010 sold $80.9M (+58% vs adjacent weeks) and the week ending 23 Dec 2011 sold $77.0M (+45%). These are the true demand peaks, and neither carries `IsHoliday = TRUE`.
- **Thanksgiving weeks** (which include Black Friday) sold $65.8M in 2010 (+38.5%) and $66.6M in 2011 (+39.0%). These are flagged.
- **The flagged "Christmas" week** is the week after Christmas (ending 31 Dec 2010: $40.4M, −34.6%, and ending 30 Dec 2011: $46.0M, −24.5%). Shopping is already done, and it is one of the weakest weeks of the year.

This changes how the results should be read. The features include week of year and 52-week lags, so the model can learn the pre-Christmas ramp. The official WMAE metric (5x weight on flagged holiday weeks) puts extra weight on the dip after Christmas and none on the peak before it. Any holiday analysis that relies only on `IsHoliday` misses the biggest weeks of the year. Total sales are ~$6.74B over 143 weeks. On matched weeks 1–43, 2012 ran 2.6% above 2011, and 2011 ran above 2010.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

Yes. Stock and staff should be planned around the weeks before Christmas, which the flag misses. The risk of negative growth is real if a planner trusts the flag: they would prepare for the week after Christmas, when sales drop by 25 to 35%.
""")

md(r"""
#### Chart - 2: Monthly seasonality index
""")

code(r"""
# --- monthly seasonality (complete years 2010 and 2011 only) ----------------
complete = chain_df[chain_df["year"].isin([2010, 2011])].copy()
complete["month"] = complete.index.month
monthly = complete.groupby("month")["Weekly_Sales"].agg(["mean", "std", "count"])
overall_mean = complete["Weekly_Sales"].mean()
monthly["index"] = monthly["mean"] / overall_mean
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

fig, ax = plt.subplots(figsize=(10.5, 4.2))
colors = [CORAL if v > 1.08 else (TEAL if v < 0.95 else "#9AA3AF") for v in monthly["index"]]
bars = ax.bar(month_names, monthly["index"], color=colors, width=0.66)
ax.axhline(1.0, color=NAVY, lw=1.1, ls="--")
for b, v in zip(bars, monthly["index"]):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.2f}", ha="center", fontsize=8.5, color="#374151")
ax.set_title("Seasonality index: average weekly chain sales by month / overall average (2010-2011)")
ax.set_ylabel("Index (1.00 = average week)")
ax.set_ylim(0.8, 1.38)
ax.grid(axis="x", visible=False)
fig.tight_layout()
savefig(fig, "fig_03_monthly_seasonality.png")

H["eda"]["month_index"] = {month_names[m - 1]: round(float(monthly.loc[m, "index"]), 2) for m in monthly.index}
H["eda"]["dec_index_chain"] = round(float(monthly.loc[12, "index"]), 2)
H["eda"]["jan_index_chain"] = round(float(monthly.loc[1, "index"]), 2)
print(monthly.round(2).to_string())
""")

md(r"""
##### 1. Why did you pick the specific chart?

An index against the average week makes months comparable and uses only the two complete years.

##### 2. What is/are the insight(s) found from the chart?

December is the strongest month (index 1.22, or +22% against the average week) and January the weakest (0.86). November is raised (1.09) by Thanksgiving week, and every other month sits within 7% of the average. The swing from December to January is the largest predictable seasonal effect in the chain, which is why calendar features and 52-week lags matter so much in Section 6.5.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

Yes. It gives a simple monthly budget shape. January is the negative signal: carrying December stock levels into January ties up cash in the weakest month.
""")

md(r"""
#### Chart - 3: Holiday lift against adjacent weeks
""")

code(r"""
# --- holiday lift -------------------------------------------------------------
hol_rows = []
for d in holiday_dates:
    i = list(chain.index).index(d)
    if 0 < i < len(chain) - 1:
        adj = (chain.iloc[i - 1] + chain.iloc[i + 1]) / 2
        hol_rows.append({"Date": d, "holiday": d.strftime("%d %b %Y"), "chain_total_m": chain.iloc[i] / 1e6,
                         "chain_lift_pct": (chain.iloc[i] / adj - 1) * 100})
hol_df = pd.DataFrame(hol_rows)

# robust store-dept median lift by holiday date
sd = sales.sort_values(["Store", "Dept", "Date"]).copy()
sd["prev"] = sd.groupby(["Store", "Dept"])["Weekly_Sales"].shift(1)
sd["next"] = sd.groupby(["Store", "Dept"])["Weekly_Sales"].shift(-1)
sd["adj"] = (sd["prev"] + sd["next"]) / 2
sd["lift"] = sd["Weekly_Sales"] / sd["adj"].where(sd["adj"] > 0) - 1
hol_lift = sd[sd["IsHoliday"]].groupby("Date")["lift"].agg(["median", "mean", "count"]).reset_index()
hol_lift["median_pct"] = hol_lift["median"] * 100
hol_lift["mean_pct"] = hol_lift["mean"] * 100
hol_lift["holiday"] = hol_lift["Date"].dt.strftime("%d %b %Y")
hol_merged = hol_df.merge(hol_lift[["Date", "median_pct", "mean_pct", "count"]], on="Date", how="left")
save_table(hol_merged, "holiday_lift.csv")

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.3))
ax = axes[0]
colors = [CORAL if v > 10 else (TEAL if v > 0 else "#9AA3AF") for v in hol_df["chain_lift_pct"]]
bars = ax.bar(range(len(hol_df)), hol_df["chain_lift_pct"], color=colors, width=0.66)
ax.set_xticks(range(len(hol_df)))
ax.set_xticklabels([d.strftime("%d %b\n%Y") for d in hol_df["Date"]], fontsize=8)
ax.axhline(0, color=NAVY, lw=1)
for b, v in zip(bars, hol_df["chain_lift_pct"]):
    ax.text(b.get_x() + b.get_width() / 2, v + (1.8 if v >= 0 else -4.6), f"{v:+.1f}%", ha="center", fontsize=8.2, color="#374151")
ax.set_title("A. Chain-level holiday lift vs adjacent weeks")
ax.set_ylabel("% change vs mean of previous and next week")
ax.set_ylim(-42, 48)
ax.grid(axis="x", visible=False)

ax = axes[1]
ax.plot(hol_lift["Date"], hol_lift["median_pct"], marker="o", color=TEAL, lw=2, label="Median store-dept lift")
ax.plot(hol_merged["Date"], hol_merged["mean_pct"], marker="s", color=CORAL, lw=1.6, ls="--", label="Mean store-dept lift")
ax.axhline(0, color=NAVY, lw=1)
ax.set_title("B. Store-department holiday lift: median vs mean")
ax.set_ylabel("% change vs adjacent weeks")
ax.legend(loc="lower left", fontsize=8.5)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
fig.suptitle("Holiday effects are large, date-specific and skewed", fontsize=13, fontweight="bold", color=NAVY, y=1.03)
fig.tight_layout()
savefig(fig, "fig_04_holiday_lift.png")

H["eda"]["holiday_chain_lift"] = {r["holiday"]: round(r["chain_lift_pct"], 1) for _, r in hol_df.iterrows()}
H["eda"]["thanksgiving_lift"] = {r["holiday"]: round(r["chain_lift_pct"], 1) for _, r in hol_df.iterrows() if "Nov" in r["holiday"]}
H["eda"]["christmas_lift"] = {r["holiday"]: round(r["chain_lift_pct"], 1) for _, r in hol_df.iterrows() if "Dec" in r["holiday"]}
print(hol_merged[["holiday", "chain_total_m", "chain_lift_pct", "median_pct", "mean_pct"]].round(1).to_string(index=False))
""")

md(r"""
##### 1. Why did you pick the specific chart?

Bars per holiday date compare each flagged week with its neighbours, so the effect is not mixed with yearly growth.

##### 2. What is/are the insight(s) found from the chart?

Two points matter for anomaly detection. First, the chain-level holiday effect is large and easy to see: Thanksgiving +38.5%/+39.0%, Christmas −34.6%/−24.5%, Labor Day +1.1% to +5.8%, Super Bowl −1.4% to +3.9%. Second, the store-department mean lift is much noisier than the median. For 2011-11-25 the mean is +46.8% and the median +13.0%, because a small number of gift and seasonal series multiply their sales and ratios explode for very small series. An outlier detector that ignores the calendar will label real Black Friday spikes as anomalies, and an average of percentage lifts can mislead. Section 6.1 handles both.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

Yes. Thanksgiving needs stock before the week starts. The flagged Christmas week shows negative growth against its neighbours every year, so extra stock there would be waste.
""")

md(r"""
#### Chart - 4: Sales distribution and store format
""")

code(r"""
# --- sales distribution & store format --------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
ax = axes[0]
pos = sales.loc[sales["Weekly_Sales"] > 0, "Weekly_Sales"]
ax.hist(np.log10(pos), bins=60, color=TEAL, alpha=0.85, edgecolor="white", linewidth=0.3)
ax.axvline(np.log10(sales["Weekly_Sales"].median()), color=CORAL, ls="--", lw=1.8,
           label=f"median ${sales['Weekly_Sales'].median():,.0f}")
ax.axvline(np.log10(sales["Weekly_Sales"].mean()), color=NAVY, ls=":", lw=1.8,
           label=f"mean ${sales['Weekly_Sales'].mean():,.0f}")
ax.set_title("A. Weekly sales per store-department (log10 scale)")
ax.set_xlabel("log10(weekly sales $)")
ax.set_ylabel("rows")
ax.legend(fontsize=8.5)
ax.text(0.02, 0.95, f"{(sales['Weekly_Sales'] <= 0).sum():,} rows <= $0 (returns/zeros) excluded from log axis",
        transform=ax.transAxes, fontsize=8, color=SLATE, va="top")

ax = axes[1]
store_week = sales.groupby(["Store", "Date"])["Weekly_Sales"].sum().reset_index()
store_week = store_week.merge(stores, on="Store", how="left")
order = ["A", "B", "C"]
sns.boxplot(data=store_week, x="Type", y="Weekly_Sales", order=order, palette={"A": TEAL, "B": "#4C6FFF", "C": AMBER}, ax=ax, width=0.55, showfliers=False)
ax.set_yscale("log")
ax.set_title("B. Store-week total sales by store format (log scale)")
ax.set_xlabel("Store type")
ax.set_ylabel("Weekly store sales ($, log)")
fig.tight_layout()
savefig(fig, "fig_05_sales_distribution.png")

fig, ax = plt.subplots(figsize=(9.5, 5.2))
store_avg = store_week.groupby(["Store", "Type", "Size"])["Weekly_Sales"].mean().reset_index()
for t, color in zip(["A", "B", "C"], [TEAL, "#4C6FFF", AMBER]):
    sub = store_avg[store_avg["Type"] == t]
    ax.scatter(sub["Size"] / 1000, sub["Weekly_Sales"] / 1e6, s=70, color=color, edgecolor="white", linewidth=0.9, label=f"Type {t} (n={len(sub)})")
corr = stats.pearsonr(store_avg["Size"], store_avg["Weekly_Sales"])
rho = stats.spearmanr(store_avg["Size"], store_avg["Weekly_Sales"])
ax.set_title(f"Store size explains most scale differences (Pearson r = {corr.statistic:.2f}, Spearman rho = {rho.statistic:.2f})")
ax.set_xlabel("Store size (thousand sq ft)")
ax.set_ylabel("Average weekly store sales ($ millions)")
ax.legend(title="Store format")
fig.tight_layout()
savefig(fig, "fig_06_store_format.png")

H["eda"]["sales_median"] = round(float(sales["Weekly_Sales"].median()), 2)
H["eda"]["sales_mean"] = round(float(sales["Weekly_Sales"].mean()), 2)
H["eda"]["sales_max"] = round(float(sales["Weekly_Sales"].max()), 2)
H["eda"]["sales_min"] = round(float(sales["Weekly_Sales"].min()), 2)
H["eda"]["size_sales_pearson"] = round(float(corr.statistic), 3)
H["eda"]["type_counts"] = stores["Type"].value_counts().to_dict()
H["eda"]["type_sizes"] = {t: {"mean": int(stores.loc[stores["Type"] == t, "Size"].mean()), "min": int(stores.loc[stores["Type"] == t, "Size"].min()), "max": int(stores.loc[stores["Type"] == t, "Size"].max())} for t in order}
print(store_avg.groupby("Type").agg(n=("Store", "size"), avg_size=("Size", "mean"), avg_weekly=("Weekly_Sales", "mean")).round(0).to_string())
print(f"Size vs average weekly sales: Pearson r = {corr.statistic:.3f}, Spearman rho = {rho.statistic:.3f}")
""")

md(r"""
##### 1. Why did you pick the specific chart?

A log-scale histogram and box plots suit a target that spans several orders of magnitude and three formats.

##### 2. What is/are the insight(s) found from the chart?

Sales are heavily right-skewed. Median store–department weekly sales are $7,612, the mean is $15,981, and the largest row exceeds $693k. Formats A (22 stores, ~177k sq ft average), B (17 stores, ~101k sq ft) and C (6 stores, ~41k sq ft) explain most of the scale, and store size correlates r = 0.85 (Spearman 0.82) with average weekly store sales. Size is useful for forecasting the level of sales. In a segmentation it would dominate every cluster, so Section 6.2 combines scale with efficiency, growth, volatility, seasonality, markdown intensity and local economic conditions.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

Yes. Targets should be set by format and size, not one chain average. The long left tail contains returns, which would hurt a model that assumed positive sales.
""")

md(r"""
#### Chart - 5: Top departments by share of sales
""")

code(r"""
# --- top departments & top stores -------------------------------------------
dept_tot = sales.groupby("Dept")["Weekly_Sales"].agg(["sum", "mean", "count"]).sort_values("sum", ascending=False)
store_tot = sales.groupby("Store")["Weekly_Sales"].sum().sort_values(ascending=False)
top_depts = dept_tot.head(12).reset_index()
top_depts["share_pct"] = top_depts["sum"] / sales["Weekly_Sales"].sum() * 100
save_table(top_depts, "top_departments.csv")

fig, ax = plt.subplots(figsize=(10, 4.2))
bars = ax.bar([f"Dept {int(d)}" for d in top_depts["Dept"]], top_depts["sum"] / 1e6, color=TEAL, width=0.68)
for b, s in zip(bars, top_depts["share_pct"]):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{s:.1f}%", ha="center", fontsize=8.3, color="#374151")
ax.set_title("Top 12 departments by total sales (share of chain sales labelled)")
ax.set_ylabel("Total sales ($ millions)")
ax.set_xlabel("")
ax.grid(axis="x", visible=False)
fig.tight_layout()
savefig(fig, "fig_07_top_departments.png")

H["eda"]["top_depts"] = [{"dept": int(r["Dept"]), "sales_m": round(r["sum"] / 1e6, 1), "share_pct": round(r["share_pct"], 1)} for _, r in top_depts.head(8).iterrows()]
H["eda"]["top12_dept_share_pct"] = round(float(top_depts["share_pct"].sum()), 1)
H["eda"]["store_total_min_m"] = round(store_tot.min() / 1e6, 1)
H["eda"]["store_total_max_m"] = round(store_tot.max() / 1e6, 1)
print(f"Top 12 departments = {top_depts['share_pct'].sum():.1f}% of chain sales. Store totals range "
      f"${store_tot.min()/1e6:.1f}M to ${store_tot.max()/1e6:.1f}M.")
""")

md(r"""
##### 1. Why did you pick the specific chart?

A ranked bar chart is the clearest way to show concentration.

##### 2. What is/are the insight(s) found from the chart?

Demand is concentrated. The top 12 departments account for roughly half of chain sales (Dept 92 alone ~7%). The department IDs are anonymised, so the analysis treats them as categories and not as named product lines. Store totals range from $37M to $301M over 143 weeks, an 8x spread. The largest departments also dominate the forecast error (Section 6.5), so service-level targets should follow department value.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

Yes. Protecting about a dozen departments protects half of revenue. The same concentration is a risk: a stock-out in one of them has an outsized cost.
""")

# =============================================================================
# SECTION 4 - TIME SERIES
# =============================================================================
md(r"""
### Time-based patterns

The brief asks for time-based anomaly detection and an understanding of store and department performance over time. Before modelling, I describe the chain series with a week-of-year seasonal profile, a 13-week moving-average trend, autocorrelation and a year-over-year view.

> **Why not STL?** I tried a 52-week robust STL decomposition first and rejected it (the code cell below reproduces it). With only 143 weeks (2.75 annual cycles), the seasonal component absorbed the level difference between years (seasonal half-amplitude ≈ $21M), the trend collapsed to a near-flat $47–48.5M line, and 29 residual "anomalies" clustered across 2011. That is a side effect of too few cycles and not a finding. I use a fixed week-of-year profile estimated from the two complete years (2010–2011) plus a 13-week centred moving average for the trend. Both are stable and easy to explain to a planner.
""")

code(r"""
# --- the STL attempt, kept as evidence -----------------------------------------
stl_res = STL(chain, period=52, robust=True).fit()
_r = stl_res.resid - stl_res.resid.median()
_z = _r / (1.4826 * _r.abs().median())
stl_flags = _z.abs() > 3.5
print(f"Seasonal half-amplitude ${(stl_res.seasonal.max() - stl_res.seasonal.min()) / 2 / 1e6:.1f}M; trend ${stl_res.trend.min() / 1e6:.1f}M to ${stl_res.trend.max() / 1e6:.1f}M")
print("Residual outliers by year:", stl_flags.groupby(stl_flags.index.year).sum().to_dict(), "-> all in one year, a sign of too few cycles")
""")

md(r"""
#### Chart - 6: Week-of-year profile and year overlay
""")

code(r"""
# --- week-of-year seasonal profile and trend --------------------------------
chain_df["year"] = chain_df.index.year
chain_df["week"] = chain_df.index.isocalendar().week.astype(int)
complete_years = chain_df[chain_df["year"].isin([2010, 2011])].copy()
week_profile = complete_years.groupby("week")["Weekly_Sales"].agg(["mean", "count"])
overall_mean = complete_years["Weekly_Sales"].mean()
week_profile["index"] = week_profile["mean"] / overall_mean
chain_df["trend_13w"] = chain_df["Weekly_Sales"].rolling(13, center=True).mean()

fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6))
ax = axes[0]
bar_colors = [CORAL if w in (49, 50, 51) else (AMBER if w == 47 else (TEAL if w in (1, 2, 3, 4) else "#9AA3AF")) for w in week_profile.index]
ax.bar(week_profile.index, week_profile["mean"] / 1e6, color=bar_colors, width=0.8)
for w, label, dy in [(47, "Thanksgiving\nweek 47: $66.2M", 8), (51, "Pre-Christmas\nweek 51: $79.0M", 5), (52, "week 52: $43.2M", 5), (3, "weeks 1-4:\n$40-41M", 5)]:
    ax.annotate(label, xy=(w, week_profile.loc[w, "mean"] / 1e6), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7.4, color=NAVY, fontweight="bold")
ax.set_title("A. Week-of-year seasonal profile (2010-2011 average, 52 weeks)")
ax.set_xlabel("ISO week of year")
ax.set_ylabel("Average weekly chain sales ($M)")
ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 52])
ax.set_ylim(34, 92)

ax = axes[1]
for y, color in [(2010, TEAL), (2011, "#4C6FFF"), (2012, CORAL)]:
    sub = chain_df[chain_df["year"] == y]
    ax.plot(sub["week"], sub["Weekly_Sales"] / 1e6, color=color, lw=2.0, label=f"{y}")
ax.set_title("B. Same weeks across years: 2011 ran above 2010; 2012 tracked 2011")
ax.set_xlabel("ISO week of year")
ax.set_ylabel("Weekly chain sales ($M)")
ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 52])
ax.legend(title="Year", fontsize=8.5)
fig.suptitle("Seasonality is dominated by the pre-Christmas ramp and Thanksgiving, not by the flagged post-Christmas week", fontsize=12.8, fontweight="bold", color=NAVY, y=1.03)
fig.tight_layout()
savefig(fig, "fig_08_week_of_year_profile.png")

matched_2012 = chain_df.loc[chain_df["year"] == 2012, "Weekly_Sales"]
matched_2011 = chain_df.loc[(chain_df["year"] == 2011) & (chain_df["week"] <= 43), "Weekly_Sales"]
H["timeseries"] = {
    "week51_mean_m": round(float(week_profile.loc[51, "mean"] / 1e6), 1),
    "week47_mean_m": round(float(week_profile.loc[47, "mean"] / 1e6), 1),
    "week52_mean_m": round(float(week_profile.loc[52, "mean"] / 1e6), 1),
    "week4_mean_m": round(float(week_profile.loc[4, "mean"] / 1e6), 1),
    "profile_peak_week": int(week_profile["mean"].idxmax()),
    "profile_trough_week": int(week_profile["mean"].idxmin()),
    "profile_peak_m": round(float(week_profile["mean"].max() / 1e6), 1),
    "profile_trough_m": round(float(week_profile["mean"].min() / 1e6), 1),
    "trend_start_m": round(float(chain_df["trend_13w"].dropna().iloc[0] / 1e6), 1),
    "trend_end_m": round(float(chain_df["trend_13w"].dropna().iloc[-1] / 1e6), 1),
    "trend_min_m": round(float(chain_df["trend_13w"].min() / 1e6), 1),
    "trend_max_m": round(float(chain_df["trend_13w"].max() / 1e6), 1),
    "matched_yoy_2012_pct": round(float((matched_2012.mean() / matched_2011.mean() - 1) * 100), 2),
}
print(f"Seasonal profile: peak week {H['timeseries']['profile_peak_week']} (${H['timeseries']['profile_peak_m']}M), "
      f"week 47 (${H['timeseries']['week47_mean_m']}M), week 52 (${H['timeseries']['week52_mean_m']}M), "
      f"trough week {H['timeseries']['profile_trough_week']} (${H['timeseries']['profile_trough_m']}M)")
print(f"13-week moving-average trend: ${H['timeseries']['trend_start_m']}M at the start to ${H['timeseries']['trend_end_m']}M at the end "
      f"(range ${H['timeseries']['trend_min_m']}M-${H['timeseries']['trend_max_m']}M)")
print(f"Matched-week YoY (2012 vs 2011, weeks 1-43): {H['timeseries']['matched_yoy_2012_pct']:+.2f}%")
""")

md(r"""
##### 1. Why did you pick the specific chart?

The average per week number shows the annual shape directly, without needing the many cycles a decomposition requires.

##### 2. What is/are the insight(s) found from the chart?

The week-of-year profile is sharp:

- **Week 51 (pre-Christmas) averages $79.0M**, the strongest week and 67% above the average week.
- **Week 47 (Thanksgiving) averages $66.2M** (+40%), and weeks 49–50 build the pre-Christmas ramp ($55.6M, $61.0M).
- **Week 52 (flagged, after Christmas) averages $43.2M**, and weeks 1–4 are the weakest of the year ($40–41M).
- **The trend is almost flat.** The 13-week moving average is $46.4M at the start and $46.3M at the end, with a high of $52.4M around December–January. Sales move with the season, and there is no strong long-term growth.
- **On matched weeks 1–43**, 2012 ran +2.6% above 2011, and 2011 ran above 2010. The 52-week lags and week-of-year terms give the forecast this level information.

The calendar explains most of what looks like a "spike" in raw sales, and the biggest spikes are not in the holiday flag. Time-based anomaly detection should therefore work on seasonally adjusted residuals, which is what Section 6.1 does.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

Yes. It is the planning calendar for the year. It also shows no strong growth trend, so expansion cannot be assumed from this data.
""")

md(r"""
#### Chart - 7: Autocorrelation
""")

code(r"""
# --- ACF / PACF --------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.8))
plot_acf(chain, lags=40, ax=axes[0, 0], color=TEAL, title="ACF: weekly chain sales (levels)")
plot_pacf(chain, lags=40, ax=axes[0, 1], color=TEAL, title="PACF: weekly chain sales (levels)", method="ywm")
plot_acf(chain.diff().dropna(), lags=40, ax=axes[1, 0], color=CORAL, title="ACF: first difference")
plot_pacf(chain.diff().dropna(), lags=40, ax=axes[1, 1], color=CORAL, title="PACF: first difference", method="ywm")
for ax in axes.ravel():
    ax.set_xlabel("Lag (weeks)")
fig.suptitle("Autocorrelation: moderate persistence and a clear lag-52 seasonal echo", fontsize=13, fontweight="bold", color=NAVY, y=1.02)
fig.tight_layout()
savefig(fig, "fig_09_acf_pacf.png")

acf_vals = __import__("statsmodels.tsa.stattools", fromlist=["acf"]).acf(chain, nlags=54)
acf_diff = __import__("statsmodels.tsa.stattools", fromlist=["acf"]).acf(chain.diff().dropna(), nlags=10)
H["timeseries"]["acf_lag1"] = round(float(acf_vals[1]), 3)
H["timeseries"]["acf_lag52"] = round(float(acf_vals[52]), 3)
H["timeseries"]["acf_lag53"] = round(float(acf_vals[53]), 3)
H["timeseries"]["acf_diff_lag1"] = round(float(acf_diff[1]), 3)
H["timeseries"]["acf_diff_lag4"] = round(float(acf_diff[4]), 3)
print(f"ACF levels: lag 1 = {acf_vals[1]:.3f}, lag 52 = {acf_vals[52]:.3f}, lag 53 = {acf_vals[53]:.3f}")
print(f"ACF first differences: lag 1 = {acf_diff[1]:.3f}, lag 4 = {acf_diff[4]:.3f}")
""")

md(r"""
##### 1. Why did you pick the specific chart?

Autocorrelation plots show which past weeks carry information, which decides the lag features.

##### 2. What is/are the insight(s) found from the chart?

Weekly levels show moderate short-run persistence (lag-1 autocorrelation ≈ 0.34) and a clear annual echo at lag 52 (≈ 0.48), so the same week one year earlier is the most useful linear predictor for the chain. After first differencing, lag 1 turns strongly negative (−0.41) and lag 4 is positive (+0.38, consistent with Easter timing), so week-to-week changes partly reverse while the annual cycle remains. This supports a yearly seasonal structure in the chain-level models (Holt-Winters and SARIMAX, period 52) and the 52- and 53-week lags in the machine-learning features. It also shows that a random train/test split would leak, because the same seasonal cycle would appear in both folds. All evaluation in this project is chronological.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

Yes. It justifies using last week and the same week last year. It also warns against a random split, which would make a model look better than it is.
""")

md(r"""
#### Chart - 8: External factors over time
""")

code(r"""
# --- external factors timeline ----------------------------------------------
ext = feat.groupby("Date")[["CPI", "Unemployment", "Fuel_Price", "Temperature"]].mean()
fig, axes = plt.subplots(2, 2, figsize=(13, 6.4), sharex=True)
for ax, col, color, label in [
    (axes[0, 0], "CPI", TEAL, "Consumer price index (regional average)"),
    (axes[0, 1], "Unemployment", CORAL, "Unemployment rate (%)"),
    (axes[1, 0], "Fuel_Price", AMBER, "Fuel price ($/gallon)"),
    (axes[1, 1], "Temperature", "#4C6FFF", "Average temperature (F)"),
]:
    ax.plot(ext.index, ext[col], color=color, lw=2)
    ax.set_title(label)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
fig.suptitle("External drivers move slowly: CPI rises, unemployment falls, fuel climbs to about $4 by April 2012", fontsize=13, fontweight="bold", color=NAVY, y=1.02)
fig.tight_layout()
savefig(fig, "fig_10_external_factors.png")

H["external_desc"] = {
    c: {"mean": round(float(ext[c].mean()), 2), "min": round(float(ext[c].min()), 2), "max": round(float(ext[c].max()), 2)}
    for c in ["CPI", "Unemployment", "Fuel_Price", "Temperature"]
}
H["external_desc"]["cpi_missing_future_weeks"] = int(feat.loc[feat["CPI"].isna(), "Date"].nunique())
print(ext.describe().round(2).to_string())
""")

md(r"""
##### 1. Why did you pick the specific chart?

Four small line charts keep different units apart and show how slowly each driver moves.

##### 2. What is/are the insight(s) found from the chart?

These lines are averages over the 45 stores. Average CPI rises from about 168 to 177 in the sales window (individual regions sit near 130 or above 180, which is a price-level difference and not inflation). Unemployment falls from about 8.6% to about 7%, fuel climbs from $2.7 to about $4.0 with its highest average in April 2012, and temperature follows a strong annual cycle. The series are regional. They differ between stores in the same week, so they can help describe where a store trades. They move slowly, so they cannot explain week-to-week spikes. I use them as background for segmentation and store growth, and as slow-moving level information for the chain. Section 6.4 tests both uses.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

Partly. The drivers help describe regions. None of them moves fast enough to explain a weekly sales change, so using them as a weekly trigger would mislead.
""")

# =============================================================================
# SECTION 5 - FEATURE ENGINEERING
# =============================================================================
md(r"""
#### Chart - 9: Correlation heatmap
""")

code(r"""
# --- raw correlations at store-week level (markdown-programme weeks only) ------
sw_raw = sales.groupby(["Store", "Date"])["Weekly_Sales"].sum().reset_index().merge(feat.drop(columns=["IsHoliday"]), on=["Store", "Date"]).merge(stores, on="Store")
sw_raw["Total markdown"] = sw_raw[MD_COLS].fillna(0).sum(axis=1)
sw_mde = sw_raw[sw_raw["Date"] >= "2011-11-11"]
corr_cols = ["Weekly_Sales", "Size", "Total markdown", "Temperature", "Fuel_Price", "CPI", "Unemployment"]
raw_corr = sw_mde[corr_cols].corr()
fig, ax = plt.subplots(figsize=(7.6, 5.6))
sns.heatmap(raw_corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, linewidths=0.5, linecolor="white",
            cbar_kws={"label": "Pearson correlation"}, ax=ax)
ax.set_title(f"Store-week correlations, Nov 2011 to Oct 2012 ({len(sw_mde):,} store-weeks)")
fig.tight_layout()
savefig(fig, "fig_33_raw_correlation_heatmap.png")
print(raw_corr["Weekly_Sales"].round(3).to_string())
""")

md(r"""
##### 1. Why did you pick the specific chart?

A heatmap shows every pairwise linear relationship in one view and exposes variables that move together.

##### 2. What is/are the insight(s) found from the chart?

At store-week level, only store size has a strong link with sales (0.81). Temperature, fuel, CPI and unemployment sit close to zero or are weakly negative. Markdown has a moderate positive correlation, which Section 6.4 shows is mostly timing: markdowns are given in busy weeks.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

Yes. It stops the team from expecting macro data to explain weekly sales. The negative risk is reading the markdown correlation as proof that discounts work.
""")

md(r"""
#### Chart - 10: Pair plot
""")

code(r"""
# --- pair plot of store averages -----------------------------------------------
pp = sw_raw.groupby(["Store", "Type"]).agg(**{"Weekly sales ($M)": ("Weekly_Sales", lambda x: x.mean() / 1e6), "Size (k sq ft)": ("Size", lambda x: x.mean() / 1e3),
                                              "Unemployment (%)": ("Unemployment", "mean"), "CPI": ("CPI", "mean"), "Temperature (F)": ("Temperature", "mean")}).reset_index()
g_pp = sns.pairplot(pp.drop(columns="Store"), hue="Type", palette={"A": NAVY, "B": TEAL, "C": CORAL}, height=1.75, plot_kws={"s": 28, "alpha": 0.85}, diag_kind="hist")
g_pp.fig.suptitle("Pair plot of the 45 store averages, coloured by store format", y=1.02, fontsize=12.5, fontweight="bold", color=NAVY)
savefig(g_pp.fig, "fig_34_pairplot.png")
print(pp.drop(columns=["Store", "Type"]).corr().round(2).to_string())
""")

md(r"""
##### 1. Why did you pick the specific chart?

A pair plot adds the shapes behind the correlations, and colour separates the three store formats.

##### 2. What is/are the insight(s) found from the chart?

Format A stores are mostly large, B medium and C small, with some overlap, and sales rise with size. Within a format, no external variable shows a clear slope against sales. CPI splits into two regional groups, near 130 and above 180, which is a price-level difference between regions.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

Yes. Stores should be compared within their format and region. A chain-wide comparison would label every small store as weak, although the small format has the highest sales per square foot.
""")

md(r"""
## ***5. Feature Engineering & Data Pre-processing***

### Design principles

1. **Never use information that is not available at forecast time.** Every lag and rolling feature for a target week `t` uses sales strictly before `t`. Current-week markdowns and macro variables belong to the target week, so the main model uses lagged values and can run at the start of the week with data already in hand. Section 6.5 tests both variants.
2. **Treat structural gaps as information.** A missing markdown means "no promotion", which is different from "unknown". I fill zeros and keep a `markdown_era` flag.
3. **Give the model the calendar in several forms.** Week of year, month, sin/cos annual terms, an `IsHoliday` flag and a holiday-type label let tree models separate Thanksgiving from Christmas without hand-coded effects.
4. **Describe each store by format and size, and keep its ID.** `Store` and `Dept` IDs let trees learn department-specific levels, while `Size` and `Type` describe format. The lags already encode each series' own level, so a separate store average is unnecessary and would risk leakage.

### Preprocessing steps

| Step | Treatment | Reason |
|---|---|---|
| Merge sales x features x stores | Left joins on `(Store, Date)` and `Store`. Row count asserted unchanged | Feature table has future rows. Sales drives the modelling frame |
| Markdown missing values | Fill `0`. Add `markdown_era` flag (from 2011-11-11) | Missing = no markdown programme. Zero is the economically correct value |
| CPI / unemployment missing | None inside the sales window. The 13 future-only weeks are not used | Verified in Section 1 |
| Duplicate / invalid rows | None found. Negative sales retained | Returns are real accounting values. Log target is avoided |
| Target | Raw `Weekly_Sales` (no log), so negative and zero rows remain valid | Log would be undefined for 1,358 non-positive rows |
| Lags and rolling stats | `lag_1..4`, `lag_52`, `lag_53`. Rolling mean 4/13 weeks and SD 13 weeks, all shifted before target | Captures level, momentum and annual seasonality without leakage |
| Holiday | `IsHoliday`, holiday type (Super Bowl / Labor Day / Thanksgiving / Christmas), week sin/cos | Holiday effects differ by holiday and by week |
| Markdown | `MarkDown1..5`, `total_markdown`, and lagged total | Promotions are planned. Current and lagged versions tested |
| External | Temperature, fuel, CPI, unemployment (current and lagged) | Economic and weather context |
""")

md(r"""
### 1. Handling Missing Values

Markdown gaps are filled with zero plus a `markdown_era` flag. Lags are missing for the first 52 weeks of each series; those rows are left out of the lag models and are not imputed. No other column has gaps in the sales window.

### 2. Handling Outliers

Outliers are not removed here. Section 6.1 detects them, and Section 6.5 tests whether capping or excluding them helps the forecast. It does not.

### 3. Categorical Encoding

`Type` is mapped to 0, 1, 2 and the holiday type to a small integer code. Tree models split on these codes, so one-hot columns are not needed. For Ridge the same codes are a simplification, and it is one reason Ridge is only a reference model.

### 4. Feature Manipulation & Selection

The calendar, lag, rolling, markdown and economic features are built in the next cell. I kept three feature sets (F0, F1, F2) and used ablation, meaning refit without a group and compare the error, to decide what each group adds.

### 5. Data Transformation

The target stays in dollars. A log would be undefined for the 1,358 non-positive rows, and the business metric is in dollars.

### 6. Data Scaling

##### Which method have you used to scale you data and why?

`StandardScaler` for K-Means, PCA and Ridge, because they depend on distances or penalties. Random Forest and Gradient Boosting do not need scaling.

### 7. Data Splitting

##### What data splitting ratio have you used and why?

A split by time, never at random: 117 weeks for training (the last 13 of them for validation) and the final 26 weeks for testing, about 82% and 18% of the calendar. A random split would put neighbouring weeks of the same series on both sides and make the error look too small.

### 8. Handling Imbalanced Dataset

##### Do you think the dataset is imbalanced? Explain Why.

This is regression, so there are no classes to balance. The nearest equivalent is that holiday weeks are rare, about 7% of rows. The weighted metric gives them five times the weight.
""")

code(r"""
# --- assemble the modelling frame -------------------------------------------
df = (
    sales.merge(feat, on=["Store", "Date"], how="left", suffixes=("", "_feat"))
    .merge(stores, on="Store", how="left")
    .sort_values(["Store", "Dept", "Date"])
    .reset_index(drop=True)
)
assert len(df) == len(sales), "row count changed during merge"
assert (df["IsHoliday"] == df["IsHoliday_feat"]).all(), "holiday flags disagree"
df = df.drop(columns=["IsHoliday_feat"])

# calendar
df["week"] = df["Date"].dt.isocalendar().week.astype(int)
df["month"] = df["Date"].dt.month
df["quarter"] = df["Date"].dt.quarter
df["year"] = df["Date"].dt.year
df["week_sin"] = np.sin(2 * np.pi * df["week"] / 52.18)
df["week_cos"] = np.cos(2 * np.pi * df["week"] / 52.18)
df["is_holiday"] = df["IsHoliday"].astype(int)

def holiday_type(row):
    if not row["IsHoliday"]:
        return "None"
    return {2: "Super Bowl", 9: "Labor Day", 11: "Thanksgiving", 12: "Christmas"}.get(row["Date"].month, "Other")

df["holiday_type"] = df.apply(holiday_type, axis=1)

# markdown: structural missing -> 0, plus era flag
for c in MD_COLS:
    df[c] = df[c].fillna(0.0)
df["total_markdown"] = df[MD_COLS].sum(axis=1)
df["markdown_era"] = (df["Date"] >= md_start).astype(int)

# sanity: no missing external values inside the sales window
assert df[["Temperature", "Fuel_Price", "CPI", "Unemployment"]].isna().sum().sum() == 0

# target-relative lags and rolling statistics (strictly prior weeks)
g = df.groupby(["Store", "Dept"], sort=False)["Weekly_Sales"]
for lag in [1, 2, 3, 4, 52, 53]:
    df[f"lag_{lag}"] = g.shift(lag)
df["roll_mean_4"] = g.transform(lambda x: x.shift(1).rolling(4).mean())
df["roll_mean_13"] = g.transform(lambda x: x.shift(1).rolling(13).mean())
df["roll_std_13"] = g.transform(lambda x: x.shift(1).rolling(13).std())

# lagged external and markdown values (known at the origin of the forecast week)
for c in ["Temperature", "Fuel_Price", "CPI", "Unemployment", "total_markdown"]:
    df[f"{c}_lag1"] = df.groupby(["Store", "Dept"], sort=False)[c].shift(1)

H["features"] = {
    "frame_rows": int(len(df)),
    "frame_cols": int(df.shape[1]),
    "lag_available_rows": int(df["lag_52"].notna().sum()),
    "lag_missing_rows": int(df["lag_52"].isna().sum()),
    "holiday_types": df.loc[df["IsHoliday"], "holiday_type"].value_counts().to_dict(),
}
print("Modelling frame:", df.shape)
print("Rows with 52-week history available:", f"{df['lag_52'].notna().sum():,} of {len(df):,} "
      f"({df['lag_52'].notna().mean()*100:.1f}%); earliest such week: {df.loc[df['lag_52'].notna(), 'Date'].min().date()}")
print("Holiday types:", H["features"]["holiday_types"])
""")

code(r"""
# --- feature dictionary (saved for the report / repository) -----------------
feature_dict = pd.DataFrame([
    ("Calendar", "week, month, quarter, week_sin, week_cos", "Week-of-year and annual Fourier terms", "Known in advance", "Origin-safe"),
    ("Calendar", "IsHoliday, holiday_type", "Holiday flag and type (Super Bowl / Labor Day / Thanksgiving / Christmas)", "Known in advance", "Origin-safe"),
    ("Store format", "Size, Type, Store, Dept", "Floor area, format, store ID and department ID", "Known in advance", "Origin-safe"),
    ("Autoregressive", "lag_1, lag_2, lag_3, lag_4", "Sales 1-4 weeks before the target week", "Observed history", "Origin-safe"),
    ("Autoregressive", "lag_52, lag_53", "Sales 52 and 53 weeks before the target week (annual echo)", "Observed history", "Origin-safe"),
    ("Autoregressive", "roll_mean_4, roll_mean_13, roll_std_13", "Rolling mean (4 and 13 weeks) and SD (13 weeks) ending the week before target", "Observed history", "Origin-safe"),
    ("Markdown", "MarkDown1..5, total_markdown", "Same-week markdown spend by category and total", "Promotion calendar", "Target-week only"),
    ("Markdown", "total_markdown_lag1", "Total markdown one week before target", "Observed history", "Origin-safe"),
    ("External", "Temperature, Fuel_Price, CPI, Unemployment", "Same-week weather and economic indicators", "Weather forecast / macro release (CPI & unemployment published with a lag)", "Target-week only"),
    ("External", "Temperature_lag1, Fuel_Price_lag1, CPI_lag1, Unemployment_lag1", "Lagged external indicators (one week before target)", "Observed history", "Origin-safe"),
], columns=["Group", "Feature(s)", "Definition", "When available", "Usage in main model"])
save_table(feature_dict, "feature_dictionary.csv")
print(feature_dict.to_string(index=False))
""")

code(r"""
# --- which raw features correlate with sales? (training window only) --------
cutoff = pd.Timestamp("2012-04-27")   # last training week; 26-week holdout follows
train_rows = df[df["Date"] <= cutoff].dropna(subset=["lag_1", "lag_52", "roll_mean_13"])
corr_cols = ["lag_1", "lag_2", "lag_3", "lag_4", "lag_52", "lag_53", "roll_mean_4", "roll_mean_13", "roll_std_13",
             "Size", "week", "month", "Temperature", "Fuel_Price", "CPI", "Unemployment", "total_markdown"]
corrs = train_rows[corr_cols + ["Weekly_Sales"]].corr()["Weekly_Sales"].drop("Weekly_Sales").sort_values()

fig, ax = plt.subplots(figsize=(9.5, 5.4))
colors = [TEAL if v > 0 else CORAL for v in corrs.values]
ax.barh(corrs.index, corrs.values, color=colors, height=0.66)
for i, v in enumerate(corrs.values):
    ax.text(v + (0.012 if v >= 0 else -0.012), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.5, color="#374151")
ax.axvline(0, color=NAVY, lw=1)
ax.set_xlim(-0.25, 1.05)
ax.set_title("Correlation of candidate features with weekly sales (training window, rows with 52-week history)")
ax.set_xlabel("Pearson correlation with Weekly_Sales")
ax.grid(axis="y", visible=False)
fig.tight_layout()
savefig(fig, "fig_11_feature_correlation.png")

H["features"]["corr_lag1"] = round(float(corrs["lag_1"]), 3)
H["features"]["corr_lag52"] = round(float(corrs["lag_52"]), 3)
H["features"]["corr_markdown"] = round(float(corrs["total_markdown"]), 3)
H["features"]["corr_cpi"] = round(float(corrs["CPI"]), 3)
H["features"]["corr_unemp"] = round(float(corrs["Unemployment"]), 3)
print(corrs.round(3).to_string())
""")

md(r"""
The strongest signals are the same week last year (`lag_52`, r = 0.98) and last week (`lag_1`, r = 0.95), followed by the rolling averages (r = 0.95–0.96) and the other lags (0.93–0.94). Store size has a moderate linear correlation (0.24). Markdowns (0.07), temperature (0.00), CPI (−0.02) and unemployment (−0.03) are almost uncorrelated with sales in levels. One reason is that their relationship is non-linear and seasonal. Another is that markdowns are concentrated in busy weeks, a confound that Section 6.4 addresses. This is why I use a tree ensemble for the forecast and test external features by ablation.
""")

# =============================================================================
# SECTION 6 - ANOMALY DETECTION
# =============================================================================
md(r"""
## ***6. ML Model Implementation***

The brief needs several kinds of model, so this section has four: ML Model - 1 anomaly detection, ML Model - 2 segmentation, ML Model - 3 association rules (followed by the external-factor and markdown analysis), and ML Model - 4 the demand forecast. Section 6.6 is the peak-season backtest and Section 6.7 lists the method checks.

## ML Model - 1: Anomaly detection and anomaly handling (Section 6.1)

### The business problem

A retail anomaly is a store-department-week where sales are far from what the store's own history and the calendar would predict. There are three very different kinds:

1. **Real demand events**: Black Friday, Christmas, a clearance event, a product launch. These should be forecast and kept.
2. **Data or accounting effects**: returns (negative sales), reversals, a department that closes. These are real values but distort level-based statistics.
3. **Unexplained deviations**: a sudden −60% collapse in an otherwise stable series. These are what an operations team wants to investigate.

A simple "delete rows beyond 3 standard deviations" rule would remove the Black Friday spikes and damage the forecast. I compare three detectors:

- **D1: calendar-blind robust z-score** on each store-department series (median/MAD, |z| > 8). It is simple and common, and I include it to show how it fails.
- **D2: seasonal-adjusted robust z-score** on the year-over-year residual `log(sales / mean(lag_52, lag_53))`, centred and scaled by its own median/MAD within each series, with a materiality floor. A row is flagged when `|z| > 4` and `|log ratio - median| > 0.5`, which means sales at least ~65% above (or ~39% below) the series' typical YoY ratio. The floor stops series with a very small MAD from being flagged for a 3% move.
- **D3: Isolation Forest** (200 trees, contamination = 1%) on sales level, YoY ratio, markdown spend, holiday flag, store, department and week. The holiday flag and week are inputs, so a high holiday share in its flags is partly expected.

I then compare what each detector flags, attribute likely causes, and test in Section 6.5 whether handling anomalies improves the forecast.
""")

code(r"""
# --- detection frame ---------------------------------------------------------
adf = df[["Store", "Dept", "Date", "Weekly_Sales", "IsHoliday", "holiday_type", "total_markdown",
          "markdown_era", "week", "lag_52", "lag_53"]].copy()
g = adf.groupby(["Store", "Dept"], sort=False)["Weekly_Sales"]
adf["series_median"] = g.transform("median")
adf["series_mad"] = g.transform(lambda x: np.median(np.abs(x - np.median(x))))
adf["rz_level"] = np.where(adf["series_mad"] > 0, 0.6745 * (adf["Weekly_Sales"] - adf["series_median"]) / adf["series_mad"], np.nan)

# seasonal baseline from last year's same weeks
adf["seasonal_base"] = adf[["lag_52", "lag_53"]].mean(axis=1)
adf["has_base"] = adf["seasonal_base"] > 0
adf["yoy_ratio"] = adf["Weekly_Sales"] / adf["seasonal_base"].where(adf["has_base"])
adf["log_ratio"] = np.where(adf["has_base"], np.log(adf["yoy_ratio"].clip(0.05, 20)), np.nan)
gr = adf.groupby(["Store", "Dept"], sort=False)["log_ratio"]
adf["ratio_med"] = gr.transform(lambda x: np.nanmedian(x))
adf["ratio_mad"] = gr.transform(lambda x: np.nanmedian(np.abs(x - np.nanmedian(x))))
adf["log_delta"] = adf["log_ratio"] - adf["ratio_med"]
adf["rz_ratio"] = np.where(adf["ratio_mad"] > 0, 0.6745 * adf["log_delta"] / adf["ratio_mad"], np.nan)

# --- D1: calendar-blind robust z on levels ----------------------------------
Z_LEVEL = 8.0
adf["flag_D1"] = adf["rz_level"].abs() > Z_LEVEL

# --- D2: seasonal-adjusted robust z with materiality floor ------------------
Z_RATIO = 4.0
MIN_ABS_LOG_DELTA = 0.5
adf["flag_D2"] = adf["has_base"] & (adf["rz_ratio"].abs() > Z_RATIO) & (adf["log_delta"].abs() > MIN_ABS_LOG_DELTA)

# --- D3: Isolation Forest ----------------------------------------------------
if_rows = adf[adf["has_base"]].copy()
if_feats = ["Weekly_Sales", "log_ratio", "total_markdown", "IsHoliday", "Store", "Dept", "week"]
X_if = if_rows[if_feats].copy()
X_if["log_ratio"] = X_if["log_ratio"].clip(-2.5, 2.5)
X_if["IsHoliday"] = X_if["IsHoliday"].astype(int)
iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=SEED, n_jobs=-1)
iso.fit(X_if)
adf["iforest_flag"] = False
adf.loc[if_rows.index, "iforest_flag"] = iso.predict(X_if) == -1
adf["iforest_score"] = np.nan
adf.loc[if_rows.index, "iforest_score"] = iso.score_samples(X_if)

# --- comparison --------------------------------------------------------------
det = adf[adf["has_base"]].copy()
holiday_share_all = det["IsHoliday"].mean() * 100
peak = adf["Date"].dt.month.isin([11, 12])
peak_share_all = peak.mean() * 100
n = len(det)
det_summary = pd.DataFrame([
    {"Detector": "D1 calendar-blind robust z (|z|>8)", "Flags": int(adf["flag_D1"].sum()), "Rate per 1,000 rows": round(adf["flag_D1"].sum() / len(adf) * 1000, 1),
     "Holiday-week share of flags (%)": round(adf.loc[adf["flag_D1"], "IsHoliday"].mean() * 100, 1),
     "Nov-Dec share of flags (%)": round(peak[adf["flag_D1"]].mean() * 100, 1),
     "Overlap with D2 (%)": round((adf["flag_D1"] & adf["flag_D2"]).sum() / max(adf["flag_D1"].sum(), 1) * 100, 1)},
    {"Detector": "D2 seasonal-adjusted robust z (|z|>4, |delta|>0.5)", "Flags": int(adf["flag_D2"].sum()), "Rate per 1,000 rows": round(adf["flag_D2"].sum() / len(adf) * 1000, 1),
     "Holiday-week share of flags (%)": round(adf.loc[adf["flag_D2"], "IsHoliday"].mean() * 100, 1),
     "Nov-Dec share of flags (%)": round(peak[adf["flag_D2"]].mean() * 100, 1),
     "Overlap with D2 (%)": 100.0},
    {"Detector": "D3 Isolation Forest (contamination 1%)", "Flags": int(adf["iforest_flag"].sum()), "Rate per 1,000 rows": round(adf["iforest_flag"].sum() / n * 1000, 1),
     "Holiday-week share of flags (%)": round(adf.loc[adf["iforest_flag"], "IsHoliday"].mean() * 100, 1),
     "Nov-Dec share of flags (%)": round(peak[adf["iforest_flag"]].mean() * 100, 1),
     "Overlap with D2 (%)": round((adf["iforest_flag"] & adf["flag_D2"]).sum() / max(adf["iforest_flag"].sum(), 1) * 100, 1)},
])
save_table(det_summary, "anomaly_detector_comparison.csv")
H["anomaly"] = {
    "rows_with_base": int(n),
    "holiday_share_all_pct": round(holiday_share_all, 1),
    "peak_share_all_pct": round(peak_share_all, 1),
    "D1_flags": int(adf["flag_D1"].sum()), "D1_rate": round(adf["flag_D1"].sum() / len(adf) * 1000, 1),
    "D1_holiday_share": round(adf.loc[adf["flag_D1"], "IsHoliday"].mean() * 100, 1),
    "D1_peak_share": round(peak[adf["flag_D1"]].mean() * 100, 1),
    "D2_flags": int(adf["flag_D2"].sum()), "D2_rate": round(adf["flag_D2"].sum() / len(adf) * 1000, 1),
    "D2_holiday_share": round(adf.loc[adf["flag_D2"], "IsHoliday"].mean() * 100, 1),
    "D2_peak_share": round(peak[adf["flag_D2"]].mean() * 100, 1),
    "D2_on_holiday_rows": int((adf["flag_D2"] & adf["IsHoliday"]).sum()),
    "D3_flags": int(adf["iforest_flag"].sum()),
    "D3_holiday_share": round(adf.loc[adf["iforest_flag"], "IsHoliday"].mean() * 100, 1),
    "D3_peak_share": round(peak[adf["iforest_flag"]].mean() * 100, 1),
    "D2_D3_overlap_pct": round((adf["flag_D2"] & adf["iforest_flag"]).sum() / max(adf["flag_D2"].sum(), 1) * 100, 1),
    "D1_D2_overlap_pct": round((adf["flag_D1"] & adf["flag_D2"]).sum() / max(adf["flag_D2"].sum(), 1) * 100, 1),
}
print(f"Rows with a 52-week seasonal baseline: {n:,} | holiday-week share of all rows: {holiday_share_all:.1f}% | Nov-Dec share of all rows: {peak_share_all:.1f}%")
print(det_summary.to_string(index=False))
print()
print(f"D2 flags {H['anomaly']['D2_flags']} rows; {H['anomaly']['D2_D3_overlap_pct']}% also flagged by Isolation Forest; "
      f"{H['anomaly']['D1_D2_overlap_pct']}% of D2 flags are also D1 flags.")
""")

md(r"""
### What the detectors found

- **D1 (calendar-blind) flags 4,415 rows (10.5 per 1,000).** 16.7% of its flags are in holiday weeks (against 6.6% of the rows with a seasonal baseline), and 60.9% fall in November–December against a 12.7% baseline. Its top dates are the pre-Christmas weeks of 24 Dec 2010 and 23 Dec 2011, which are the largest and most predictable demand weeks of the year. A median/MAD rule that knows nothing about the calendar treats the Christmas ramp as an anomaly.
- **D2 (seasonal-adjusted) flags 1,564 rows (3.7 per 1,000).** Its holiday share drops to 15.3% and its November–December share to 21.5%. Measured only against the rows that have a baseline, the rate is 6.0 per 1,000. November–December is 10.0% of those rows, so D2 still over-samples the season by about two times. It mostly leaves routine Black Friday and pre-Christmas spikes alone, because last year's weeks already explain them. Its largest cluster shows a flaw in the rule. On 30 Dec 2011 it raises 150 flags, but 112 of those rows sold more than the same week a year earlier. The baseline averages lag 52 (31 Dec 2010) with lag 53 (24 Dec 2010, the Christmas peak), so a normal post-Christmas week looks like a collapse. Section 6.7 measures this.
- **D3 (Isolation Forest) flags 2,608 rows, and 95.6% of them are holiday weeks** (84 flags per 1,000 holiday rows vs 0.3 per 1,000 non-holiday rows, and 81.2% in Nov–Dec). Part of that is built in: the holiday flag and the week number are two of its seven inputs, so rare holiday rows are easy to isolate. I use it as a second signal and not as the working rule, and its flags are hard to explain to a store manager.

All three detectors are retrospective. The median and MAD of each series are taken over all 143 weeks, so a flag in 2011 uses information from 2012. That is acceptable for reviewing history. A live version would need statistics that use only the past.

In retail, an unusual week is often a good week. A detector must first separate expected calendar demand from unexpected deviations, or it will send planners to investigate the busiest weeks of the year.
""")

code(r"""
# --- cause attribution for D2 anomalies -------------------------------------
md_p75 = det.loc[det["markdown_era"] == 1, "total_markdown"].quantile(0.75)
low_volume = det["series_median"] < 100

def cause_tag(row):
    if row["Weekly_Sales"] <= 0:
        return "Returns / zero sales"
    if row["IsHoliday"]:
        return "Holiday week"
    if row["total_markdown"] > md_p75:
        return "Heavy markdown week"
    if row["series_median"] < 100:
        return "Low-volume series"
    return "Unexplained deviation"

adf["cause"] = adf.apply(cause_tag, axis=1)
anom = adf[adf["flag_D2"]].copy()
cause_counts = anom["cause"].value_counts().rename_axis("Cause").reset_index(name="Anomalies")
cause_counts["Share (%)"] = (cause_counts["Anomalies"] / len(anom) * 100).round(1)
save_table(cause_counts, "anomaly_causes.csv")

# For examples and the top-cases table we focus on positive-sales anomalies:
# returns/zero rows are covered by the cause breakdown and are less informative
# as "demand anomalies". One row per store-department series is kept.
anom_pos = anom[anom["Weekly_Sales"] > 0].copy()
top_pos = anom_pos.sort_values("log_delta", ascending=False).head(1).index[0]
top_neg = anom_pos.sort_values("log_delta", ascending=True).head(1).index[0]
top_cases = (
    anom_pos.reindex(anom_pos["log_delta"].abs().sort_values(ascending=False).index)
    .drop_duplicates(subset=["Store", "Dept"])
    .head(15)
)
top_cases_out = top_cases[["Store", "Dept", "Date", "Weekly_Sales", "seasonal_base", "yoy_ratio", "log_delta", "holiday_type", "total_markdown", "cause"]].copy()
top_cases_out["Date"] = top_cases_out["Date"].dt.date.astype(str)
top_cases_out["yoy_ratio"] = top_cases_out["yoy_ratio"].round(2)
top_cases_out["log_delta"] = top_cases_out["log_delta"].round(2)
save_table(top_cases_out, "anomaly_top_cases.csv")

# anomaly rates by calendar group
rate_rows = []
for name, mask in [("D1", adf["flag_D1"]), ("D2", adf["flag_D2"]), ("D3", adf["iforest_flag"])]:
    for grp, gmask in [("Holiday weeks", adf["IsHoliday"]), ("Non-holiday weeks", ~adf["IsHoliday"])]:
        rate_rows.append({"Detector": name, "Group": grp, "Rows": int(gmask.sum()), "Flags": int((mask & gmask).sum()),
                          "Rate per 1,000 rows": round((mask & gmask).sum() / gmask.sum() * 1000, 1)})
rates = pd.DataFrame(rate_rows)
save_table(rates, "anomaly_rates.csv")

H["anomaly"]["causes"] = cause_counts.set_index("Cause")["Anomalies"].to_dict()
H["anomaly"]["cause_share"] = cause_counts.set_index("Cause")["Share (%)"].to_dict()
H["anomaly"]["md_p75"] = round(float(md_p75), 0)
H["anomaly"]["top_case"] = {"store": int(top_cases.iloc[0]["Store"]), "dept": int(top_cases.iloc[0]["Dept"]), "date": str(top_cases.iloc[0]["Date"].date()),
                            "sales": round(float(top_cases.iloc[0]["Weekly_Sales"]), 2), "base": round(float(top_cases.iloc[0]["seasonal_base"]), 2),
                            "ratio": round(float(top_cases.iloc[0]["yoy_ratio"]), 2)}
print("D2 anomaly causes:")
print(cause_counts.to_string(index=False))
print()
print("Anomaly rates per 1,000 rows:")
print(rates.pivot(index="Detector", columns="Group", values="Rate per 1,000 rows").to_string())
print()
print("Top 10 D2 anomaly cases:")
print(top_cases_out.head(10).to_string(index=False))
""")

code(r"""
# --- anomaly handling: flag, do not delete; winsorize only as a model variant -
# D2 flags are retained as an indicator. For forecasting we test a winsorized
# target variant: non-holiday upper outliers above median + 8*MAD are capped.
cap = adf["series_median"] + 8 * adf["series_mad"]
winsor_mask = (adf["rz_level"] > Z_LEVEL) & (~adf["IsHoliday"])
adf["Weekly_Sales_clean"] = adf["Weekly_Sales"].where(~winsor_mask, cap)
adf["anomaly_flag"] = adf["flag_D2"].astype(int)
adf["winsorized"] = winsor_mask.astype(int)

df["Weekly_Sales_clean"] = adf["Weekly_Sales_clean"].values
df["anomaly_flag"] = adf["anomaly_flag"].values
df["winsorized"] = adf["winsorized"].values

H["anomaly"]["winsorized_rows"] = int(winsor_mask.sum())
H["anomaly"]["winsorized_share_pct"] = round(winsor_mask.mean() * 100, 2)
H["anomaly"]["negative_rows"] = int((adf["Weekly_Sales"] <= 0).sum())
H["anomaly"]["low_volume_rows"] = int(low_volume.sum())
H["anomaly"]["negative_share_of_D2"] = round((anom["Weekly_Sales"] <= 0).mean() * 100, 1)
H["anomaly"]["holiday_share_of_D2"] = round((anom["IsHoliday"]).mean() * 100, 1)
print(f"Handling design: D2 flags retained as an indicator ({int(adf['anomaly_flag'].sum()):,} rows, "
      f"{adf['anomaly_flag'].mean()*100:.2f}%); winsorization variant caps {int(winsor_mask.sum()):,} non-holiday rows "
      f"({winsor_mask.mean()*100:.2f}%) at median + 8*MAD. No rows are deleted.")
""")

code(r"""
# --- anomaly figures ---------------------------------------------------------
# 1) flags per week + holiday vs non-holiday rates
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4))
ax = axes[0]
wk_flags = adf.groupby("Date")[["flag_D1", "flag_D2", "iforest_flag"]].sum()
ax.plot(wk_flags.index, wk_flags["flag_D1"].rolling(4, center=True).mean(), color=CORAL, lw=1.8, label="D1 calendar-blind (4-week avg)")
ax.plot(wk_flags.index, wk_flags["flag_D2"].rolling(4, center=True).mean(), color=TEAL, lw=2.2, label="D2 seasonal-adjusted (4-week avg)")
ax.plot(wk_flags.index, wk_flags["iforest_flag"].rolling(4, center=True).mean(), color="#4C6FFF", lw=1.8, label="D3 Isolation Forest (4-week avg)")
ax.axvspan(pd.Timestamp("2011-11-15"), pd.Timestamp("2012-01-05"), color=AMBER, alpha=0.18)
ax.set_title("A. Anomaly flags per week (4-week centred average)")
ax.set_ylabel("flags per week")
ax.legend(fontsize=8, loc="upper left")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))

ax = axes[1]
pivot = rates.pivot(index="Detector", columns="Group", values="Rate per 1,000 rows").reindex(["D1", "D2", "D3"])
x = np.arange(len(pivot))
w = 0.36
ax.bar(x - w / 2, pivot["Holiday weeks"], width=w, color=CORAL, label="Holiday weeks")
ax.bar(x + w / 2, pivot["Non-holiday weeks"], width=w, color=TEAL, label="Non-holiday weeks")
for i, (a, b) in enumerate(zip(pivot["Holiday weeks"], pivot["Non-holiday weeks"])):
    ax.text(i - w / 2, a + 0.6, f"{a:.0f}", ha="center", fontsize=8.5)
    ax.text(i + w / 2, b + 0.6, f"{b:.0f}", ha="center", fontsize=8.5)
ax.set_xticks(x)
ax.set_xticklabels(["D1 calendar-blind", "D2 seasonal-adjusted", "D3 Isolation Forest"])
ax.set_title("B. Anomaly rate by calendar group")
ax.set_ylabel("flags per 1,000 rows")
ax.legend(fontsize=8.5)
fig.suptitle("Comparing anomaly detectors: the calendar-blind rule over-flags holidays", fontsize=13, fontweight="bold", color=NAVY, y=1.03)
fig.tight_layout()
savefig(fig, "fig_12_anomaly_counts.png")

# 2) example series with flags
examples = [(adf.reindex([top_pos]).iloc[0], "Largest upward YoY deviation"), (adf.reindex([top_neg]).iloc[0], "Largest downward YoY deviation")]
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.3))
for ax, (row, title) in zip(axes, examples):
    s = adf[(adf["Store"] == row["Store"]) & (adf["Dept"] == row["Dept"])].sort_values("Date")
    ax.plot(s["Date"], s["Weekly_Sales"], color=NAVY, lw=1.6, label="Weekly sales")
    flags = s[s["flag_D2"]]
    ax.scatter(flags["Date"], flags["Weekly_Sales"], s=60, color=CORAL, zorder=5, edgecolor="white", linewidth=0.8, label="D2 anomaly")
    ax.scatter([row["Date"]], [row["Weekly_Sales"]], s=150, facecolor="none", edgecolor=CORAL, linewidth=1.8, zorder=6)
    ax.axhline(row["series_median"], color=SLATE, ls=":", lw=1.2, label="Series median")
    ax.set_title(f"{title}\nStore {int(row['Store'])} - Dept {int(row['Dept'])} - {row['Date'].date()}")
    ax.set_ylabel("Weekly sales ($)")
    ax.legend(fontsize=8, loc="best")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
fig.tight_layout()
savefig(fig, "fig_13_anomaly_examples.png")

# 3) cause composition and holiday share
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
ax = axes[0]
order_cause = cause_counts.sort_values("Anomalies")
ax.barh(order_cause["Cause"], order_cause["Anomalies"], color=[TEAL if c == "Unexplained deviation" else "#9AA3AF" for c in order_cause["Cause"]], height=0.62)
for i, (v, pct) in enumerate(zip(order_cause["Anomalies"], order_cause["Share (%)"])):
    ax.text(v + 3, i, f"{v}  ({pct:.1f}%)", va="center", fontsize=8.5, color="#374151")
ax.set_title("A. What explains the D2 anomalies?")
ax.set_xlabel("number of flagged store-department-weeks")
ax.set_xlim(0, order_cause["Anomalies"].max() * 1.35)
ax.grid(axis="y", visible=False)

ax = axes[1]
shares = [H["anomaly"]["D1_holiday_share"], H["anomaly"]["D2_holiday_share"], H["anomaly"]["D3_holiday_share"]]
bars = ax.bar(["D1\ncalendar-blind", "D2\nseasonal-adjusted", "D3\nIsolation Forest"], shares, color=[CORAL, TEAL, "#4C6FFF"], width=0.55)
ax.axhline(holiday_share_all, color=NAVY, ls="--", lw=1.2, label=f"All rows: {holiday_share_all:.1f}% holiday")
for b, v in zip(bars, shares):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9, color="#374151")
ax.set_title("B. Holiday-week share of each detector's flags")
ax.set_ylabel("% of flags that fall on a holiday week")
ax.set_ylim(0, max(shares) * 1.3)
ax.legend(fontsize=8.5, loc="upper right")
fig.suptitle("Attributing anomalies: holidays, markdowns, returns and low-volume series", fontsize=13, fontweight="bold", color=NAVY, y=1.03)
fig.tight_layout()
savefig(fig, "fig_14_anomaly_causes.png")
print("saved anomaly figures")
""")

md(r"""
### Anomaly-handling decision

The brief asks for "anomaly handling strategies to clean the data for further analysis". The evidence here speaks against deleting rows, so the policy is:

- **Keep every row**, including holidays, returns and low-volume series. Deleting or capping them is a modelling choice and the data does not require it.
- **Attach the D2 flag** as an indicator, so later analysis can exclude or inspect anomalies without losing them.
- **Use medians, IQRs and MAD** for store and department profiles, so series with many anomalies do not distort segment averages.
- **Test whether cleaning helps the forecast.** Section 6.5 compares models trained on the raw target, on a winsorized target and without the D2 anomalies. Winsorizing raises holdout WMAE by about $11. Excluding the 1,564 D2-flagged rows changes it by only about −$4 (0.3%, within noise). Neither result justifies discarding data. Two cautions apply. First, 47% of the 3,638 capped rows fall in the two weeks before Christmas, so the cap removes real peak demand that this May–October holdout cannot score. Second, the caps use full-series medians, a mild look-ahead that would favour the capped variant, which still did not win.
- **Send unexplained deviations to a person** with the seasonal baseline and markdown context attached. Do not overwrite the values silently.
""")

# =============================================================================
# SECTION 7 - SEGMENTATION
# =============================================================================
md(r"""
## ML Model - 2: Store and department segmentation (Section 6.2)

### Why segment, and what to segment on

The brief asks to segment stores or departments based on sales patterns, markdowns and regional features, then evaluate segment quality. I do both. Stores are the natural unit for inventory and marketing plans, and departments for assortment, markdown targeting and cross-selling. The dataset has no customer identifiers, so "customer segmentation" here means grouping by store format and demand pattern, which is the closest proxy the data allows.

Clustering stores on sales volume alone just rediscovers store size. I combine four themes across 11 features:

- **Scale and productivity**: average weekly sales, sales per 1,000 sq ft, department count, department concentration (HHI);
- **Momentum**: matched-week growth 2012 vs 2011 (weeks 1–43 in both years, so the comparison is like-for-like);
- **Demand shape**: weekly volatility (CV), holiday lift (mean, over the 10 flagged holiday weeks, of that week's sales against the average of the weeks before and after), December index;
- **Promotion and local economy**: markdown spend per $1M of sales, average unemployment, and the change in average unemployment from weeks 1–43 of 2011 to 2012.

For departments, I use the 70 departments with at least $10k average weekly sales and at least 20 stores (the 11 excluded departments are tiny, negative or single-store lines) and cluster on log volume, volatility, December/November index, holiday lift, markdown co-movement and growth.
""")

code(r"""
# --- store feature matrix ----------------------------------------------------
sw = sales.groupby(["Store", "Date"])["Weekly_Sales"].sum().unstack()
dates = list(sw.columns)
store_meta = stores.set_index("Store")

def store_holiday_lift(row):
    lifts = []
    for d in holiday_dates:
        i = dates.index(d)
        if 0 < i < len(dates) - 1:
            lifts.append(row.iloc[i] / ((row.iloc[i - 1] + row.iloc[i + 1]) / 2) - 1)
    return float(np.mean(lifts))

w2011_matched = [d for d in dates if d.year == 2011 and d.isocalendar().week <= 43]
w2012_matched = [d for d in dates if d.year == 2012]
assert len(w2011_matched) == len(w2012_matched) == 43

dept_store = sales.groupby(["Store", "Dept"])["Weekly_Sales"].mean().unstack(fill_value=0)
dept_share = dept_store.div(dept_store.sum(axis=1), axis=0)
store_hhi = (dept_share ** 2).sum(axis=1)
fm = feat.copy()
for c in MD_COLS:
    fm[c] = fm[c].fillna(0)
fm["md"] = fm[MD_COLS].sum(axis=1)
md_store = fm.groupby("Store")["md"].mean()
f2 = feat.copy()
f2["wk"] = f2["Date"].dt.isocalendar().week
u11 = f2[(f2["Date"].dt.year == 2011) & (f2["wk"] <= 43)].groupby("Store")["Unemployment"].mean()
u12 = f2[f2["Date"].dt.year == 2012].groupby("Store")["Unemployment"].mean()

S = pd.DataFrame(index=sw.index)
S.index.name = None  # keep "Store" only as a column so merges on Store are unambiguous
S["Store"] = S.index
S["Type"] = store_meta.loc[S.index, "Type"]
S["Size"] = store_meta.loc[S.index, "Size"]
S["total_sales_m"] = sw.sum(axis=1) / 1e6
S["avg_weekly_sales"] = sw.mean(axis=1)
S["sales_per_1000sqft"] = sw.mean(axis=1) / S["Size"] * 1000
S["growth_2012_vs_2011"] = (sw[w2012_matched].mean(axis=1) / sw[w2011_matched].mean(axis=1) - 1) * 100
S["cv_weekly"] = sw.std(axis=1) / sw.mean(axis=1)
S["holiday_lift"] = sw.apply(store_holiday_lift, axis=1) * 100
S["dec_index"] = sw.loc[:, [d.month == 12 for d in dates]].mean(axis=1) / sw.mean(axis=1)
S["nov_index"] = sw.loc[:, [d.month == 11 for d in dates]].mean(axis=1) / sw.mean(axis=1)
S["md_per_week"] = md_store
S["md_per_m_sales"] = md_store / (sw.mean(axis=1) / 1e6)
S["dept_count"] = sales.groupby("Store")["Dept"].nunique()
S["dept_hhi"] = store_hhi
S["avg_unemployment"] = feat.groupby("Store")["Unemployment"].mean()
S["unemp_change"] = u12 - u11
S["avg_cpi"] = feat.groupby("Store")["CPI"].mean()
S["avg_temp"] = feat.groupby("Store")["Temperature"].mean()
S["avg_fuel"] = feat.groupby("Store")["Fuel_Price"].mean()

SEG_COLS = ["avg_weekly_sales", "sales_per_1000sqft", "growth_2012_vs_2011", "cv_weekly", "holiday_lift",
            "dec_index", "md_per_m_sales", "dept_hhi", "avg_unemployment", "unemp_change", "dept_count"]
SEG_LABELS = {
    "avg_weekly_sales": "Avg weekly sales",
    "sales_per_1000sqft": "Sales per 1,000 sq ft",
    "growth_2012_vs_2011": "Matched-wk growth 2012 vs 2011 (%)",
    "cv_weekly": "Weekly sales CV",
    "holiday_lift": "Holiday lift (%)",
    "dec_index": "December index",
    "md_per_m_sales": "Markdown per $1M sales",
    "dept_hhi": "Dept concentration (HHI)",
    "avg_unemployment": "Avg unemployment (%)",
    "unemp_change": "Unemployment change (pp)",
    "dept_count": "Departments carried",
}
print(S[SEG_COLS].describe().T.round(2).to_string())
print()
print("Store formats:", S["Type"].value_counts().to_dict())
""")

code(r"""
# --- k selection, algorithm comparison and stability for stores -------------
Xs = StandardScaler().fit_transform(S[SEG_COLS])

k_rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=30, random_state=SEED).fit(Xs)
    k_rows.append({
        "k": k, "Silhouette": round(silhouette_score(Xs, km.labels_), 3),
        "Davies-Bouldin": round(davies_bouldin_score(Xs, km.labels_), 3),
        "Calinski-Harabasz": round(calinski_harabasz_score(Xs, km.labels_), 1),
        "Cluster sizes": "/".join(str(x) for x in np.bincount(km.labels_)),
    })
k_sel = pd.DataFrame(k_rows)
save_table(k_sel, "store_k_selection.csv")

algo_rows = []
for k in [3, 4, 5]:
    km = KMeans(n_clusters=k, n_init=30, random_state=SEED).fit(Xs)
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Xs)
    gmm = GaussianMixture(n_components=k, covariance_type="diag", n_init=10, random_state=SEED).fit(Xs)
    for name, labels in [("K-Means", km.labels_), ("Ward hierarchical", ward.labels_), ("Gaussian mixture (diag)", gmm.predict(Xs))]:
        algo_rows.append({"k": k, "Algorithm": name, "Silhouette": round(silhouette_score(Xs, labels), 3),
                          "Davies-Bouldin": round(davies_bouldin_score(Xs, labels), 3)})
algo_cmp = pd.DataFrame(algo_rows)
save_table(algo_cmp, "store_algorithm_comparison.csv")

def cluster_stability(X, k, n_boot=30, frac=0.8, seed=SEED):
    rng = np.random.default_rng(seed)
    base = KMeans(n_clusters=k, n_init=30, random_state=seed).fit_predict(X)
    aris = []
    n = len(X)
    for _ in range(n_boot):
        idx = rng.choice(n, int(frac * n), replace=False)
        lab = KMeans(n_clusters=k, n_init=10, random_state=int(rng.integers(1_000_000))).fit_predict(X[idx])
        aris.append(adjusted_rand_score(base[idx], lab))
    return float(np.mean(aris)), float(np.std(aris)), aris

stab_rows = []
for k in [3, 4, 5]:
    m, s, _ = cluster_stability(Xs, k)
    stab_rows.append({"k": k, "Bootstrap ARI mean": round(m, 3), "Bootstrap ARI SD": round(s, 3), "Reps": 30, "Subsample": "80% of stores"})
stab = pd.DataFrame(stab_rows)
save_table(stab, "store_stability.csv")

print("K selection (K-Means, k = 2..8):")
print(k_sel.to_string(index=False))
print()
print("Algorithm comparison:")
print(algo_cmp.pivot(index="k", columns="Algorithm", values="Silhouette").to_string())
print()
print("Bootstrap stability:")
print(stab.to_string(index=False))
""")

md(r"""
### Choosing k for stores

Silhouette is highest at k = 2 (0.44), but that split only separates large stores from everyone else, which is too coarse for separate playbooks. k = 5 looks better on paper (silhouette 0.23, bootstrap ARI 0.63) but splits off a 2-store and a 4-store cluster, too small to manage separately. I chose **K-Means with k = 4**. Its silhouette is 0.19, the lowest of every k from 2 to 8, so the statistics alone would not pick it. The reasons are practical: balanced groups (10 / 18 / 9 / 8 stores), bootstrap ARI 0.55, and four clearly different business profiles. Ward clustering scores slightly higher on silhouette at k = 4 (0.23 vs 0.19), but I kept K-Means because its groups are balanced and easier to plan for.

The segments are a planning tool and not natural clusters. Section 6.7 shows that changing two feature definitions merges the flagship group with most of the mainstream group, so 17 of the 45 stores change segment. For the quality evaluation the brief asks for, I look at homogeneity (silhouette, DB, CH), stability (bootstrap ARI) and business differences (Kruskal–Wallis tests below).
""")

code(r"""
# --- fit k = 4, relabel by scale, profile -----------------------------------
def relabel_by_metric(labels, metric):
    order = pd.Series(np.asarray(metric)).groupby(np.asarray(labels)).mean().sort_values(ascending=False).index.tolist()
    mapping = {old: new for new, old in enumerate(order)}
    return pd.Series(labels).map(mapping).to_numpy(), order

km4 = KMeans(n_clusters=4, n_init=30, random_state=SEED).fit(Xs)
labels4, order4 = relabel_by_metric(km4.labels_, S["avg_weekly_sales"].values)
S["cluster"] = labels4
STORE_SEGMENTS = ["Flagship anchors", "Mainstream mid-market", "Holiday-dependent value stores", "Small efficient everyday stores"]
S["segment"] = S["cluster"].map(dict(enumerate(STORE_SEGMENTS)))
S["pca1"] = PCA(n_components=2, random_state=SEED).fit_transform(Xs)[:, 0]
S["pca2"] = PCA(n_components=2, random_state=SEED).fit_transform(Xs)[:, 1]

prof = S.groupby("segment").agg(
    stores=("Store", "size"), avg_size_sqft=("Size", "mean"), total_sales_m=("total_sales_m", "mean"),
    avg_weekly_sales=("avg_weekly_sales", "mean"), sales_per_1000sqft=("sales_per_1000sqft", "mean"),
    growth_pct=("growth_2012_vs_2011", "mean"), cv_weekly=("cv_weekly", "mean"), holiday_lift_pct=("holiday_lift", "mean"),
    dec_index=("dec_index", "mean"), md_per_m_sales=("md_per_m_sales", "mean"), avg_unemployment=("avg_unemployment", "mean"),
    unemp_change_pp=("unemp_change", "mean"), dept_count=("dept_count", "mean"), dept_hhi=("dept_hhi", "mean"),
).reindex(STORE_SEGMENTS).reset_index()
prof["store_list"] = [", ".join(str(int(x)) for x in S.loc[S["segment"] == seg, "Store"]) for seg in prof["segment"]]
save_table(prof, "store_segment_profiles.csv")

# Kruskal-Wallis business separability tests
test_rows = []
for col in ["avg_weekly_sales", "sales_per_1000sqft", "growth_2012_vs_2011", "cv_weekly", "holiday_lift", "md_per_m_sales", "avg_unemployment"]:
    groups = [S.loc[S["segment"] == seg, col].values for seg in STORE_SEGMENTS]
    stat, p = stats.kruskal(*groups)
    test_rows.append({"Feature": SEG_LABELS[col], "Kruskal-Wallis H": round(float(stat), 2), "p-value": round(float(p), 5)})
seg_tests = pd.DataFrame(test_rows)
save_table(seg_tests, "store_segment_tests.csv")

# PCA loadings
pca = PCA(n_components=2, random_state=SEED).fit(Xs)
loadings = pd.DataFrame({"Feature": [SEG_LABELS[c] for c in SEG_COLS], "PC1": pca.components_[0], "PC2": pca.components_[1]})
loadings["PC1_abs"] = loadings["PC1"].abs()
save_table(loadings.sort_values("PC1_abs", ascending=False).drop(columns="PC1_abs"), "store_pca_loadings.csv")

H["seg_store"] = {
    "k": 4, "silhouette": round(float(silhouette_score(Xs, labels4)), 3),
    "davies_bouldin": round(float(davies_bouldin_score(Xs, labels4)), 3),
    "calinski_harabasz": round(float(calinski_harabasz_score(Xs, labels4)), 1),
    "ari_k4": round(float(stab.loc[stab["k"] == 4, "Bootstrap ARI mean"].iloc[0]), 3),
    "ari_k3": round(float(stab.loc[stab["k"] == 3, "Bootstrap ARI mean"].iloc[0]), 3),
    "ari_k5": round(float(stab.loc[stab["k"] == 5, "Bootstrap ARI mean"].iloc[0]), 3),
    "sil_k2": round(float(k_sel.loc[k_sel["k"] == 2, "Silhouette"].iloc[0]), 3),
    "sil_k3": round(float(k_sel.loc[k_sel["k"] == 3, "Silhouette"].iloc[0]), 3),
    "pca_var_pc1": round(float(pca.explained_variance_ratio_[0] * 100), 1),
    "pca_var_pc2": round(float(pca.explained_variance_ratio_[1] * 100), 1),
    "segments": prof.set_index("segment")[["stores", "avg_size_sqft", "avg_weekly_sales", "sales_per_1000sqft", "growth_pct", "cv_weekly", "holiday_lift_pct", "md_per_m_sales", "avg_unemployment"]].round(2).to_dict(orient="index"),
    "tests": seg_tests.set_index("Feature")["p-value"].to_dict(),
    "types_by_segment": {seg: S.loc[S["segment"] == seg, "Type"].value_counts().to_dict() for seg in STORE_SEGMENTS},
}
S.to_csv(RES / "store_segments.csv", index=False)
print(prof.drop(columns=["store_list"]).round(2).to_string(index=False))
print()
print(seg_tests.to_string(index=False))
""")

code(r"""
# --- store segmentation figures ---------------------------------------------
fig, ax = plt.subplots(figsize=(10.2, 6.4))
for seg, color in zip(STORE_SEGMENTS, CLUSTER_COLORS):
    sub = S[S["segment"] == seg]
    ax.scatter(sub["pca1"], sub["pca2"], s=95, color=color, edgecolor="white", linewidth=1.0, label=f"{seg} (n={len(sub)})", zorder=3)
for _, r in S.iterrows():
    ax.annotate(str(int(r["Store"])), (r["pca1"], r["pca2"]), xytext=(5, 4), textcoords="offset points", fontsize=7.5, color="#374151")
for seg, color in zip(STORE_SEGMENTS, CLUSTER_COLORS):
    sub = S[S["segment"] == seg]
    ax.scatter(sub["pca1"].mean(), sub["pca2"].mean(), marker="X", s=260, color=color, edgecolor=NAVY, linewidth=1.2, zorder=5)
ax.set_title(f"Store segments in PCA space (PC1 {H['seg_store']['pca_var_pc1']}% + PC2 {H['seg_store']['pca_var_pc2']}% of variance)")
ax.set_xlabel("PC1: scale & productivity")
ax.set_ylabel("PC2: seasonality & markdown intensity")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=4, fontsize=8.2, frameon=False)
fig.tight_layout()
savefig(fig, "fig_15_store_segments_pca.png")

# profile heatmap (z-scores of segment means vs overall)
zprof = pd.DataFrame(index=STORE_SEGMENTS, columns=SEG_COLS, dtype=float)
for c in SEG_COLS:
    mu, sd = S[c].mean(), S[c].std()
    for seg in STORE_SEGMENTS:
        zprof.loc[seg, c] = (S.loc[S["segment"] == seg, c].mean() - mu) / sd
fig, ax = plt.subplots(figsize=(12.2, 4.4))
sns.heatmap(zprof.astype(float), annot=True, fmt=".1f", cmap="RdBu_r", center=0, vmin=-1.6, vmax=1.6,
            linewidths=0.8, linecolor="white", cbar_kws={"label": "segment mean vs chain (SD)"},
            xticklabels=[SEG_LABELS[c] for c in SEG_COLS], ax=ax)
ax.set_title("Store segment profiles (standardised against the 45-store average)")
ax.set_xticklabels(ax.get_xticklabels(), rotation=28, ha="right", fontsize=8.5)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
fig.tight_layout()
savefig(fig, "fig_16_store_segment_profiles.png")

# weekly share by segment
seg_weekly = sw.groupby(S["segment"]).sum()
seg_share = seg_weekly.div(sw.sum(axis=0), axis=1)
fig, ax = plt.subplots(figsize=(12.5, 4.5))
ax.stackplot(seg_share.columns, [seg_share.loc[s].values * 100 for s in STORE_SEGMENTS], labels=STORE_SEGMENTS,
             colors=CLUSTER_COLORS[:4], alpha=0.88)
ax.set_ylim(0, 100)
ax.set_ylabel("Share of chain sales (%)")
ax.set_title("Share of chain sales by store segment over time: holiday-dependent stores expand in November-December")
ax.legend(loc="lower left", ncol=2, fontsize=8.5, framealpha=0.9)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
for y in [2010, 2011]:
    ax.axvspan(pd.Timestamp(f"{y}-11-15"), pd.Timestamp(f"{y}-12-28"), color=NAVY, alpha=0.06)
fig.tight_layout()
savefig(fig, "fig_17_store_segment_trends.png")
print("saved store segmentation figures")
""")

md(r"""
**Reading the store segments.**

| Segment | Stores | What defines it | What it needs |
|---|---:|---|---|
| **Flagship anchors** | 10 | Largest stores (~183k sq ft, ~$1.83M/week), sales density ~$10.3k per 1,000 sq ft, +1.9% matched growth, ~$7.3k markdown per $1M, lowest local unemployment (7.0%), 2.6% holiday lift | Full assortment, protected service level, visible promotions without deep discounts |
| **Mainstream mid-market** | 18 | ~150k sq ft, ~$1.00M/week, lowest sales density (~$6.9k per 1,000 sq ft), +3.8% growth (tied strongest), ~$9.7k markdown per $1M, 3.3% holiday lift | Growth and larger baskets, with better use of markdowns |
| **Holiday-dependent value stores** | 8 | ~121k sq ft, ~$0.85M/week, highest holiday lift (+8.5%), highest markdown intensity ($11.8k per $1M), most volatile (CV 0.18), highest local unemployment (9.5%), slowest growth (+1.4%) | Early peak-season stock, markdown discipline, value messages |
| **Small efficient everyday stores** | 9 | ~40k sq ft, ~$0.43M/week, highest sales density (~$10.7k per 1,000 sq ft), lowest volatility (CV 0.09), no December lift (0.99), lowest markdown ($3.0k per $1M), +3.8% growth | Everyday essentials that stay in stock, with little seasonal depth |

**How two columns are defined.** Holiday lift is the mean over the ten flagged holiday weeks of that week's sales against the average of the weeks before and after. Markdown per $1M divides average weekly markdown over all 182 feature weeks (including weeks before the programme started) by average weekly sales, so it is an index for comparing stores. As a share of sales in the programme weeks only, markdown is 1.4% for flagships, 1.9% for mainstream, 2.3% for holiday-dependent and 0.6% for small stores, which gives the same ranking.

**Do the segments differ?** Kruskal–Wallis tests show differences in weekly sales, sales density, volatility, holiday lift, markdown intensity and local unemployment (all p ≤ 0.01). Part of that is by construction, because the same variables built the clusters. Matched-week growth does not differ (p = 0.52), so it is a useful store KPI but a weak way to separate stores. The PCA shows two axes. PC1 is scale and efficiency (heavy loadings on departments carried, December index, concentration and markdown intensity). PC2 separates seasonal, markdown-heavy stores from stable everyday formats. The assignment is moderately stable (bootstrap ARI 0.55), and the boundary between mainstream and flagship stores is soft.
""")

code(r"""
# --- department segmentation -------------------------------------------------
MD_COLS_ = MD_COLS
dw = sales.groupby(["Dept", "Date"])["Weekly_Sales"].sum().unstack().fillna(0)
D = pd.DataFrame(index=dw.index)
D.index.name = "Dept"
D["Dept"] = D.index
D["avg_weekly_total"] = dw.mean(axis=1)
D["share_of_sales"] = dw.sum(axis=1) / dw.values.sum() * 100
D["cv_weekly"] = dw.std(axis=1) / dw.mean(axis=1)
D["dec_index"] = dw.loc[:, [d.month == 12 for d in dates]].mean(axis=1) / dw.mean(axis=1)
D["nov_index"] = dw.loc[:, [d.month == 11 for d in dates]].mean(axis=1) / dw.mean(axis=1)
hol_set = set(holiday_dates)
D["holiday_lift"] = (dw.loc[:, [d in hol_set for d in dates]].mean(axis=1) / dw.loc[:, [d not in hol_set for d in dates]].mean(axis=1) - 1) * 100
D["growth_2012_vs_2011"] = (dw[w2012_matched].mean(axis=1) / dw[w2011_matched].mean(axis=1).replace(0, np.nan) - 1) * 100
D["store_count"] = sales.groupby("Dept")["Store"].nunique()

# markdown co-movement within the markdown era (dept-week totals)
mk = sales.merge(feat, on=["Store", "Date"], how="left")
mk = mk[mk["Date"] >= md_start].copy()
for c in MD_COLS:
    mk[c] = mk[c].fillna(0)
mk["md"] = mk[MD_COLS].sum(axis=1)
dmd = mk.groupby(["Dept", "Date"])[["Weekly_Sales", "md"]].sum().reset_index()
md_corr_rows = []
for dept, gd in dmd.groupby("Dept"):
    if gd["Weekly_Sales"].std() > 0 and gd["md"].std() > 0 and len(gd) >= 50:
        md_corr_rows.append((dept, gd["Weekly_Sales"].corr(gd["md"])))
D["md_corr"] = pd.Series(dict(md_corr_rows))

DEPT_COLS = ["log_volume", "cv_weekly", "dec_index", "nov_index", "holiday_lift", "md_corr", "growth_2012_vs_2011"]
D["log_volume"] = np.log10(D["avg_weekly_total"].clip(lower=1))
Dv = D[(D["avg_weekly_total"] >= 10000) & (D["store_count"] >= 20)].copy()
for c in ["cv_weekly", "dec_index", "nov_index", "holiday_lift", "md_corr", "growth_2012_vs_2011"]:
    lo, hi = Dv[c].quantile([0.02, 0.98])
    Dv[c] = Dv[c].clip(lo, hi)
Dv["growth_2012_vs_2011"] = Dv["growth_2012_vs_2011"].fillna(0)
print(f"Departments kept for segmentation: {len(Dv)} of {len(D)}; excluded (avg < $10k/wk or < 20 stores): {sorted(set(D.index) - set(Dv.index))}")
print(f"Kept departments represent {Dv['share_of_sales'].sum():.1f}% of chain sales; excluded: {D.loc[list(set(D.index) - set(Dv.index)), 'share_of_sales'].sum():.1f}%")
""")

code(r"""
# --- dept k selection, fit and profile --------------------------------------
Xd = StandardScaler().fit_transform(Dv[DEPT_COLS])
dk_rows = []
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=30, random_state=SEED).fit(Xd)
    dk_rows.append({"k": k, "Silhouette": round(silhouette_score(Xd, km.labels_), 3),
                    "Davies-Bouldin": round(davies_bouldin_score(Xd, km.labels_), 3),
                    "Calinski-Harabasz": round(calinski_harabasz_score(Xd, km.labels_), 1),
                    "Cluster sizes": "/".join(str(x) for x in np.bincount(km.labels_))})
dk_sel = pd.DataFrame(dk_rows)
save_table(dk_sel, "dept_k_selection.csv")

kmd = KMeans(n_clusters=4, n_init=30, random_state=SEED).fit(Xd)
dlabels, _ = relabel_by_metric(kmd.labels_, Dv["avg_weekly_total"].values)
Dv["cluster"] = dlabels
DEPT_SEGMENTS = ["Everyday core", "Holiday & gift seasonal", "Seasonal & promo mid-tier", "Extreme seasonal / clearance"]
Dv["segment"] = Dv["cluster"].map(dict(enumerate(DEPT_SEGMENTS)))
dprof = Dv.groupby("segment").agg(
    depts=("Dept", "size"), avg_weekly_total=("avg_weekly_total", "mean"), share_of_sales_pct=("share_of_sales", "sum"),
    cv_weekly=("cv_weekly", "mean"), dec_index=("dec_index", "mean"), nov_index=("nov_index", "mean"),
    holiday_lift_pct=("holiday_lift", "mean"), md_corr=("md_corr", "mean"), growth_pct=("growth_2012_vs_2011", "mean"),
).reindex(DEPT_SEGMENTS).reset_index()
dprof["dept_list"] = [", ".join(str(int(x)) for x in Dv.loc[Dv["segment"] == seg, "Dept"]) for seg in dprof["segment"]]
save_table(dprof, "dept_segment_profiles.csv")

# dept stability
m_d, s_d, _ = cluster_stability(Xd, 4, n_boot=30, seed=SEED)
# business separability tests across dept segments
dtest_rows = []
for col in ["avg_weekly_total", "cv_weekly", "dec_index", "holiday_lift", "md_corr"]:
    groups = [Dv.loc[Dv["segment"] == seg, col].values for seg in DEPT_SEGMENTS]
    stat, p = stats.kruskal(*groups)
    dtest_rows.append({"Feature": col, "Kruskal-Wallis H": round(float(stat), 2), "p-value": round(float(p), 6)})
dtest = pd.DataFrame(dtest_rows)
save_table(dtest, "dept_segment_tests.csv")

Dv_out = Dv[["Dept", "segment", "cluster", "avg_weekly_total", "share_of_sales", "cv_weekly", "dec_index", "nov_index",
             "holiday_lift", "md_corr", "growth_2012_vs_2011", "store_count", "log_volume"]].copy()
Dv_out.index.name = None  # keep "Dept" only as a column so merges on Dept are unambiguous
Dv_out.to_csv(RES / "dept_segments.csv", index=False)

H["seg_dept"] = {
    "depts_kept": int(len(Dv)), "depts_total": int(len(D)),
    "excluded_depts": sorted(int(x) for x in (set(D.index) - set(Dv.index))),
    "share_kept_pct": round(float(Dv["share_of_sales"].sum()), 1),
    "silhouette": round(float(silhouette_score(Xd, dlabels)), 3),
    "davies_bouldin": round(float(davies_bouldin_score(Xd, dlabels)), 3),
    "calinski_harabasz": round(float(calinski_harabasz_score(Xd, dlabels)), 1),
    "ari": round(m_d, 3),
    "segments": dprof.drop(columns=["dept_list"]).set_index("segment").round(2).to_dict(orient="index"),
    "dept_lists": dprof.set_index("segment")["dept_list"].to_dict(),
    "tests": dtest.set_index("Feature")["p-value"].to_dict(),
}
print("Dept k selection:")
print(dk_sel.to_string(index=False))
print()
print(dprof.drop(columns=["dept_list"]).round(2).to_string(index=False))
print()
print("Dept segment membership:")
for seg in DEPT_SEGMENTS:
    print(f"  {seg}: {H['seg_dept']['dept_lists'][seg]}")
print(f"\nDept stability ARI (k=4): {m_d:.3f}; separability p-values: {H['seg_dept']['tests']}")
""")

code(r"""
# --- dept segmentation figure ------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
for seg, color in zip(DEPT_SEGMENTS, CLUSTER_COLORS[:4]):
    sub = Dv[Dv["segment"] == seg]
    ax.scatter(sub["dec_index"], sub["holiday_lift"], s=np.sqrt(sub["avg_weekly_total"]) / 3.2 + 18,
               color=color, alpha=0.85, edgecolor="white", linewidth=0.8, label=f"{seg} (n={len(sub)})")
for _, r in Dv.iterrows():
    if r["Dept"] in [5, 6, 7, 12, 18, 55, 59, 72, 92]:
        ax.annotate(f"D{int(r['Dept'])}", (r["dec_index"], r["holiday_lift"]), xytext=(5, 3), textcoords="offset points", fontsize=7.5, color="#374151")
ax.axhline(0, color=NAVY, lw=0.8, ls="--")
ax.axvline(1.0, color=NAVY, lw=0.8, ls="--")
ax.set_xlabel("December index (Dec average / overall average)")
ax.set_ylabel("Holiday lift (%)")
ax.set_title("A. Department demand shapes (bubble = average weekly sales)")
ax.legend(fontsize=7.6, loc="lower right", markerscale=0.6)
ax.margins(0.08)

ax = axes[1]
zprof_d = pd.DataFrame(index=DEPT_SEGMENTS, columns=DEPT_COLS, dtype=float)
for c in DEPT_COLS:
    mu, sd = Dv[c].mean(), Dv[c].std()
    for seg in DEPT_SEGMENTS:
        zprof_d.loc[seg, c] = (Dv.loc[Dv["segment"] == seg, c].mean() - mu) / sd
labels_d = {"log_volume": "Log volume", "cv_weekly": "Weekly CV", "dec_index": "December index", "nov_index": "November index",
            "holiday_lift": "Holiday lift", "md_corr": "Markdown co-movement", "growth_2012_vs_2011": "Growth"}
sns.heatmap(zprof_d.astype(float), annot=True, fmt=".1f", cmap="RdBu_r", center=0, vmin=-1.8, vmax=1.8,
            linewidths=0.8, linecolor="white", cbar=False, xticklabels=[labels_d[c] for c in DEPT_COLS], ax=ax)
ax.set_title("B. Department segment profiles (z-scores)")
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8.3)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8.5)
fig.suptitle("Department segmentation: everyday core, holiday-gift lines, seasonal mid-tier and extreme seasonal lines", fontsize=12.5, fontweight="bold", color=NAVY, y=1.02)
fig.tight_layout()
savefig(fig, "fig_18_dept_segments.png")
print("saved dept segmentation figure")
""")

md(r"""
**Reading the department segments:**

- **Everyday core** (35 departments, 76.1% of chain sales) is stable across the year (CV 0.20), with a slightly negative holiday lift (−4.1%) and slightly negative markdown co-movement. These departments should never run out of stock.
- **Holiday & gift seasonal** (5 departments: 5, 6, 7, 55, 72, 10.2% of sales) has December sales ~2.2x its average, a +66% holiday lift and the highest markdown co-movement (+0.28). The lift compares sales in the ten flagged holiday weeks with all other weeks, averaged over the five departments. In Thanksgiving weeks alone they sell about three to five times a normal week, so peak-season stock and staffing matter most here.
- **Seasonal & promo mid-tier** (28 departments, 12.9% of sales) has a milder peak (+11% holiday lift, 1.43 December index) and a modest positive markdown co-movement.
- **Extreme seasonal / clearance** (departments 18 and 59, 0.6% of sales) has a December index of ~4.7 and a +105% holiday lift. Both values are capped at the 98th percentile before clustering, and the raw December index is above 5.8. The volume is tiny and highly concentrated, so these lines suit clearance or pop-up space better than everyday shelves.

All separability tests across the four groups give p < 0.001. The k = 4 solution (silhouette 0.24) keeps the main segments large enough to manage. The k = 2 split has a higher silhouette (0.54) but only isolates 7 departments.

The dataset is too coarse for customer-level personalisation, because it has no customer IDs, baskets or loyalty records. Section 7 therefore proposes personalisation by store segment and department segment (assortment, markdown calendar, cross-sell bundles) and describes what customer data would be needed to go further.
""")

# =============================================================================
# SECTION 8 - MARKET BASKET
# =============================================================================
md(r"""
## ML Model - 3: Market-basket / association rules (Section 6.3)

### The constraint and the inference strategy

The dataset contains **no customer transactions**, only weekly sales by store and department. A literal market-basket analysis, meaning which products are bought together in one visit, is therefore impossible. The brief acknowledges this and asks for product associations to be inferred from sales data.

I define a **store-week basket**. For each of the 6,435 store-weeks, a department is in the basket if its sales that week exceed its own 70th percentile in that store, so it is having an above-normal week. This picks up what sells strongly at the same time, removes permanent differences in store size, and gives an average basket of ~19.7 departments. I then mine pairwise association rules with the standard measures:

- **Support** = share of store-weeks in which both departments are in the basket
- **Confidence(A → B)** = P(B in basket | A in basket)
- **Lift** = P(A and B) / (P(A) × P(B)). Lift > 1 means the two are strong together more often than if they were independent

Rules are mined on stores 1–30 (4,290 store-weeks) and checked on the held-out stores 31–45 (2,145 store-weeks), so that they do not only describe noise in one set of stores. I also check triple rules and residual co-movement after removing seasonality and trend.

> **How to read these rules.** They describe departments that move together in weekly totals. They are not customer purchases. A pair with lift 3.2 means the two departments tend to have strong weeks together, which may come from a shared season, location or promotion. That makes it an idea for a shelf or bundle test and does not prove that shoppers buy the two together.
""")

code(r"""
# --- store-week baskets ------------------------------------------------------
long = sales[["Store", "Dept", "Date", "Weekly_Sales"]].copy()
q70 = long.groupby(["Store", "Dept"])["Weekly_Sales"].transform(lambda x: x.quantile(0.70))
long["item"] = long["Weekly_Sales"] > q70
B = long.pivot_table(index=["Store", "Date"], columns="Dept", values="item", aggfunc="max").fillna(False).astype(bool)
B = B.sort_index()
avg_basket = B.sum(axis=1).mean()
item_freq = B.mean(axis=0).sort_values(ascending=False)

def pair_rules(Bsub, min_support=0.05):
    arr = Bsub.values.astype(np.float32)
    cols = list(Bsub.columns)
    prev = arr.mean(axis=0)
    rows = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            sab = float((arr[:, i] * arr[:, j]).mean())
            if sab < min_support or prev[i] == 0 or prev[j] == 0:
                continue
            rows.append((cols[i], cols[j], sab, float(prev[i]), float(prev[j]), sab / prev[i], sab / prev[j], sab / (prev[i] * prev[j])))
    return pd.DataFrame(rows, columns=["A", "B", "support", "sup_A", "sup_B", "conf_A_B", "conf_B_A", "lift"]).set_index(["A", "B"])

all_rules = pair_rules(B)
store_level = B.index.get_level_values(0)
disc_stores = list(range(1, 31))
val_stores = list(range(31, 46))
Rd = pair_rules(B[store_level.isin(disc_stores)])
Rv = pair_rules(B[store_level.isin(val_stores)])

# validate top 50 discovery rules on held-out stores
top50 = Rd.sort_values("lift", ascending=False).head(50).copy()
top50 = top50.join(Rv[["lift", "support", "conf_A_B", "conf_B_A"]], rsuffix="_val")
top50["replicated"] = (top50["lift_val"] > 1.2) & (top50["support_val"] >= 0.03)
replication_rate = float(top50["replicated"].mean() * 100)
lift_corr = float(top50["lift"].corr(top50["lift_val"]))
H["basket"] = {
    "store_weeks": int(len(B)), "depts_total": int(B.shape[1]), "avg_basket_size": round(float(avg_basket), 1),
    "pairs_all": int(len(all_rules)), "pairs_min_support": 0.05,
    "discovery_pairs": int(len(Rd)), "validation_pairs": int(len(Rv)),
    "top50_n": int(len(top50)), "replicated_n": int(top50["replicated"].sum()),
    "replication_rate_pct": round(replication_rate, 1),
    "median_lift_disc": round(float(top50["lift"].median()), 2), "median_lift_val": round(float(top50["lift_val"].median()), 2),
    "lift_corr": round(lift_corr, 2),
    "top_item_share_pct": round(float(item_freq.head(10).mean() * 100), 1),
}
print(f"Baskets: {len(B):,} store-weeks x {B.shape[1]} departments; average basket {avg_basket:.1f} departments; "
      f"pairs with support >= 5%: {len(all_rules):,}")
print(f"Validation on 15 held-out stores: {H['basket']['replicated_n']} of {H['basket']['top50_n']} top-50 rules replicate "
      f"({replication_rate:.0f}%); median lift {H['basket']['median_lift_disc']} -> {H['basket']['median_lift_val']}; lift correlation {lift_corr:.2f}")
""")

code(r"""
# --- build the rules table with direction ------------------------------------
rules = all_rules.reset_index().copy()
# direction = higher-confidence implication
rules["antecedent"] = np.where(rules["conf_A_B"] >= rules["conf_B_A"], rules["A"], rules["B"])
rules["consequent"] = np.where(rules["conf_A_B"] >= rules["conf_B_A"], rules["B"], rules["A"])
rules["confidence"] = rules[["conf_A_B", "conf_B_A"]].max(axis=1)
rules = rules.join(Rv[["lift", "support"]], on=["A", "B"], rsuffix="_val")
rules["validation_lift"] = rules["lift_val"]
rules["validation_support"] = rules["support_val"]
rules["replicated"] = (rules["validation_lift"] > 1.2) & (rules["validation_support"] >= 0.03)
rules = rules.sort_values("lift", ascending=False)

# map departments to dept segments for interpretation
dept_seg_map = Dv.set_index("Dept")["segment"].to_dict()
rules["antecedent_segment"] = rules["antecedent"].map(dept_seg_map)
rules["consequent_segment"] = rules["consequent"].map(dept_seg_map)
rules["rule"] = rules["antecedent"].astype(str) + " -> " + rules["consequent"].astype(str)
rules_out = rules[["rule", "antecedent", "consequent", "support", "confidence", "lift", "conf_A_B", "conf_B_A",
                   "validation_lift", "validation_support", "replicated", "antecedent_segment", "consequent_segment"]].head(40).copy()
for c in ["support", "confidence", "lift", "conf_A_B", "conf_B_A", "validation_lift", "validation_support"]:
    rules_out[c] = rules_out[c].round(3)
save_table(rules_out, "association_rules.csv")

# item frequencies (anchor departments)
item_freq_out = item_freq.rename("basket_frequency").reset_index().rename(columns={"Dept": "Dept"})
item_freq_out["segment"] = item_freq_out["Dept"].map(dept_seg_map)
save_table(item_freq_out, "basket_item_frequencies.csv")

# triple rules for the 15 most frequent departments
top_items = list(item_freq.head(15).index)
Bt = B[top_items].values.astype(np.float32)
prev = B[top_items].mean(axis=0).values
tri = []
for i, j, k in combinations(range(len(top_items)), 3):
    s = float((Bt[:, i] * Bt[:, j] * Bt[:, k]).mean())
    if s >= 0.08:
        tri.append((top_items[i], top_items[j], top_items[k], s, s / (prev[i] * prev[j] * prev[k])))
tri_df = pd.DataFrame(tri, columns=["A", "B", "C", "support", "lift"]).sort_values("lift", ascending=False)
tri_df["support"] = tri_df["support"].round(3)
tri_df["lift"] = tri_df["lift"].round(2)
save_table(tri_df.head(20), "association_triples.csv")

H["basket"]["top_rules"] = [{"rule": r["rule"], "support_pct": round(r["support"] * 100, 1), "confidence_pct": round(r["confidence"] * 100, 1),
                             "lift": round(r["lift"], 2), "validation_lift": round(r["validation_lift"], 2)} for _, r in rules.head(8).iterrows()]
H["basket"]["top_triples"] = [{"triple": f"{int(r['A'])} + {int(r['B'])} + {int(r['C'])}", "support_pct": round(r["support"] * 100, 1), "lift": round(r["lift"], 2)} for _, r in tri_df.head(5).iterrows()]
print("Top 12 association rules by lift:")
print(rules_out.head(12).to_string(index=False))
print()
print("Top triples (support >= 8%):")
print(tri_df.head(8).to_string(index=False))
""")

code(r"""
# --- dept affinity: co-movement after removing seasonality and trend ---------
top20 = list(item_freq.head(20).index)
dw_top = dw.loc[top20].T  # 143 x 20
t_idx = np.arange(len(dw_top))
X_seas = [np.ones(len(dw_top)), t_idx]
for k in range(1, 5):
    X_seas += [np.sin(2 * np.pi * k * t_idx / 52.18), np.cos(2 * np.pi * k * t_idx / 52.18)]
X_seas = np.column_stack(X_seas)
resid = {}
for dept in top20:
    y = dw_top[dept].values
    beta = np.linalg.lstsq(X_seas, y, rcond=None)[0]
    resid[dept] = y - X_seas @ beta
resid_df = pd.DataFrame(resid)
aff_corr = resid_df.corr()
from scipy.cluster.hierarchy import leaves_list, linkage
link = linkage(1 - aff_corr.values, method="average")
order_idx = leaves_list(link)
ordered = [top20[i] for i in order_idx]
aff_ordered = aff_corr.loc[ordered, ordered]
save_table(aff_corr.reset_index().rename(columns={"index": "Dept"}), "dept_affinity_corr.csv")

# strongest residual co-movement pairs
aff_pairs = []
for i, j in combinations(range(len(top20)), 2):
    aff_pairs.append((top20[i], top20[j], float(aff_corr.iloc[i, j])))
aff_pairs = pd.DataFrame(aff_pairs, columns=["A", "B", "residual_corr"]).sort_values("residual_corr", ascending=False)
aff_pairs["both_segments"] = aff_pairs["A"].map(dept_seg_map) + " | " + aff_pairs["B"].map(dept_seg_map)
save_table(aff_pairs.head(20).round(3), "dept_co_movement_top.csv")
H["basket"]["top_comovement"] = [{"pair": f"{int(r['A'])}-{int(r['B'])}", "corr": round(r["residual_corr"], 2)} for _, r in aff_pairs.head(5).iterrows()]
print("Top residual co-movement pairs (top-20 departments):")
print(aff_pairs.head(8).round(3).to_string(index=False))
""")

code(r"""
# --- basket figures ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(10.5, 6.4))
sns.heatmap(aff_ordered.round(2), cmap="RdBu_r", center=0, vmin=-0.8, vmax=0.8, annot=True, fmt=".1f",
            annot_kws={"size": 6.5}, linewidths=0.5, linecolor="white", cbar_kws={"label": "residual correlation"},
            xticklabels=[f"D{d}" for d in ordered], yticklabels=[f"D{d}" for d in ordered], ax=ax)
ax.set_title("Department co-movement after removing annual seasonality and trend (top 20 departments, hierarchical order)")
ax.tick_params(axis="both", labelsize=7.5)
fig.tight_layout()
savefig(fig, "fig_19_dept_affinity_heatmap.png")

fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8))
ax = axes[0]
top12 = rules.head(12).iloc[::-1]
colors12 = [TEAL if r else "#9AA3AF" for r in top12["replicated"]]
ax.barh(top12["rule"], top12["lift"], color=colors12, height=0.64)
for i, (v, s, c) in enumerate(zip(top12["lift"], top12["support"], top12["confidence"])):
    ax.text(v + 0.05, i, f"{v:.2f}  (sup {s*100:.0f}%, conf {c*100:.0f}%)", va="center", fontsize=7.6, color="#374151")
ax.set_xlim(0, top12["lift"].max() * 1.55)
ax.set_xlabel("Lift (teal = replicated in held-out stores)")
ax.set_title("A. Top 12 association rules by lift")
ax.grid(axis="y", visible=False)

ax = axes[1]
ax.scatter(top50["lift"], top50["lift_val"], s=46, color=TEAL, alpha=0.8, edgecolor="white", linewidth=0.6)
lim = [min(top50["lift"].min(), top50["lift_val"].min()) - 0.2, max(top50["lift"].max(), top50["lift_val"].max()) + 0.2]
ax.plot(lim, lim, color=NAVY, ls="--", lw=1.2, label="y = x (perfect replication)")
ax.axhline(1.2, color=CORAL, ls=":", lw=1.2, label="lift = 1.2 replication threshold")
ax.set_xlabel("Lift in discovery stores 1-30")
ax.set_ylabel("Lift in held-out stores 31-45")
ax.set_title(f"B. Rule replication: {H['basket']['replicated_n']}/{H['basket']['top50_n']} top-50 rules replicate (r = {H['basket']['lift_corr']:.2f})")
ax.legend(fontsize=8, loc="upper left")
fig.suptitle("Association rules from store-week baskets: high lift, repeated in held-out stores that share the same calendar", fontsize=13, fontweight="bold", color=NAVY, y=1.03)
fig.tight_layout()
savefig(fig, "fig_20_association_rules.png")
print("saved basket figures")
""")

md(r"""
**Reading the rules.** The strongest association is between Departments 24 and 33 (lift 3.20, support 20.4%, confidence 80.9% from 33 to 24 and 80.5% in reverse), so the pair behaves almost like one block of demand. The next strongest pairs are 1 and 18 (lift 2.60, confidence 78.0% from 18 to 1), 90 and 92 (2.55, 76.5%), 34 and 35 (2.41, 59.9%), 5 and 55 (2.37, 70.3% from 55 to 5) and 16 and 56 (2.37, 71.3% from 56 to 16). Triples such as {2, 4, 13} (support 14.7%, lift 5.41) and {2, 4, 95} (14.6%, 5.38) show small groups that peak together. I treat them as exploratory, because support for three departments is always lower.

**Test 1, held-out stores.** 49 of the top 50 discovery rules replicate in the 15 held-out stores with lift > 1.2 and support ≥ 3%. The median lift is almost unchanged (2.10 against 2.14) and the lift correlation is 0.50. This test is weaker than it looks, because the held-out stores live through the same calendar weeks: 60% of all discovery pairs pass it.

**Test 2, the same calendar week.** When stores are compared only within the same week, the median lift of the top 50 falls from 2.18 to 1.14 and 18 of the 50 stay above 1.2. Among the leading pairs, 90-92 (1.49), 24-33 (1.34) and 34-35 (1.27) hold up, while 1-18 (1.02) is almost entirely calendar.

**Residual co-movement.** The heatmap removes a smooth annual curve and a trend, but not one-week holiday spikes. The strongest residual pairs are 46–82 (r = 0.98), 7–14 (0.91), 92–90 (0.91) and 7–21 (0.91). Department 7 (holiday & gift) also moves with mid-tier departments. On 52-week changes, a stricter adjustment, 46-82 drops to 0.63 and 7-14 to 0.61.

**Business use.** The pairs are ideas for shelf placement, bundles and a shared promotion calendar. Departments 18 and 59 are the two extreme-seasonal departments and appear repeatedly with seasonal mid-tier departments, so they suit joint seasonal promotions. Departments 90 and 92 both belong to the everyday core, so they suit an everyday bundle. Because the data is aggregated, every rule needs a store-level A/B test before rollout, and the anonymised department IDs mean margins and products are unknown.
""")

# =============================================================================
# SECTION 9 - EXTERNAL FACTORS & MARKDOWN
# =============================================================================
md(r"""
## External factors and markdown effectiveness (Section 6.4)

### Two different questions

The brief asks how external factors (CPI, unemployment, fuel, regional climate) influence sales and how to use them. That is really two questions, and mixing them leads to bad decisions:

1. **Cross-sectional:** do stores in areas with higher unemployment or CPI sell less or grow more slowly? This informs where to invest and how to segment.
2. **Time-series:** do weekly changes in macro variables or weather predict sales beyond seasonality and momentum? This decides what the forecast needs.

I answer both, and Section 6.5 adds the ablation. For markdowns, the question is whether markdown spend is associated with higher sales once store and week effects are controlled.
""")

code(r"""
# --- store-level external relationships --------------------------------------
# S already holds matched-week growth and matched-week unemployment change.
pairs_ext = [
    ("Unemployment change (pp) vs matched-week sales growth", "unemp_change", "growth_2012_vs_2011", "store"),
    ("Average unemployment (%) vs sales per 1,000 sq ft", "avg_unemployment", "sales_per_1000sqft", "store"),
    ("Average unemployment (%) vs matched-week growth", "avg_unemployment", "growth_2012_vs_2011", "store"),
    ("Average CPI vs sales per 1,000 sq ft", "avg_cpi", "sales_per_1000sqft", "store"),
    ("Average fuel price vs matched-week growth", "avg_fuel", "growth_2012_vs_2011", "store"),
    ("Average temperature (F) vs sales per 1,000 sq ft", "avg_temp", "sales_per_1000sqft", "store"),
    ("Average temperature (F) vs December index", "avg_temp", "dec_index", "store"),
]
ext_rows = []
for label, x, y, _ in pairs_ext:
    rho, prho = stats.spearmanr(S[x], S[y])
    rp, pp = stats.pearsonr(S[x], S[y])
    ext_rows.append({"Relationship": label, "Spearman rho": round(float(rho), 3), "Spearman p": round(float(prho), 4),
                     "Pearson r": round(float(rp), 3), "Pearson p": round(float(pp), 4), "n": int(len(S)), "Level": "Store (n=45)"})

# chain-level year-over-year associations (91 overlapping weeks)
chain_yoy = chain / chain.shift(52) - 1
ext_weekly = feat.groupby("Date")[["CPI", "Unemployment", "Fuel_Price", "Temperature"]].mean()
yoy_df = pd.DataFrame({"chain_yoy": chain_yoy, "chain_level": chain}).join(ext_weekly).dropna()
for x in ["CPI", "Unemployment", "Fuel_Price", "Temperature"]:
    rho, prho = stats.spearmanr(yoy_df[x], yoy_df["chain_yoy"])
    rp, pp = stats.pearsonr(yoy_df[x], yoy_df["chain_yoy"])
    ext_rows.append({"Relationship": f"{x} vs chain YoY sales growth", "Spearman rho": round(float(rho), 3), "Spearman p": round(float(prho), 4),
                     "Pearson r": round(float(rp), 3), "Pearson p": round(float(pp), 4), "n": int(len(yoy_df)), "Level": "Chain (91 weeks)"})
ext_table = pd.DataFrame(ext_rows)
save_table(ext_table, "external_correlations.csv")

H["external"] = {
    "unemp_change_growth_rho": round(float(stats.spearmanr(S["unemp_change"], S["growth_2012_vs_2011"]).statistic), 3),
    "unemp_change_growth_p": round(float(stats.spearmanr(S["unemp_change"], S["growth_2012_vs_2011"]).pvalue), 4),
    "unemp_change_growth_pearson": round(float(stats.pearsonr(S["unemp_change"], S["growth_2012_vs_2011"]).statistic), 3),
    "temp_persqft_rho": round(float(stats.spearmanr(S["avg_temp"], S["sales_per_1000sqft"]).statistic), 3),
    "temp_persqft_p": round(float(stats.spearmanr(S["avg_temp"], S["sales_per_1000sqft"]).pvalue), 4),
    "temp_dec_rho": round(float(stats.spearmanr(S["avg_temp"], S["dec_index"]).statistic), 3),
    "temp_dec_p": round(float(stats.spearmanr(S["avg_temp"], S["dec_index"]).pvalue), 4),
    "chain_yoy_cpi_r": round(float(stats.pearsonr(yoy_df["CPI"], yoy_df["chain_yoy"]).statistic), 3),
    "chain_yoy_unemp_r": round(float(stats.pearsonr(yoy_df["Unemployment"], yoy_df["chain_yoy"]).statistic), 3),
    "chain_yoy_fuel_r": round(float(stats.pearsonr(yoy_df["Fuel_Price"], yoy_df["chain_yoy"]).statistic), 3),
    "chain_yoy_temp_r": round(float(stats.pearsonr(yoy_df["Temperature"], yoy_df["chain_yoy"]).statistic), 3),
}
print(ext_table.to_string(index=False))
""")

code(r"""
# --- external relationship figure --------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.4))
ax = axes[0, 0]
x, y = S["unemp_change"], S["growth_2012_vs_2011"]
ax.scatter(x, y, s=62, color=TEAL, edgecolor="white", linewidth=0.8)
b1, b0 = np.polyfit(x, y, 1)
xs = np.linspace(x.min(), x.max(), 50)
ax.plot(xs, b0 + b1 * xs, color=CORAL, lw=1.8)
ax.set_title(f"A. Local unemployment change vs store sales growth\nSpearman rho = {H['external']['unemp_change_growth_rho']:+.2f} (p = {H['external']['unemp_change_growth_p']:.3f})")
ax.set_xlabel("Change in unemployment, 2012 vs 2011 matched weeks (pp)")
ax.set_ylabel("Matched-week sales growth 2012 vs 2011 (%)")

ax = axes[0, 1]
x, y = S["avg_temp"], S["sales_per_1000sqft"]
ax.scatter(x, y, s=62, color="#4C6FFF", edgecolor="white", linewidth=0.8)
b1, b0 = np.polyfit(x, y, 1)
xs = np.linspace(x.min(), x.max(), 50)
ax.plot(xs, b0 + b1 * xs, color=CORAL, lw=1.8)
ax.set_title(f"B. Regional temperature vs sales density\nSpearman rho = {H['external']['temp_persqft_rho']:+.2f} (p = {H['external']['temp_persqft_p']:.3f})")
ax.set_xlabel("Average temperature (F)")
ax.set_ylabel("Sales per 1,000 sq ft ($)")

ax = axes[1, 0]
x, y = S["avg_temp"], S["dec_index"]
ax.scatter(x, y, s=62, color=AMBER, edgecolor="white", linewidth=0.8)
b1, b0 = np.polyfit(x, y, 1)
xs = np.linspace(x.min(), x.max(), 50)
ax.plot(xs, b0 + b1 * xs, color=CORAL, lw=1.8)
ax.set_title(f"C. Regional temperature vs December seasonality\nSpearman rho = {H['external']['temp_dec_rho']:+.2f} (p = {H['external']['temp_dec_p']:.3f})")
ax.set_xlabel("Average temperature (F)")
ax.set_ylabel("December sales index")

ax = axes[1, 1]
ax.scatter(yoy_df["Unemployment"], yoy_df["chain_yoy"] * 100, s=30, color=CORAL, alpha=0.75, edgecolor="white", linewidth=0.4)
b1, b0 = np.polyfit(yoy_df["Unemployment"], yoy_df["chain_yoy"] * 100, 1)
xs = np.linspace(yoy_df["Unemployment"].min(), yoy_df["Unemployment"].max(), 50)
ax.plot(xs, b0 + b1 * xs, color=NAVY, lw=1.8)
ax.set_title(f"D. Chain YoY sales growth vs average unemployment\nPearson r = {H['external']['chain_yoy_unemp_r']:+.2f} (n = {len(yoy_df)} weeks)")
ax.set_xlabel("Average unemployment rate (%)")
ax.set_ylabel("Chain YoY sales growth (%)")
fig.suptitle("External factors: local labour markets track store growth; climate tracks format and seasonality", fontsize=13, fontweight="bold", color=NAVY, y=1.01)
fig.tight_layout()
savefig(fig, "fig_21_external_store_relationships.png")
""")

md(r"""
**Reading the external relationships.**

- **Local labour market:** stores in areas where unemployment fell less (or rose) from 2011 to 2012 grew more slowly: Spearman ρ = −0.31, p = 0.041 (Pearson r = −0.25, p = 0.10). The effect is modest and 45 stores is a small sample, so I read it as something to monitor and make no causal claim.
- **Average unemployment level** is not associated with sales density (ρ = −0.01, p = 0.93), and its link with matched-week growth is weak (ρ = −0.28, p = 0.067).
- **Climate:** warmer regions have higher sales per sq ft (ρ = +0.30, p = 0.044) and a smaller December peak (ρ = −0.41, p = 0.005), so stores in cold regions depend more on the holidays.
- **Chain level:** YoY sales growth correlates with CPI (Spearman +0.43 / Pearson +0.40) and unemployment (Spearman −0.43 / Pearson −0.35) over 91 weeks. Both series are trended, so this is only a description. Fuel and temperature show almost no chain-level YoY association. The ablation in Section 6.5 is the real test of what these variables add to a forecast.
""")

code(r"""
# --- temperature sensitivity of departments ----------------------------------
dw_all = sales.groupby(["Dept", "Date"])["Weekly_Sales"].sum().unstack().fillna(0)
temp_weekly = feat.groupby("Date")["Temperature"].mean()
tcorr = dw_all.apply(lambda r: r.corr(temp_weekly), axis=1).dropna().sort_values()
temp_table = pd.DataFrame({"Dept": tcorr.index, "Temperature correlation": tcorr.values.round(3)})
temp_table["Segment"] = temp_table["Dept"].map(dept_seg_map)
temp_table["Direction"] = np.where(temp_table["Temperature correlation"] < 0, "Cold-weather demand", "Warm-weather demand")
save_table(temp_table, "temperature_sensitivity.csv")
H["external"]["temp_negative_depts"] = int((tcorr < 0).sum())
H["external"]["temp_total_depts"] = int(len(tcorr))
H["external"]["temp_cold_top"] = [(int(d), round(float(v), 2)) for d, v in tcorr.head(6).items()]
H["external"]["temp_warm_top"] = [(int(d), round(float(v), 2)) for d, v in tcorr.tail(6).items()]

fig, ax = plt.subplots(figsize=(11, 5.8))
sel = pd.concat([tcorr.head(8), tcorr.tail(8)])
colors = [CORAL if v < 0 else TEAL for v in sel.values]
ax.barh([f"Dept {int(d)}" for d in sel.index], sel.values, color=colors, height=0.66)
for i, v in enumerate(sel.values):
    ax.text(v + (0.025 if v >= 0 else -0.025), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.4, color="#374151")
ax.axvline(0, color=NAVY, lw=1)
ax.set_xlim(-1.05, 1.05)
ax.set_title(f"Correlation of department weekly sales with average temperature ({H['external']['temp_negative_depts']} of {H['external']['temp_total_depts']} departments are negative)")
ax.set_xlabel("Pearson correlation with weekly temperature")
ax.grid(axis="y", visible=False)
fig.tight_layout()
savefig(fig, "fig_22_temperature_sensitivity.png")
print(f"Temperature-sensitive departments: {H['external']['temp_negative_depts']} of {len(tcorr)} negative. "
      f"Coldest: {H['external']['temp_cold_top']}; warmest: {H['external']['temp_warm_top']}")
""")

code(r"""
# --- markdown: descriptive, two-way FE and per-department elasticity ---------
swk = sales.groupby(["Store", "Date"])["Weekly_Sales"].sum().reset_index().merge(feat, on=["Store", "Date"], how="left")
swk = swk[swk["Date"] >= md_start].copy()
for c in MD_COLS:
    swk[c] = swk[c].fillna(0)
swk["md_total"] = swk[MD_COLS].sum(axis=1)

def demean(M, g1, g2, iters=25):
    M = np.asarray(M, dtype=float).reshape(len(M), -1).copy()
    for _ in range(iters):
        M = M - pd.DataFrame(M).groupby(g1).transform("mean").values
        M = M - pd.DataFrame(M).groupby(g2).transform("mean").values
    return M

# store-week panel: store FE + week FE
y = swk["Weekly_Sales"].values.reshape(-1, 1)
g1 = pd.factorize(swk["Store"])[0]
g2 = pd.factorize(swk["Date"])[0]
yr = demean(y, g1, g2).ravel()
xr = demean(swk[["md_total"]].values, g1, g2).ravel()
xr = xr - xr.mean()
yr = yr - yr.mean()
beta_md = float((xr @ yr) / (xr @ xr))
resid_md = yr - beta_md * xr
dof = len(swk) - (swk["Store"].nunique() + swk["Date"].nunique() - 1) - 1
se_md = float(np.sqrt((resid_md @ resid_md / dof) / (xr @ xr)))
t_md = beta_md / se_md
p_md = float(2 * (1 - stats.t.cdf(abs(t_md), dof)))
within_r2 = float(1 - np.var(resid_md) / np.var(yr))

# descriptive statistics
md_by_holiday = swk.groupby("IsHoliday").agg(store_weeks=("md_total", "size"), avg_markdown=("md_total", "mean"), avg_sales=("Weekly_Sales", "mean")).reset_index()
md_by_month = swk.assign(month=swk["Date"].dt.month).groupby("month")["md_total"].mean().reset_index().rename(columns={"md_total": "avg_markdown"})
md_by_segment = swk.merge(S[["Store", "segment"]], on="Store", how="left").groupby("segment").agg(avg_markdown_per_store_week=("md_total", "mean"), avg_weekly_sales=("Weekly_Sales", "mean")).reindex(STORE_SEGMENTS).reset_index()
md_by_segment["markdown_pct_of_sales"] = md_by_segment["avg_markdown_per_store_week"] / md_by_segment["avg_weekly_sales"] * 100
save_table(md_by_holiday.round(1), "markdown_by_holiday.csv")
save_table(md_by_month.round(1), "markdown_by_month.csv")
save_table(md_by_segment.round(1), "markdown_by_segment.csv")

# per-department elasticity: store FE + week FE on store-dept-week rows in markdown era
mkt = sales.merge(feat, on=["Store", "Date"], how="left")
mkt = mkt[mkt["Date"] >= md_start].copy()
for c in MD_COLS:
    mkt[c] = mkt[c].fillna(0)
mkt["md_total"] = mkt[MD_COLS].sum(axis=1)
elast_rows = []
for dept, gd in mkt.groupby("Dept"):
    if len(gd) < 1000 or gd["md_total"].std() == 0 or gd["Weekly_Sales"].std() == 0:
        continue
    s_code = pd.factorize(gd["Store"])[0]
    w_code = pd.factorize(gd["Date"])[0]
    yr_d = demean(gd["Weekly_Sales"].values.reshape(-1, 1), s_code, w_code).ravel()
    xr_d = demean(gd["md_total"].values.reshape(-1, 1), s_code, w_code).ravel()
    xr_d = xr_d - xr_d.mean()
    yr_d = yr_d - yr_d.mean()
    if xr_d @ xr_d == 0:
        continue
    b = float((xr_d @ yr_d) / (xr_d @ xr_d))
    elast = b * float(gd["md_total"].mean() / gd["Weekly_Sales"].mean())
    elast_rows.append({"Dept": int(dept), "beta_dollars_per_dollar": b, "elasticity": elast,
                       "mean_weekly_sales": float(gd["Weekly_Sales"].mean()), "mean_markdown": float(gd["md_total"].mean()), "rows": len(gd)})
elasticity = pd.DataFrame(elast_rows)
elasticity["segment"] = elasticity["Dept"].map(dept_seg_map)
elasticity = elasticity.sort_values("elasticity", ascending=False)
save_table(elasticity.round(4), "markdown_elasticity.csv")

H["markdown"] = {
    "store_week_beta": round(beta_md, 3), "store_week_se": round(se_md, 3), "store_week_t": round(t_md, 2),
    "store_week_p": round(p_md, 4), "within_r2": round(within_r2, 4),
    "holiday_md": round(float(md_by_holiday.loc[md_by_holiday["IsHoliday"], "avg_markdown"].iloc[0]), 0),
    "nonholiday_md": round(float(md_by_holiday.loc[~md_by_holiday["IsHoliday"], "avg_markdown"].iloc[0]), 0),
    "holiday_sales": round(float(md_by_holiday.loc[md_by_holiday["IsHoliday"], "avg_sales"].iloc[0]), 0),
    "nonholiday_sales": round(float(md_by_holiday.loc[~md_by_holiday["IsHoliday"], "avg_sales"].iloc[0]), 0),
    "n_depts": int(len(elasticity)), "positive": int((elasticity["elasticity"] > 0).sum()),
    "median_elasticity": round(float(elasticity["elasticity"].median()), 4),
    "top_positive": [{"dept": int(r["Dept"]), "elasticity": round(float(r["elasticity"]), 3)} for _, r in elasticity.head(6).iterrows()],
    "top_negative": [{"dept": int(r["Dept"]), "elasticity": round(float(r["elasticity"]), 3)} for _, r in elasticity.tail(5).iterrows()],
    "md_by_segment": md_by_segment[["segment", "avg_markdown_per_store_week", "markdown_pct_of_sales"]].round(2).to_dict(orient="records"),
}
print(f"Store-week two-way FE: $1 of markdown is associated with ${beta_md:.2f} of same-week sales "
      f"(SE ${se_md:.2f}, t = {t_md:.2f}, p = {p_md:.3f}); within R2 = {within_r2:.4f}")
print(f"Markdown by holiday: ${H['markdown']['holiday_md']:,.0f} (holiday) vs ${H['markdown']['nonholiday_md']:,.0f} (non-holiday) per store-week")
print(f"Per-department elasticity: {H['markdown']['positive']} of {H['markdown']['n_depts']} positive; median {H['markdown']['median_elasticity']:+.4f}")
print("Most markdown-responsive departments:", H["markdown"]["top_positive"])
print("Least responsive / negative:", H["markdown"]["top_negative"])
""")

code(r"""
# --- markdown figure ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7))
ax = axes[0]
month_names_short = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
colors_m = [CORAL if m in (11, 12, 2) else TEAL for m in md_by_month["month"]]
bars = ax.bar([month_names_short[m - 1] for m in md_by_month["month"]], md_by_month["avg_markdown"] / 1000, color=colors_m, width=0.66)
for b, v in zip(bars, md_by_month["avg_markdown"] / 1000):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.0f}", ha="center", fontsize=8, color="#374151")
ax.set_title("A. Average markdown spend per store-week by month (markdown era)")
ax.set_ylabel("Markdown spend ($ thousands)")
ax.grid(axis="x", visible=False)

ax = axes[1]
sel_e = pd.concat([elasticity.head(6), elasticity.tail(4)])
colors_e = [TEAL if v > 0 else CORAL for v in sel_e["elasticity"]]
ax.barh([f"Dept {int(d)}" for d in sel_e["Dept"]], sel_e["elasticity"], color=colors_e, height=0.64)
for i, v in enumerate(sel_e["elasticity"]):
    ax.text(v + (0.006 if v >= 0 else -0.006), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8, color="#374151")
ax.axvline(0, color=NAVY, lw=1)
ax.set_xlim(-0.28, 0.32)
ax.set_title("B. Markdown elasticity by department (store+week FE)")
ax.set_xlabel("Elasticity: % change in sales per 1% change in markdown spend")
ax.grid(axis="y", visible=False)
fig.suptitle("Markdowns cluster around holidays and are only weakly associated with same-week sales after controls", fontsize=12.8, fontweight="bold", color=NAVY, y=1.03)
fig.tight_layout()
savefig(fig, "fig_23_markdown_analysis.png")
print("saved markdown figure")
""")

md(r"""
**Reading the markdown evidence:**

- **Markdowns are concentrated in busy weeks.** Holiday store-weeks carry about $36.6k of markdown against $16.0k in non-holiday weeks, and November and February are the heaviest months. The raw positive correlation between markdowns and sales (~0.44 at store-week level since the programme started) therefore says more about timing than about whether promotions work.
- **After controlling for store and week fixed effects**, each additional $1 of markdown is associated with about $0.64 of same-week sales (conventional SE ≈ $0.21, t ≈ 3.0, p ≈ 0.003). The within-R² is only 0.004, so markdowns explain under 0.5% of the week-to-week variation that is left. That standard error assumes independent errors. Clustering by store gives $0.26 (p = 0.017). Clustering by week gives $1.20, and the estimate can no longer be told apart from zero. Stores and weeks also receive markdowns for reasons the data does not show, such as clearance, competition or stock levels, so the coefficient is not a causal ROI.
- **Department-level elasticities vary widely:** 33 of 69 departments are positive and 36 negative, with a median near zero. The six most positive are Depts 59 (+0.24), 18 (+0.22), 72 (+0.18), 5 (+0.16), 55 (+0.15) and 6 (+0.13). The most negative are 16 (−0.20), 56 (−0.16), 85 (−0.06), 35 (−0.05) and 9 (−0.05). Departments 18 and 59 are the two extreme-seasonal lines, and 72, 5, 55 and 6 are holiday-gift lines. This fits markdowns being used to move seasonal stock more than to lift everyday demand.
- **What to do with it:** test markdowns in selected departments before any chain-wide use. Start with the departments that have a positive elasticity, compare matched stores, and track margin as well as revenue. The data does not support a claim that markdowns lift sales by a fixed percentage.
""")

# =============================================================================
# SECTION 10 - DEMAND FORECASTING
# =============================================================================
md(r"""
## ML Model - 4: Demand forecasting (Section 6.5)

### The task, the split and the metrics

I forecast weekly sales for every store–department series, one week ahead, and score the forecasts over 26 consecutive weeks. The model is trained once, and each week's lags use the actual sales of the weeks before it. Longer horizons (2 and 4 weeks) are tested separately below. The split is chronological:

| Split | Weeks | Dates | Purpose |
|---|---|---|---|
| Training | 117 | 2010-02-05 to 2012-04-27 | Fit candidate models. Lag models use the 185,611 rows with a 52-week history, whose target weeks run from Feb 2011: 65 weeks and one Christmas |
| Validation | 13 | 2012-02-03 to 2012-04-27 | Tune hyperparameters and choose the feature set / model family (last 13 weeks of training) |
| Holdout | 26 | 2012-05-04 to 2012-10-26 | Final evaluation of the model chosen on validation. All candidates and ablations are also shown on it for comparison (75,472 store-dept-weeks) |

The holdout contains Labor Day (2012-09-07) but not Thanksgiving or Christmas, because the sales table ends on 2012-10-26. This is a serious limitation: this holdout does not measure peak-season accuracy. Section 6.6 runs a separate Nov–Dec 2011 backtest, and the model does not beat last year's sales there.

**Metrics.** I report MAE, RMSE, WMAE (holiday weeks weighted 5x, the Walmart competition metric), WAPE (sum of absolute error / sum of actual sales, which is stable when some rows have low volume) and R². Row-level MAPE breaks down when weekly sales can be near zero or negative, so MAPE appears only at store-week and chain level.

**Feature sets** (defined in Section 5 and tested by ablation):

| Set | Contents | Availability |
|---|---|---|
| **F0** | Calendar + store format + store/dept IDs, no lags, no external, no markdown | Cold start / new series only |
| **F1: main** | F0 + lags 1–4, 52, 53 + rolling 4/13 + lagged external + lagged markdown | Origin-safe: known at the start of the forecast week |
| **F2** | F1 + same-week external + same-week markdown | Full information, needs a feed for the target week |

I also compare Ridge, HistGradientBoosting and Random Forest, then test 1/2/4-week direct horizons, chain-level time-series models, anomaly-cleaning variants and external-factor ablations.
""")

code(r"""
# --- forecast splits and feature sets ----------------------------------------
df["holiday_type_code"] = df["holiday_type"].map({"None": 0, "Super Bowl": 1, "Labor Day": 2, "Thanksgiving": 3, "Christmas": 4})
df["store_type_code"] = df["Type"].map({"A": 0, "B": 1, "C": 2})

BASE = ["Store", "Dept", "store_type_code", "Size", "week", "month", "IsHoliday", "holiday_type_code", "week_sin", "week_cos"]
LAG = ["lag_1", "lag_2", "lag_3", "lag_4", "lag_52", "lag_53", "roll_mean_4", "roll_mean_13", "roll_std_13"]
EXT_LAG = ["Temperature_lag1", "Fuel_Price_lag1", "CPI_lag1", "Unemployment_lag1"]
MD_LAG = ["total_markdown_lag1"]
EXT_CUR = ["Temperature", "Fuel_Price", "CPI", "Unemployment"]
MD_CUR = ["total_markdown", "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5"]

F0 = BASE
F1 = BASE + LAG + EXT_LAG + MD_LAG
F1_NO_EXT = BASE + LAG + MD_LAG
F1_NO_MD = BASE + LAG + EXT_LAG
F2 = F1 + EXT_CUR + MD_CUR
F2_NO_EXT = F2[:]
for _c in EXT_CUR:
    F2_NO_EXT.remove(_c)
F2_NO_MD = F2[:]
for _c in MD_CUR:
    F2_NO_MD.remove(_c)

cutoff = pd.Timestamp("2012-04-27")      # last training week
val_cut = pd.Timestamp("2012-01-27")     # last week before the 13-week validation window
train_all = df[df["Date"] <= cutoff].copy()
hold_all = df[df["Date"] > cutoff].copy()
tr = train_all.dropna(subset=["lag_1", "lag_52", "roll_mean_13"]).copy()
ho = hold_all.dropna(subset=["lag_1", "lag_52", "roll_mean_13"]).copy()
trn = tr[tr["Date"] <= val_cut].copy()
val = tr[tr["Date"] > val_cut].copy()

H["forecast"] = {
    "cutoff": str(cutoff.date()), "val_start": str(val["Date"].min().date()), "holdout_start": str(ho["Date"].min().date()),
    "holdout_end": str(ho["Date"].max().date()), "holdout_weeks": int(ho["Date"].nunique()),
    "train_all_rows": int(len(train_all)), "train_rows": int(len(tr)), "val_rows": int(len(val)),
    "holdout_rows": int(len(ho)), "holdout_rows_dropped_no_history": int(len(hold_all) - len(ho)),
}
print(f"Training: {len(train_all):,} rows total; {len(tr):,} with 52-week history (used by lag models)")
print(f"Validation: {len(val):,} rows ({val['Date'].min().date()} -> {val['Date'].max().date()})")
print(f"Holdout: {len(ho):,} rows, {ho['Date'].nunique()} weeks ({ho['Date'].min().date()} -> {ho['Date'].max().date()}); "
      f"{len(hold_all) - len(ho):,} holdout rows ({((len(hold_all)-len(ho))/len(hold_all)*100):.1f}%) lack a 52-week history and are excluded from lag-model evaluation")
print(f"Feature counts: F0={len(F0)}, F1={len(F1)}, F2={len(F2)}, F1_no_ext={len(F1_NO_EXT)}, F1_no_md={len(F1_NO_MD)}")
""")

code(r"""
# --- candidate models --------------------------------------------------------
from sklearn.pipeline import make_pipeline

RF_CONFIGS = {
    "RF-1": dict(n_estimators=160, max_depth=20, min_samples_leaf=3, max_features=0.7),
    "RF-2": dict(n_estimators=120, max_depth=18, min_samples_leaf=5, max_features=0.6),
    "RF-3": dict(n_estimators=100, max_depth=18, min_samples_leaf=10, max_features=0.6),
}

def make_model(kind):
    if kind == "rf1":
        return RandomForestRegressor(n_jobs=-1, random_state=SEED, **RF_CONFIGS["RF-1"])
    if kind == "rf2":
        return RandomForestRegressor(n_jobs=-1, random_state=SEED, **RF_CONFIGS["RF-2"])
    if kind == "rf3":
        return RandomForestRegressor(n_jobs=-1, random_state=SEED, **RF_CONFIGS["RF-3"])
    if kind == "hgb1":
        return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_leaf_nodes=63, min_samples_leaf=40,
                                             l2_regularization=1.0, random_state=SEED, early_stopping=False)
    if kind == "hgb2":
        return HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=127, min_samples_leaf=20,
                                             l2_regularization=1.0, random_state=SEED, early_stopping=False)
    if kind == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
    raise ValueError(kind)

CANDIDATES = [
    ("F0 RF-3 (calendar + store/dept only)", "F0", "rf3"),
    ("Ridge (alpha = 10)", "F1", "ridge"),
    ("HistGradientBoosting (400 trees, lr 0.06, 63 leaves)", "F1", "hgb1"),
    ("HistGradientBoosting (600 trees, lr 0.05, 127 leaves)", "F1", "hgb2"),
    ("Random Forest RF-1 (160 trees, depth 20, leaf 3, mtry 0.7)", "F1", "rf1"),
    ("Random Forest RF-2 (120 trees, depth 18, leaf 5, mtry 0.6)", "F1", "rf2"),
    ("Random Forest RF-3 (100 trees, depth 18, leaf 10, mtry 0.6)", "F1", "rf3"),
]
FEATSETS = {"F0": F0, "F1": F1, "F2": F2, "F1_NO_EXT": F1_NO_EXT, "F1_NO_MD": F1_NO_MD, "F2_NO_EXT": F2_NO_EXT, "F2_NO_MD": F2_NO_MD}

def eval_row(name, feature_set, y, p, holiday, val_wmae=None, selected=False, notes=""):
    return {"Model": name, "Feature set": feature_set, "Validation WMAE": (round(val_wmae, 1) if val_wmae is not None else np.nan),
            "Holdout MAE": round(mae(y, p), 1), "Holdout RMSE": round(rmse(y, p), 1), "Holdout WMAE": round(wmae(y, p, holiday), 1),
            "Holdout WAPE (%)": round(wape(y, p), 2), "Holdout R2": round(r2(y, p), 4), "Selected": "yes" if selected else "", "Notes": notes}

# --- validation phase: fit candidates on the first 104 weeks, score on the last 13 ---
import tempfile

MODEL_SIZE_LIMIT_MB = 40.0  # deployment constraint: the delivered model must stay small enough to commit/serve
val_y = val["Weekly_Sales"].values
val_hol = val["IsHoliday"].values.astype(bool)
val_rows = []
fitted_val = {}
t_start = time.time()
for name, fset, kind in CANDIDATES:
    t0 = time.time()
    model = make_model(kind)
    if fset == "F0":
        train_x = train_all[train_all["Date"] <= val_cut]
        model.fit(train_x[F0], train_x["Weekly_Sales"])
    else:
        model.fit(trn[FEATSETS[fset]], trn["Weekly_Sales"])
    p = model.predict(val[FEATSETS[fset]])
    # measure the compressed artifact size on disk (selection also has a deployment-size constraint)
    with tempfile.TemporaryDirectory() as td:
        tmp_model = Path(td) / "model.joblib"
        joblib.dump(model, tmp_model, compress=3)
        size_mb = tmp_model.stat().st_size / 1e6
    val_rows.append({"Model": name, "Feature set": fset, "Validation MAE": round(mae(val_y, p), 1),
                     "Validation RMSE": round(rmse(val_y, p), 1), "Validation WMAE": round(wmae(val_y, p, val_hol), 1),
                     "Validation WAPE (%)": round(wape(val_y, p), 2), "Artifact size (MB)": round(size_mb, 1),
                     "Fit time (s)": round(time.time() - t0, 1)})
    fitted_val[name] = p
    print(f"  {name:60s} val WMAE {wmae(val_y, p, val_hol):8.1f}  size {size_mb:5.1f} MB  ({time.time()-t0:.1f}s)")

val_df = pd.DataFrame(val_rows).sort_values("Validation WMAE")
save_table(val_df, "validation_model_comparison.csv")

# baselines on validation
val_base_last = wmae(val_y, val["lag_1"].values, val_hol)
val_base_snaive = wmae(val_y, val["lag_52"].values, val_hol)
H["forecast"]["val_baseline_last"] = round(val_base_last, 1)
H["forecast"]["val_baseline_snaive"] = round(val_base_snaive, 1)

# selection: lowest validation WMAE among F1 candidates that fit the deployment budget.
# F0 is a cold-start reference (not eligible); candidates above the size limit are reported but not selected.
f1_val = val_df[val_df["Feature set"] == "F1"].copy()
eligible = f1_val[f1_val["Artifact size (MB)"] <= MODEL_SIZE_LIMIT_MB].sort_values("Validation WMAE")
selected_name = eligible.iloc[0]["Model"]
selected_kind = dict((n, k) for n, _, k in CANDIDATES)[selected_name]
H["forecast"]["selected_model"] = selected_name
H["forecast"]["selected_kind"] = selected_kind
H["forecast"]["val_wmae_selected"] = round(float(eligible.iloc[0]["Validation WMAE"]), 1)
H["forecast"]["artifact_limit_mb"] = MODEL_SIZE_LIMIT_MB
H["forecast"]["size_mb_selected"] = round(float(eligible.iloc[0]["Artifact size (MB)"]), 1)
H["forecast"]["val_best_unconstrained"] = {"model": str(f1_val.sort_values("Validation WMAE").iloc[0]["Model"]),
                                           "wmae": round(float(f1_val["Validation WMAE"].min()), 1),
                                           "size_mb": round(float(f1_val.sort_values("Validation WMAE").iloc[0]["Artifact size (MB)"]), 1)}
print(f"\nSelected by validation WMAE within the {MODEL_SIZE_LIMIT_MB:.0f} MB artifact limit: {selected_name} "
      f"(WMAE ${eligible.iloc[0]['Validation WMAE']:,.1f}, {eligible.iloc[0]['Artifact size (MB)']} MB; "
      f"last value ${val_base_last:,.1f}; seasonal naive ${val_base_snaive:,.1f}); validation phase took {time.time()-t_start:.0f}s")
print("Unconstrained validation winner:", H["forecast"]["val_best_unconstrained"])
""")

code(r"""
# --- validation figure -------------------------------------------------------
order_v = val_df.sort_values("Validation WMAE", ascending=True)
fig, ax = plt.subplots(figsize=(10.8, 4.8))
colors_v = [TEAL if m == selected_name else "#9AA3AF" for m in order_v["Model"]]
ax.barh(order_v["Model"], order_v["Validation WMAE"], color=colors_v, height=0.62)
for i, v in enumerate(order_v["Validation WMAE"]):
    ax.text(v + 6, i, f"${v:,.0f}", va="center", fontsize=8.5, color="#374151")
ax.axvline(val_base_last, color=CORAL, ls="--", lw=1.4, label=f"Last value baseline (${val_base_last:,.0f})")
ax.axvline(val_base_snaive, color=AMBER, ls=":", lw=1.6, label=f"Seasonal naive (${val_base_snaive:,.0f})")
ax.set_xlim(0, order_v["Validation WMAE"].max() * 1.18)
ax.set_xlabel("Validation WMAE ($, holiday weeks weighted 5x)")
ax.set_title("Model selection on the 13-week validation window (2012-02-03 -> 2012-04-27): the three forests are nearly tied")
ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.13), ncol=2, fontsize=8.5, frameon=False)
ax.grid(axis="y", visible=False)
fig.tight_layout()
savefig(fig, "fig_24_model_validation.png")
print("saved fig_24_model_validation.png")
""")

md(r"""
**Validation result.** Random Forest beats both Ridge and HistGradientBoosting. The three Random Forest configurations are almost tied on validation WMAE ($1,541 / $1,542 / $1,544), a 0.2% spread. RF-1 (160 trees of depth 20) would win without a size limit, but it takes roughly 124 MB on disk, and RF-2 takes roughly 54 MB. I set a **40 MB limit** so that the model can sit in a GitHub repository, which warns above 50 MB and blocks files above 100 MB. The limit is my own choice and the brief does not require it.

**RF-3** (100 trees, depth 18, leaf 10) is about 30 MB when fitted on the validation window and 35 MB as the delivered model, refitted on the full training window to 27 Apr 2012. It gives up only $3.5 (0.2%) of validation WMAE. On the holdout RF-2 scores $1,240 against $1,244, so the limit costs almost nothing. Calendar-only F0 is far worse (~$2,340), so the series' own history is the strongest signal. The selected model is refitted on the full 117-week training window and scored on the 26-week holdout.
""")

code(r"""
# --- holdout: fit all candidates on full training window --------------------
ho_y = ho["Weekly_Sales"].values
ho_hol = ho["IsHoliday"].values.astype(bool)
last_val_wmae = wmae(ho_y, ho["lag_1"].values, ho_hol)
snaive_wmae = wmae(ho_y, ho["lag_52"].values, ho_hol)

holdout_rows = []
holdout_rows.append(eval_row("Last value baseline (lag_1)", "none", ho_y, ho["lag_1"].values, ho_hol, val_base_last, notes="Naive: repeat last observed week"))
holdout_rows.append(eval_row("Seasonal naive baseline (lag_52)", "none", ho_y, ho["lag_52"].values, ho_hol, val_base_snaive, notes="Naive: repeat same week last year"))
holdout_rows.append(eval_row("Training mean baseline", "none", ho_y, np.full(len(ho), tr["Weekly_Sales"].mean()), ho_hol, notes="Naive: training average"))

fitted_hold = {}
for name, fset, kind in CANDIDATES:
    t0 = time.time()
    model = make_model(kind)
    if fset == "F0":
        model.fit(train_all[F0], train_all["Weekly_Sales"])
    else:
        model.fit(tr[FEATSETS[fset]], tr["Weekly_Sales"])
    p = model.predict(ho[FEATSETS[fset]])
    fitted_hold[name] = model
    vw = float(val_df.loc[val_df["Model"] == name, "Validation WMAE"].iloc[0])
    holdout_rows.append(eval_row(name, fset, ho_y, p, ho_hol, vw, selected=(name == selected_name),
                                 notes="Selected model" if name == selected_name else ""))
    print(f"  {name:60s} holdout WMAE {wmae(ho_y, p, ho_hol):8.1f}  ({time.time()-t0:.1f}s)")

best_model = fitted_hold[selected_name]
pred_main = best_model.predict(ho[F1])
holdout_table = pd.DataFrame(holdout_rows)
size_map = val_df.set_index("Model")["Artifact size (MB)"].to_dict()
holdout_table["Artifact size (MB)"] = holdout_table["Model"].map(size_map)
holdout_table["WMAE vs last value"] = ((holdout_table["Holdout WMAE"] / last_val_wmae - 1) * 100).round(1).astype(str) + "%"
holdout_table = holdout_table.sort_values("Holdout WMAE").reset_index(drop=True)
save_table(holdout_table, "model_comparison.csv")
holdout_table.to_csv(MODELS / "model_comparison.csv", index=False)

main_metrics = {"MAE": round(mae(ho_y, pred_main), 1), "RMSE": round(rmse(ho_y, pred_main), 1), "WMAE": round(wmae(ho_y, pred_main, ho_hol), 1),
                "WAPE": round(wape(ho_y, pred_main), 2), "R2": round(r2(ho_y, pred_main), 4)}
base_last_metrics = {"MAE": round(mae(ho_y, ho["lag_1"].values), 1), "RMSE": round(rmse(ho_y, ho["lag_1"].values), 1),
                     "WMAE": round(last_val_wmae, 1), "WAPE": round(wape(ho_y, ho["lag_1"].values), 2), "R2": round(r2(ho_y, ho["lag_1"].values), 4)}
base_snaive_metrics = {"MAE": round(mae(ho_y, ho["lag_52"].values), 1), "RMSE": round(rmse(ho_y, ho["lag_52"].values), 1),
                       "WMAE": round(snaive_wmae, 1), "WAPE": round(wape(ho_y, ho["lag_52"].values), 2), "R2": round(r2(ho_y, ho["lag_52"].values), 4)}

H["forecast"].update({
    "main": main_metrics, "baseline_last": base_last_metrics, "baseline_snaive": base_snaive_metrics,
    "wmae_improvement_vs_last_pct": round((1 - main_metrics["WMAE"] / last_val_wmae) * 100, 1),
    "wmae_improvement_vs_snaive_pct": round((1 - main_metrics["WMAE"] / snaive_wmae) * 100, 1),
    "mae_improvement_vs_last_pct": round((1 - main_metrics["MAE"] / base_last_metrics["MAE"]) * 100, 1),
})
print()
print(holdout_table[["Model", "Validation WMAE", "Holdout MAE", "Holdout RMSE", "Holdout WMAE", "Holdout WAPE (%)", "Holdout R2", "WMAE vs last value"]].to_string(index=False))
print(f"\nMain model: MAE ${main_metrics['MAE']:,.0f} | RMSE ${main_metrics['RMSE']:,.0f} | WMAE ${main_metrics['WMAE']:,.0f} | WAPE {main_metrics['WAPE']}% | R2 {main_metrics['R2']}")
print(f"WMAE improvement vs last value: {H['forecast']['wmae_improvement_vs_last_pct']}%; vs seasonal naive: {H['forecast']['wmae_improvement_vs_snaive_pct']}%")
""")

code(r"""
# --- ablations: external factors, markdown, feature sets --------------------
ABLATIONS = [
    ("F1 origin-safe - main model", F1),
    ("F1 minus lagged external (CPI, unemployment, fuel, temperature)", F1_NO_EXT),
    ("F1 minus lagged markdown", F1_NO_MD),
    ("F2 full current-week external + markdown", F2),
    ("F2 minus current-week external", F2_NO_EXT),
    ("F2 minus current-week markdown", F2_NO_MD),
]
abl_rows = []
main_wmae = wmae(ho_y, pred_main, ho_hol)
for name, cols in ABLATIONS:
    t0 = time.time()
    if name == "F1 origin-safe - main model":
        p = pred_main
    else:
        m = make_model(selected_kind)
        m.fit(tr[cols], tr["Weekly_Sales"])
        p = m.predict(ho[cols])
    abl_rows.append({"Feature set": name, "Features": len(cols), "MAE": round(mae(ho_y, p), 1), "RMSE": round(rmse(ho_y, p), 1),
                     "WMAE": round(wmae(ho_y, p, ho_hol), 1), "WAPE (%)": round(wape(ho_y, p), 2),
                     "WMAE delta vs main": round(wmae(ho_y, p, ho_hol) - main_wmae, 1),
                     "WMAE delta (%)": round((wmae(ho_y, p, ho_hol) / main_wmae - 1) * 100, 2)})
    print(f"  {name:65s} WMAE {wmae(ho_y, p, ho_hol):8.1f}  (delta {abl_rows[-1]['WMAE delta vs main']:+.1f})")
ablation = pd.DataFrame(abl_rows)
save_table(ablation, "ablation.csv")
H["forecast"]["ablation"] = ablation.to_dict(orient="records")
""")

code(r"""
# --- anomaly handling: does cleaning help the forecast? ---------------------
HANDLING = [
    ("Raw target (main model)", tr, "Weekly_Sales"),
    ("Winsorized target (non-holiday outliers capped at median + 8*MAD)", tr, "Weekly_Sales_clean"),
    ("Exclude D2 anomaly rows from training", tr[tr["anomaly_flag"] == 0], "Weekly_Sales"),
]
handling_rows = []
for name, train_frame, target in HANDLING:
    t0 = time.time()
    if name.startswith("Raw"):
        p = pred_main
    else:
        m = make_model(selected_kind)
        m.fit(train_frame[F1], train_frame[target])
        p = m.predict(ho[F1])
    handling_rows.append({"Training target / rows": name, "Training rows": int(len(train_frame)), "MAE": round(mae(ho_y, p), 1),
                          "RMSE": round(rmse(ho_y, p), 1), "WMAE": round(wmae(ho_y, p, ho_hol), 1), "WAPE (%)": round(wape(ho_y, p), 2),
                          "WMAE delta vs raw": round(wmae(ho_y, p, ho_hol) - main_wmae, 1)})
    print(f"  {name:70s} WMAE {wmae(ho_y, p, ho_hol):8.1f}  ({time.time()-t0:.1f}s)")
handling = pd.DataFrame(handling_rows)
save_table(handling, "anomaly_handling_models.csv")
H["forecast"]["anomaly_handling"] = handling.to_dict(orient="records")
""")

md(r"""
### Interpreting the ablations

1. **History matters most.** F0 (calendar + store format, no lags) has validation WMAE $2,337 versus $1,544 for the selected lag model, a 51% penalty. Removing the lags hurts far more than removing any external variable.
2. **External macro variables add little at store–department–week level.** Removing lagged external features from F1 changes holdout WMAE by only +$4.4 (+0.35%). F2, which adds same-week external and markdown features, is +$6.3 (+0.51%) worse, and removing the same-week external features from F2 does not help (it is $1.1 worse again). Together with Section 6.4, this says that CPI, unemployment, fuel and temperature help to describe regions and seasons but are weak predictors of next week's store–department sales. The seasonal lags already carry most of that information.
3. **Promotion features add as little.** Removing lagged markdown improves holdout WMAE by $3.9, and same-week markdown in F2 makes it slightly worse. Endogeneity is the likely reason, since markdowns are concentrated in weeks that are already busy.

**Anomaly handling.** Winsorizing the target raises holdout WMAE by $11.1. Excluding the 1,564 D2-flagged rows changes it by −$3.5 (0.3%), which is within noise. The flags help people review the data, but removing rows automatically is risky when some of the "outliers" are real peak events. The main model therefore trains on the raw target.
""")

code(r"""
# --- multi-horizon direct forecasts (origin-safe) ----------------------------
def horizon_frame(h):
    work = df.copy()
    gg = work.groupby(["Store", "Dept"], sort=False)["Weekly_Sales"]
    fcols = list(BASE)
    for off in range(h, h + 4):
        col = f"h_lag_{off}"
        work[col] = gg.shift(off)
        fcols.append(col)
    for lag in [52, 53]:
        col = f"h_lag_{lag}"
        work[col] = gg.shift(lag)
        fcols.append(col)
    work["h_rm4"] = gg.transform(lambda x: x.shift(h).rolling(4).mean())
    work["h_rm13"] = gg.transform(lambda x: x.shift(h).rolling(13).mean())
    work["h_rmstd13"] = gg.transform(lambda x: x.shift(h).rolling(13).std())
    fcols += ["h_rm4", "h_rm13", "h_rmstd13"]
    for c in ["Temperature", "Fuel_Price", "CPI", "Unemployment", "total_markdown"]:
        col = f"h_{c}"
        work[col] = work.groupby(["Store", "Dept"], sort=False)[c].shift(h)
        fcols.append(col)
    req = [f"h_lag_{h}", "h_lag_52", "h_rm13"]
    return work.dropna(subset=req), fcols

h_rows = []
for h in [1, 2, 4]:
    work, fcols = horizon_frame(h)
    wtr = work[work["Date"] <= cutoff]
    who = work[work["Date"] > cutoff]
    t0 = time.time()
    m = make_model(selected_kind)
    m.fit(wtr[fcols], wtr["Weekly_Sales"])
    p = m.predict(who[fcols])
    yh = who["Weekly_Sales"].values
    hh = who["IsHoliday"].values.astype(bool)
    last_known = who[f"h_lag_{h}"].values
    seasonal = who["h_lag_52"].values
    h_rows.append({"Horizon (weeks)": h, "Model": "RF-3 origin-safe", "Rows": int(len(who)),
                   "MAE": round(mae(yh, p), 1), "RMSE": round(rmse(yh, p), 1), "WMAE": round(wmae(yh, p, hh), 1),
                   "Last-known WMAE": round(wmae(yh, last_known, hh), 1), "Seasonal-naive WMAE": round(wmae(yh, seasonal, hh), 1),
                   "Fit time (s)": round(time.time() - t0, 1)})
    print(f"  h={h}: WMAE ${h_rows[-1]['WMAE']:,.0f}  (last-known ${h_rows[-1]['Last-known WMAE']:,.0f}; seasonal naive ${h_rows[-1]['Seasonal-naive WMAE']:,.0f}; n={len(who):,})")
horizon = pd.DataFrame(h_rows)
save_table(horizon, "horizon_comparison.csv")
H["forecast"]["horizon"] = horizon.to_dict(orient="records")
""")

code(r"""
# --- chain-level time-series benchmarks --------------------------------------
chain_train = chain[chain.index <= cutoff]
chain_hold = chain[chain.index > cutoff]
exog = feat.groupby("Date")[["Fuel_Price", "CPI", "Unemployment", "Temperature"]].mean()

# Holt-Winters (additive trend + annual seasonality)
ets = ExponentialSmoothing(chain_train, trend="add", seasonal="add", seasonal_periods=52, initialization_method="estimated").fit()
ets_fc = ets.forecast(len(chain_hold))

# SARIMAX with and without external regressors
sar_ex = SARIMAX(chain_train, exog=exog.loc[chain_train.index], order=(1, 0, 1), seasonal_order=(1, 0, 0, 52),
                 enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
sar_ex_fc = pd.Series(sar_ex.forecast(len(chain_hold), exog=exog.loc[chain_hold.index]).values, index=chain_hold.index)
sar_no = SARIMAX(chain_train, order=(1, 0, 1), seasonal_order=(1, 0, 0, 52),
                 enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
sar_no_fc = pd.Series(sar_no.forecast(len(chain_hold)).values, index=chain_hold.index)

# RF aggregate from the main store-department forecasts
rf_chain = pd.Series(pred_main, index=ho.index).groupby(ho["Date"].values).sum()
rf_chain.index = pd.to_datetime(rf_chain.index)
snaive_chain = chain.shift(52).reindex(chain_hold.index)  # same week last year

def chain_metrics(name, series):
    y = chain_hold.values
    p = series.values
    return {"Model": name, "MAE": round(mae(y, p), 1), "RMSE": round(rmse(y, p), 1), "MAPE (%)": round(mape(y, p), 2),
            "Max abs error (%)": round(float(np.max(np.abs((p - y) / y)) * 100), 2),
            "Bias (%)": round(float(np.mean((p - y) / y) * 100), 2)}

chain_models = pd.DataFrame([
    chain_metrics("Seasonal naive (lag 52)", snaive_chain),
    chain_metrics("Holt-Winters ETS (additive trend + seasonal, period 52)", pd.Series(ets_fc.values, index=chain_hold.index)),
    chain_metrics("SARIMAX (1,0,1)(1,0,0,52), no external regressors", sar_no_fc),
    chain_metrics("SARIMAX (1,0,1)(1,0,0,52) + external regressors", sar_ex_fc),
    chain_metrics("Random Forest F1 aggregated from store-department forecasts", rf_chain),
])
save_table(chain_models, "chain_ts_models.csv")
H["forecast"]["chain_models"] = chain_models.to_dict(orient="records")
print(chain_models.to_string(index=False))
""")

md(r"""
**Chain-level time-series result.** At chain level every approach except plain SARIMAX is accurate: SARIMAX with external regressors 1.8% MAPE, Holt-Winters 2.0% and the Random Forest aggregate ~1.8%, against 2.5% for repeating the same week last year.

**These are not equal tasks.** Holt-Winters and SARIMAX forecast all 26 weeks from April 2012, the Random Forest sees last week's actual sales every week, and the SARIMAX regressors use the actual future CPI, fuel, unemployment and temperature. The comparison shows that chain sales are easy to forecast outside the peak. It does not show that one method wins.

Without external regressors SARIMAX scores ~7.9% MAPE. Adding fuel, CPI, unemployment and temperature brings it to ~1.8%, close to what Holt-Winters reaches with no external data. External variables help that SARIMAX specification, but an accurate chain forecast does not need them, because the seasonal structure does most of the work. At store–department level only the machine-learning models and the simple baselines were scored, and external factors add little there.
""")

code(r"""
# --- holdout predictions table & error analysis ------------------------------
ho_pred = ho[["Store", "Dept", "Date", "Weekly_Sales", "IsHoliday", "holiday_type", "anomaly_flag", "lag_1", "lag_52"]].copy()
ho_pred["prediction"] = pred_main
ho_pred["error"] = ho_pred["prediction"] - ho_pred["Weekly_Sales"]
ho_pred["abs_error"] = ho_pred["error"].abs()
ho_pred = ho_pred.merge(S[["Store", "segment"]].rename(columns={"segment": "store_segment"}), on="Store", how="left")
ho_pred = ho_pred.merge(Dv_out[["Dept", "segment"]].rename(columns={"segment": "dept_segment"}), on="Dept", how="left")

holdout_predictions = ho_pred[["Store", "Dept", "Date", "Weekly_Sales", "prediction", "abs_error", "IsHoliday", "holiday_type",
                                "anomaly_flag", "store_segment", "dept_segment"]].copy()
holdout_predictions["prediction"] = holdout_predictions["prediction"].round(2)
holdout_predictions["abs_error"] = holdout_predictions["abs_error"].round(2)
holdout_predictions.to_csv(MODELS / "holdout_predictions.csv", index=False)

# store-week and chain aggregation
store_week_ho = ho_pred.groupby(["Store", "Date"]).agg(actual=("Weekly_Sales", "sum"), prediction=("prediction", "sum"),
                                                       abs_error=("abs_error", "sum"), holiday=("IsHoliday", "first")).reset_index()
store_week_ho["ape_pct"] = np.abs(store_week_ho["prediction"] - store_week_ho["actual"]) / store_week_ho["actual"] * 100
store_week_ho.to_csv(RES / "store_week_forecast.csv", index=False)
store_week_wmae = wmae(store_week_ho["actual"], store_week_ho["prediction"], store_week_ho["holiday"].astype(bool))
store_week_mape = float(store_week_ho["ape_pct"].mean())

chain_ho = ho_pred.groupby("Date").agg(actual=("Weekly_Sales", "sum"), prediction=("prediction", "sum")).reset_index()
chain_ho["pct_error"] = (chain_ho["prediction"] / chain_ho["actual"] - 1) * 100
chain_ho.to_csv(RES / "forecast_chain_weekly.csv", index=False)
chain_mape = mape(chain_ho["actual"], chain_ho["prediction"])
chain_bias = float(np.mean((chain_ho["prediction"] / chain_ho["actual"] - 1) * 100))
chain_max_abs = float(np.max(np.abs(chain_ho["pct_error"])))

# error by month / store type / segment / department / holiday
ho_pred["month"] = ho_pred["Date"].dt.month
err_month = ho_pred.groupby("month").apply(lambda d: pd.Series({
    "Rows": len(d), "MAE": mae(d["Weekly_Sales"], d["prediction"]),
    "WMAE": wmae(d["Weekly_Sales"], d["prediction"], d["IsHoliday"].astype(bool)),
    "WAPE (%)": wape(d["Weekly_Sales"], d["prediction"])}), include_groups=False).reset_index()
err_month["month_name"] = err_month["month"].map(dict(zip(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])))
err_month = err_month[["month", "month_name", "Rows", "MAE", "WMAE", "WAPE (%)"]].round(1)
save_table(err_month, "forecast_errors_by_month.csv")

stype_ho = ho_pred.merge(stores[["Store", "Type"]], on="Store", how="left")
err_type = stype_ho.groupby("Type").apply(lambda d: pd.Series({
    "Rows": len(d), "Actual sales ($M)": d["Weekly_Sales"].sum() / 1e6, "MAE": mae(d["Weekly_Sales"], d["prediction"]),
    "WMAE": wmae(d["Weekly_Sales"], d["prediction"], d["IsHoliday"].astype(bool)),
    "WAPE (%)": wape(d["Weekly_Sales"], d["prediction"]),
    "Share of absolute error (%)": d["abs_error"].sum() / ho_pred["abs_error"].sum() * 100}), include_groups=False).reset_index().round(1)
save_table(err_type, "forecast_errors_by_store_type.csv")

err_seg = ho_pred.groupby("store_segment").apply(lambda d: pd.Series({
    "Rows": len(d), "Actual sales ($M)": d["Weekly_Sales"].sum() / 1e6, "Predicted sales ($M)": d["prediction"].sum() / 1e6,
    "Bias (%)": (d["prediction"].sum() / d["Weekly_Sales"].sum() - 1) * 100,
    "MAE": mae(d["Weekly_Sales"], d["prediction"]), "WMAE": wmae(d["Weekly_Sales"], d["prediction"], d["IsHoliday"].astype(bool)),
    "WAPE (%)": wape(d["Weekly_Sales"], d["prediction"])}), include_groups=False).reset_index().round(1)
save_table(err_seg, "forecast_errors_by_segment.csv")

err_dept = ho_pred.groupby("Dept").apply(lambda d: pd.Series({
    "Rows": len(d), "Actual sales ($M)": d["Weekly_Sales"].sum() / 1e6, "MAE": mae(d["Weekly_Sales"], d["prediction"]),
    "WMAE": wmae(d["Weekly_Sales"], d["prediction"], d["IsHoliday"].astype(bool)),
    "WAPE (%)": wape(d["Weekly_Sales"], d["prediction"]),
    "Share of absolute error (%)": d["abs_error"].sum() / ho_pred["abs_error"].sum() * 100}), include_groups=False).reset_index()
err_dept["dept_segment"] = err_dept["Dept"].map(dept_seg_map)
err_dept = err_dept.sort_values("Share of absolute error (%)", ascending=False).round(1)
save_table(err_dept.head(20), "forecast_errors_by_dept.csv")

holiday_mask = ho_pred["IsHoliday"].astype(bool)
err_holiday = pd.DataFrame([
    {"Group": "Holiday weeks (Labor Day 2012)", "Rows": int(holiday_mask.sum()), "MAE": round(mae(ho_y[holiday_mask], pred_main[holiday_mask]), 1),
     "WMAE": round(wmae(ho_y[holiday_mask], pred_main[holiday_mask], np.ones(int(holiday_mask.sum()), dtype=bool)), 1),
     "WAPE (%)": round(wape(ho_y[holiday_mask], pred_main[holiday_mask]), 2)},
    {"Group": "Non-holiday weeks", "Rows": int((~holiday_mask).sum()), "MAE": round(mae(ho_y[~holiday_mask], pred_main[~holiday_mask]), 1),
     "WMAE": round(wmae(ho_y[~holiday_mask], pred_main[~holiday_mask], np.zeros(int((~holiday_mask).sum()), dtype=bool)), 1),
     "WAPE (%)": round(wape(ho_y[~holiday_mask], pred_main[~holiday_mask]), 2)},
])
save_table(err_holiday, "forecast_errors_holiday.csv")

worst = ho_pred.nlargest(10, "abs_error")[["Store", "Dept", "Date", "Weekly_Sales", "prediction", "abs_error", "IsHoliday", "holiday_type"]].copy()
worst["Date"] = worst["Date"].dt.date.astype(str)
save_table(worst.round(1), "forecast_worst_rows.csv")

H["forecast"].update({
    "store_week_wmae": round(store_week_wmae, 1), "store_week_mape": round(store_week_mape, 2),
    "chain_mape": round(chain_mape, 2), "chain_bias_pct": round(chain_bias, 2), "chain_max_abs_pct": round(chain_max_abs, 2),
    "top10_error_share": round(float(err_dept.head(10)["Share of absolute error (%)"].sum()), 1),
    "holiday_rows": int(holiday_mask.sum()),
    "holiday_wmae": round(wmae(ho_y[holiday_mask], pred_main[holiday_mask], np.ones(int(holiday_mask.sum()), dtype=bool)), 1),
    "nonholiday_wmae": round(wmae(ho_y[~holiday_mask], pred_main[~holiday_mask], np.zeros(int((~holiday_mask).sum()), dtype=bool)), 1),
    "median_abs_error": round(float(np.median(np.abs(ho_y - pred_main))), 1),
    "top_error_depts": [{"dept": int(r["Dept"]), "share_pct": round(float(r["Share of absolute error (%)"]), 1), "wmae": round(float(r["WMAE"]), 0)} for _, r in err_dept.head(6).iterrows()],
    "worst_rows": worst.head(3).to_dict(orient="records"),
    "error_by_type": err_type.set_index("Type")[["WMAE", "WAPE (%)", "Share of absolute error (%)"]].to_dict(orient="index"),
    "error_by_segment": err_seg.set_index("store_segment")[["Bias (%)", "WAPE (%)"]].to_dict(orient="index"),
})
print(f"Store-week aggregate: WMAE ${store_week_wmae:,.0f}, MAPE {store_week_mape:.2f}%")
print(f"Chain aggregate: MAPE {chain_mape:.2f}% | bias {chain_bias:+.2f}% | max abs weekly error {chain_max_abs:.2f}%")
print(f"Holiday week (Labor Day): WMAE ${H['forecast']['holiday_wmae']:,.0f} vs non-holiday ${H['forecast']['nonholiday_wmae']:,.0f}")
print("\nWMAE by store type:")
print(err_type.to_string(index=False))
print("\nForecast bias by store segment:")
print(err_seg[["store_segment", "Actual sales ($M)", "Predicted sales ($M)", "Bias (%)", "WAPE (%)"]].to_string(index=False))
print("\nTop error departments (share of total absolute error):")
print(err_dept.head(8)[["Dept", "dept_segment", "Actual sales ($M)", "WMAE", "Share of absolute error (%)"]].to_string(index=False))
""")

code(r"""
# --- permutation feature importance ------------------------------------------
sample = ho.sample(5000, random_state=SEED)
t0 = time.time()
pi = permutation_importance(best_model, sample[F1], sample["Weekly_Sales"], n_repeats=3, random_state=SEED,
                            scoring="neg_mean_absolute_error", n_jobs=-1)
imp = pd.DataFrame({"Feature": F1, "Importance (delta MAE $)": pi.importances_mean, "SD": pi.importances_std}).sort_values("Importance (delta MAE $)", ascending=False)
imp["Importance (delta MAE $)"] = imp["Importance (delta MAE $)"].round(1)
imp["SD"] = imp["SD"].round(1)
save_table(imp, "feature_importance.csv")
imp.to_csv(MODELS / "feature_importance.csv", index=False)
print(f"Permutation importance computed in {time.time()-t0:.1f}s; top 10:")
print(imp.head(10).to_string(index=False))

fig, ax = plt.subplots(figsize=(10.2, 5.6))
topimp = imp.head(15).iloc[::-1]
ax.barh(topimp["Feature"], topimp["Importance (delta MAE $)"], xerr=topimp["SD"], color=TEAL, height=0.64,
        error_kw={"ecolor": SLATE, "lw": 1.0, "capsize": 2})
ax.set_title("Permutation importance on 5,000 holdout rows: last week and last year dominate")
ax.set_xlabel("Increase in MAE when the feature is shuffled ($)")
ax.grid(axis="y", visible=False)
fig.tight_layout()
savefig(fig, "fig_28_feature_importance.png")

H["forecast"]["importance_top"] = [{"feature": r["Feature"], "delta_mae": round(float(r["Importance (delta MAE $)"]), 1)} for _, r in imp.head(8).iterrows()]
""")

code(r"""
# --- forecast figures: chain, examples, weekly errors, horizon, comparison ---
# 1) chain actual vs forecasts
fig, ax = plt.subplots(figsize=(13, 5.2))
ax.plot(chain.index, chain.values / 1e6, color=NAVY, lw=2.0, label="Actual chain sales")
ax.axvline(cutoff, color=SLATE, ls="--", lw=1.2)
ax.text(cutoff, 70, " train | holdout", fontsize=8.5, color=SLATE)
ax.plot(rf_chain.index, rf_chain.values / 1e6, color=TEAL, lw=2.2, label=f"RF store-dept aggregate (MAPE {H['forecast']['chain_mape']:.2f}%)")
ax.plot(chain_hold.index, ets_fc.values / 1e6, color=CORAL, lw=1.8, ls="-.", label="Holt-Winters ETS (MAPE 2.0%)")
ax.plot(chain_hold.index, sar_ex_fc.values / 1e6, color="#4C6FFF", lw=1.8, ls=":", label="SARIMAX + external regressors (MAPE 1.8%)")
ax.plot(chain_hold.index, snaive_chain.values / 1e6, color=AMBER, lw=1.3, ls="--", label="Same week last year (MAPE 2.5%)")
ax.set_title("Chain-level weekly forecast vs actuals, 26-week holdout (2012-05-04 -> 2012-10-26)")
ax.set_ylabel("Weekly chain sales ($ millions)")
ax.set_ylim(30, 84)
ax.legend(fontsize=8.2, loc="lower left", ncol=2)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
fig.tight_layout()
savefig(fig, "fig_25_chain_forecast.png")

# 2) example store-department series
candidates_ex = []
series_totals = ho_pred.groupby(["Store", "Dept"])["Weekly_Sales"].sum().sort_values(ascending=False)
candidates_ex.append(("Largest series", series_totals.index[0]))
holiday_store = int(S.loc[S["segment"] == "Holiday-dependent value stores", "Store"].iloc[0])
cand = ho_pred[ho_pred["Store"] == holiday_store].groupby("Dept")["Weekly_Sales"].sum().sort_values(ascending=False)
candidates_ex.append((f"Holiday-dependent store {holiday_store}", (holiday_store, int(cand.index[0]))))
small_store = int(S.loc[S["segment"] == "Small efficient everyday stores", "Store"].iloc[0])
cand2 = ho_pred[ho_pred["Store"] == small_store].groupby("Dept")["Weekly_Sales"].sum().sort_values(ascending=False)
candidates_ex.append((f"Small efficient store {small_store}", (small_store, int(cand2.index[0]))))

fig, axes = plt.subplots(3, 1, figsize=(12.5, 9.6), sharex=False)
for ax, (label, (store, dept)) in zip(axes, candidates_ex):
    hist = df[(df["Store"] == store) & (df["Dept"] == dept)].sort_values("Date")
    hist_train = hist[hist["Date"] <= cutoff].tail(16)
    hist_hold = hist[hist["Date"] > cutoff]
    pr = ho_pred[(ho_pred["Store"] == store) & (ho_pred["Dept"] == dept)].sort_values("Date")
    ax.plot(hist_train["Date"], hist_train["Weekly_Sales"] / 1000, color=NAVY, lw=1.6, label="Actual (train tail)")
    ax.plot(hist_hold["Date"], hist_hold["Weekly_Sales"] / 1000, color=NAVY, lw=1.8, marker="o", ms=3.5, label="Actual (holdout)")
    ax.plot(pr["Date"], pr["prediction"] / 1000, color=CORAL, lw=1.8, ls="--", marker="s", ms=3, label="Forecast")
    ax.axvline(cutoff, color=SLATE, ls=":", lw=1.1)
    ax.set_title(f"{label}: Store {int(store)} - Dept {int(dept)} ({S.loc[store, 'segment']})")
    ax.set_ylabel("Weekly sales ($k)")
    ax.legend(fontsize=7.8, loc="upper left", ncol=3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
fig.suptitle("Forecast examples: the model tracks level and trend; it lags sharp turns", fontsize=13, fontweight="bold", color=NAVY, y=1.0)
fig.tight_layout()
savefig(fig, "fig_26_forecast_examples.png")

# 3) weekly errors
fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.3))
ax = axes[0]
colors_c = [CORAL if v > 0 else TEAL for v in chain_ho["pct_error"]]
ax.bar(chain_ho["Date"], chain_ho["pct_error"], color=colors_c, width=5.0)
ax.axhline(0, color=NAVY, lw=1)
ax.set_title(f"A. Chain forecast error by week (mean absolute error {H['forecast']['chain_mape']:.2f}%)")
ax.set_ylabel("Prediction vs actual (%)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.FR, interval=2))
ax.tick_params(axis="x", rotation=45, labelsize=8)

ax = axes[1]
sw_weekly = store_week_ho.groupby("Date").apply(lambda d: wmae(d["actual"], d["prediction"], d["holiday"].astype(bool)), include_groups=False)
colors_w = [CORAL if d in holiday_dates else TEAL for d in sw_weekly.index]
ax.bar(sw_weekly.index, sw_weekly.values, color=colors_w, width=5.0)
ax.set_title("B. Store-week WMAE by week (red = holiday week)")
ax.set_ylabel("Store-week WMAE ($)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.FR, interval=2))
ax.tick_params(axis="x", rotation=45, labelsize=8)
fig.suptitle("Where the forecast misses: errors are stable week to week, with a mild peak at Labor Day", fontsize=12.8, fontweight="bold", color=NAVY, y=1.03)
fig.tight_layout()
savefig(fig, "fig_27_forecast_error_by_week.png")

# 4) horizon
fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4))
ax = axes[0]
x = np.arange(len(horizon))
w = 0.26
ax.bar(x - w, horizon["WMAE"], width=w, color=TEAL, label="RF-3 origin-safe")
ax.bar(x, horizon["Last-known WMAE"], width=w, color="#9AA3AF", label="Last-known value")
ax.bar(x + w, horizon["Seasonal-naive WMAE"], width=w, color=AMBER, label="Seasonal naive (lag 52)")
for i, v in enumerate(horizon["WMAE"]):
    ax.text(i - w, v + 18, f"${v:,.0f}", ha="center", fontsize=8, color="#374151")
ax.set_xticks(x)
ax.set_xticklabels([f"{int(h)}-week horizon" for h in horizon["Horizon (weeks)"]])
ax.set_ylabel("WMAE ($)")
ax.set_title("A. Forecast error grows with horizon, but beats naive benchmarks at every horizon")
ax.legend(fontsize=8, loc="upper left")

ax = axes[1]
ax.plot(horizon["Horizon (weeks)"], horizon["WMAE"], marker="o", color=TEAL, lw=2.2, label="RF-3 WMAE")
ax.plot(horizon["Horizon (weeks)"], horizon["Last-known WMAE"], marker="s", color="#9AA3AF", lw=1.8, label="Last-known WMAE")
ax.plot(horizon["Horizon (weeks)"], horizon["Seasonal-naive WMAE"], marker="^", color=AMBER, lw=1.8, label="Seasonal-naive WMAE")
for _, r in horizon.iterrows():
    ax.annotate(f"+{(r['WMAE']/horizon['WMAE'].iloc[0]-1)*100:.1f}%", (r["Horizon (weeks)"], r["WMAE"]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color=NAVY)
ax.set_xticks([1, 2, 4])
ax.set_xlabel("Direct forecast horizon (weeks)")
ax.set_ylabel("WMAE ($)")
ax.set_title("B. Horizon decay relative to 1-week-ahead")
ax.legend(fontsize=8)
fig.suptitle("Direct multi-horizon forecasts: WMAE rises 6.2% at 2 weeks and 11.6% at 4 weeks", fontsize=12.8, fontweight="bold", color=NAVY, y=1.03)
fig.tight_layout()
savefig(fig, "fig_29_horizon_decay.png")

# 5) model comparison bar
fig, ax = plt.subplots(figsize=(11.4, 7.2))
comp = pd.concat([
    holdout_table[["Model", "Holdout WMAE"]].assign(Group="Baseline / candidate"),
    ablation[["Feature set", "WMAE"]].rename(columns={"Feature set": "Model", "WMAE": "Holdout WMAE"}).assign(Group="Feature ablation"),
    handling[["Training target / rows", "WMAE"]].rename(columns={"Training target / rows": "Model", "WMAE": "Holdout WMAE"}).assign(Group="Anomaly handling"),
], ignore_index=True).sort_values("Holdout WMAE", ascending=True)
group_colors = {"Baseline / candidate": "#9AA3AF", "Feature ablation": AMBER, "Anomaly handling": CORAL}
bar_colors = []
for m in comp["Model"]:
    if m == selected_name:
        bar_colors.append(TEAL)
    elif m == "Last value baseline (lag_1)":
        bar_colors.append(NAVY)
    else:
        bar_colors.append(group_colors[comp.loc[comp["Model"] == m, "Group"].iloc[0]])
ax.barh(comp["Model"], comp["Holdout WMAE"], color=bar_colors, height=0.62)
for i, v in enumerate(comp["Holdout WMAE"]):
    ax.text(v + 8, i, f"${v:,.0f}", va="center", fontsize=7.8, color="#374151")
ax.axvline(last_val_wmae, color=NAVY, ls="--", lw=1.3, label=f"Last value (${last_val_wmae:,.0f})")
ax.axvline(main_wmae, color=TEAL, ls=":", lw=1.6, label=f"Selected RF-3 (${main_wmae:,.0f})")
ax.set_xlim(0, comp["Holdout WMAE"].max() * 1.16)
ax.set_xlabel("Holdout WMAE ($, 26 weeks, holiday weeks weighted 5x)")
ax.set_title("Holdout comparison: selected Random Forest, baselines, ablations and anomaly-handling variants")
ax.legend(loc="lower right", fontsize=8.5)
ax.grid(axis="y", visible=False)
fig.tight_layout()
savefig(fig, "fig_30_model_comparison.png")

# 6) error breakdown
fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))
ax = axes[0]
order_t = ["A", "B", "C"]
vals_t = [H["forecast"]["error_by_type"][t]["WMAE"] for t in order_t]
bars = ax.bar([f"Type {t}" for t in order_t], vals_t, color=[TEAL, "#4C6FFF", AMBER], width=0.55)
for b, v in zip(bars, vals_t):
    ax.text(b.get_x() + b.get_width() / 2, v + 25, f"${v:,.0f}", ha="center", fontsize=8.5, color="#374151")
ax.set_title("A. WMAE by store format (larger stores carry larger dollar errors)")
ax.set_ylabel("WMAE ($)")

ax = axes[1]
topd = err_dept.head(10).iloc[::-1]
ax.barh([f"Dept {int(d)}" for d in topd["Dept"]], topd["Share of absolute error (%)"], color=TEAL, height=0.64)
for i, v in enumerate(topd["Share of absolute error (%)"]):
    ax.text(v + 0.12, i, f"{v:.1f}%", va="center", fontsize=8, color="#374151")
ax.set_title("B. Departments contributing most to total absolute error")
ax.set_xlabel("% of total absolute error")
ax.set_xlim(0, topd["Share of absolute error (%)"].max() * 1.28)
ax.grid(axis="y", visible=False)
fig.suptitle(f"Error breakdown: dollar errors scale with store size; the top 10 departments drive ~{H['forecast']['top10_error_share']:.0f}% of total absolute error", fontsize=12.8, fontweight="bold", color=NAVY, y=1.03)
fig.tight_layout()
savefig(fig, "fig_31_error_breakdown.png")
print("saved forecast figures")
""")

md(r"""
### Forecast results in context

| Metric | Result |
|---|---|
| Selected model | Random Forest RF-3 on origin-safe F1 (100 trees, depth 18, leaf 10, mtry 0.6). 24 features. 35 MB delivered artifact (30 MB on the validation window) |
| Validation WMAE (13 weeks) | $1,544 vs $1,541 (RF-1), $1,542 (RF-2), $1,718 (best HGB), $1,847 (Ridge), $2,337 (F0) |
| Holdout WMAE (26 weeks, 75,472 rows) | $1,244 vs $1,652 last value (−24.7%) and $1,781 seasonal naive (−30.2%) |
| Holdout MAE / RMSE / WAPE / R² | $1,223 / $2,558 / 7.57% / 0.9866 |
| Store-week aggregate | WMAE $33,996. MAPE 3.31% |
| Chain aggregate | MAPE 1.82%, bias +0.13%, worst week 5.94% (range −5.9% to +4.4%) |
| Holiday week (Labor Day) | WMAE $1,377 vs $1,217 non-holiday. WAPE 8.3% vs 7.6% |
| Direct horizon decay | 2 weeks +6.2% WMAE. 4 weeks +11.6% WMAE (vs 1 week) |
| Chain time-series benchmarks | SARIMAX+exog 1.81%. Holt-Winters 2.01%. RF aggregate 1.82%. Same week last year 2.50% MAPE (different information sets, see above) |
| External-factor value | Removing lagged external: +$4.4 (+0.35%). Adding current-week external + markdown: +$6.3 (+0.51%) |
| Anomaly handling | Winsorized target +$11.1. Excluding D2 anomalies −$3.5 (−0.3%) |

**Why the model works.** Permutation importance shows that `lag_1` (last week, ΔMAE ≈ $8,132) and `lag_52` (same week last year, ≈ $5,684) dominate by a wide margin, followed by the 4-week rolling mean ($590), `lag_53` ($104) and the 13-week rolling mean ($100). The trees use calendar features (`week`, `month`, holiday flags) for seasonal turns, but these add little beyond the 52-week lag, and markdown and external features contribute only a few dollars of MAE. A good forecast here mostly needs the right level and the right yearly shape.

**Where it fails.** The departments with the highest volume have the largest errors: 38 (7.0% of total absolute error), 72 (5.3%), 92 (4.7%), 95 (4.7%) and 11 (3.4%). The top 10 account for 39.5% of total absolute error. Large stores also have larger errors (Type A WMAE $1,490 vs Type C $583), because dollar errors scale with sales. Forecast bias by store segment is small (flagship +0.6%, holiday −0.2%, mainstream −0.4%, small +0.2%), so no segment is systematically over- or under-forecast.

Turning points are the main weakness. The worst single miss is Store 13, Dept 3 on Labor Day 2012, with actual sales of $114,231 and a forecast of $42,505, a gap of $71.7k. The model averages past values, so it smooths abrupt changes and reacts late to a sudden shift in level (see the example series). Across the 26 holdout weeks the worst chain error is 5.9%, with a small rise around Labor Day. The holdout has no Thanksgiving or pre-Christmas weeks, so none of these numbers describe the peak. Section 6.6 tests that season separately, and the result is poor.
""")

# =============================================================================
# SECTION 11 - STRATEGY
# =============================================================================
md(r"""
### Peak-season backtest, November and December 2011 (Section 6.6)

The holdout above ends in October, so it cannot say how the model behaves in the busiest weeks. The only peak season with a full prior year in this data is November–December 2011. This experiment is separate. It trains the same configuration (RF-3, feature set F1, nothing re-tuned) on data up to 28 October 2011 and scores the nine weeks to 30 December 2011.

How the test is set up:

- one week ahead, with lags updated weekly, exactly as in the main holdout; and four weeks ahead with the same direct method as above;
- compared with last week, the same week last year, and last year adjusted by recent chain growth;
- one variant that adds the 2010 rows without a 52-week history, because the main training rows (February to October 2011) contain no Thanksgiving or Christmas target;
- every result is reported, whichever method wins.
""")

code(r"""
# --- peak-season backtest: train to 2011-10-28, score Nov-Dec 2011 -----------
# A separate experiment. It does not change the selected model or any result above.
PK_CUT = pd.Timestamp("2011-10-28")
PK_END = pd.Timestamp("2011-12-30")
PK_WEEKS = {"2011-11-25": "Thanksgiving", "2011-12-23": "Pre-Christmas peak", "2011-12-30": "Post-Christmas (flagged)"}

need = ["lag_1", "lag_52", "roll_mean_13"]
pk_tr = df[df["Date"] <= PK_CUT].dropna(subset=need)                       # Feb-Oct 2011 targets: no peak week in training
pk_tr_all = df[df["Date"] <= PK_CUT]                                       # Feb 2010 on: includes the 2010 peak, lag_52 often missing
pk_te = df[(df["Date"] > PK_CUT) & (df["Date"] <= PK_END)].dropna(subset=need).copy()

# chain growth known one week ahead: last four weeks against the same four weeks a year earlier
_yoy = chain.rolling(4).sum() / chain.shift(52).rolling(4).sum()
pk_te["growth"] = pk_te["Date"].map(_yoy.shift(1))

pk_preds = {
    "Last value (lag 1)": pk_te["lag_1"].values,
    "Same week last year (lag 52)": pk_te["lag_52"].values,
    "Same week last year x recent chain growth": (pk_te["lag_52"] * pk_te["growth"]).values,
}
m_pk = make_model("rf3").fit(pk_tr[F1], pk_tr["Weekly_Sales"])
pk_preds["Selected model (RF-3, F1), trained to Oct 2011"] = m_pk.predict(pk_te[F1])
m_pk_all = make_model("rf3").fit(pk_tr_all[F1], pk_tr_all["Weekly_Sales"])
pk_preds["RF-3, F1, training rows without 52-week history added"] = m_pk_all.predict(pk_te[F1])

def pk_score(name, frame, p, horizon):
    y = frame["Weekly_Sales"].values
    hol = frame["IsHoliday"].values.astype(bool)
    ch = pd.DataFrame({"d": frame["Date"].values, "y": y, "p": p}).groupby("d").sum()
    pe = (ch["p"] / ch["y"] - 1) * 100
    return {"Horizon (weeks)": horizon, "Method": name, "Rows": len(y), "MAE": round(mae(y, p), 1), "WMAE": round(wmae(y, p, hol), 1),
            "WAPE (%)": round(wape(y, p), 2), "Chain MAPE (%)": round(float(pe.abs().mean()), 2),
            "Chain bias (%)": round(float(pe.mean()), 2), "Worst chain week (%)": round(float(pe.loc[pe.abs().idxmax()]), 2)}

pk_rows = [pk_score(n, pk_te, p, 1) for n, p in pk_preds.items()]

# the same test four weeks ahead, which is closer to when peak stock is ordered
w4, f4 = horizon_frame(4)
w4_tr = w4[w4["Date"] <= PK_CUT]
w4_te = w4[(w4["Date"] > PK_CUT) & (w4["Date"] <= PK_END)]
m_pk4 = make_model("rf3").fit(w4_tr[f4], w4_tr["Weekly_Sales"])
p4 = m_pk4.predict(w4_te[f4])
pk_rows += [pk_score("Last known value (lag 4)", w4_te, w4_te["h_lag_4"].values, 4),
            pk_score("Same week last year (lag 52)", w4_te, w4_te["h_lag_52"].values, 4),
            pk_score("Selected model (RF-3), trained to Oct 2011", w4_te, p4, 4)]
peak_bt = pd.DataFrame(pk_rows)
save_table(peak_bt, "peak_backtest.csv")

# week by week, chain level and row level
pk_main = pk_preds["Selected model (RF-3, F1), trained to Oct 2011"]
wk = pk_te[["Date", "Weekly_Sales", "lag_1", "lag_52"]].assign(model=pk_main)
wk["ae_model"] = (wk["model"] - wk["Weekly_Sales"]).abs()
wk["ae_ly"] = (wk["lag_52"] - wk["Weekly_Sales"]).abs()
peak_wk = wk.groupby("Date").agg(actual=("Weekly_Sales", "sum"), model=("model", "sum"), last_year=("lag_52", "sum"), last_week=("lag_1", "sum"),
                                 ae_model=("ae_model", "sum"), ae_ly=("ae_ly", "sum")).reset_index()
peak_wk["model_error_pct"] = (peak_wk["model"] / peak_wk["actual"] - 1) * 100
peak_wk["last_year_error_pct"] = (peak_wk["last_year"] / peak_wk["actual"] - 1) * 100
peak_wk["model_wape_pct"] = peak_wk["ae_model"] / peak_wk["actual"] * 100
peak_wk["last_year_wape_pct"] = peak_wk["ae_ly"] / peak_wk["actual"] * 100
peak_wk["week_type"] = peak_wk["Date"].dt.date.astype(str).map(PK_WEEKS).fillna("")
peak_wk = peak_wk.drop(columns=["ae_model", "ae_ly"]).round(2)
save_table(peak_wk, "peak_backtest_weekly.csv")

# by department segment
pk_seg = pk_te.assign(p=pk_main)
pk_seg["segment"] = pk_seg["Dept"].map(dept_seg_map).fillna("Not segmented")
peak_seg = pk_seg.groupby("segment").apply(lambda d: pd.Series({
    "Rows": len(d), "Actual sales ($M)": d["Weekly_Sales"].sum() / 1e6, "Model bias (%)": (d["p"].sum() / d["Weekly_Sales"].sum() - 1) * 100,
    "Model WAPE (%)": wape(d["Weekly_Sales"], d["p"]), "Last-year WAPE (%)": wape(d["Weekly_Sales"], d["lag_52"])}), include_groups=False).reset_index().round(1)
save_table(peak_seg, "peak_backtest_by_dept_segment.csv")

H["peak_backtest"] = {"cutoff": str(PK_CUT.date()), "start": str(pk_te["Date"].min().date()), "end": str(pk_te["Date"].max().date()),
                      "train_rows": int(len(pk_tr)), "train_rows_all": int(len(pk_tr_all)), "test_rows": int(len(pk_te)),
                      "test_rows_dropped_no_history": int(((df["Date"] > PK_CUT) & (df["Date"] <= PK_END)).sum() - len(pk_te)),
                      "scores": peak_bt.to_dict(orient="records"), "weekly": peak_wk.assign(Date=peak_wk["Date"].astype(str)).to_dict(orient="records")}
print(f"Training rows {len(pk_tr):,} ({pk_tr['Date'].min().date()} to {pk_tr['Date'].max().date()}); scored rows {len(pk_te):,} over {pk_te['Date'].nunique()} weeks")
print(peak_bt.to_string(index=False)); print(); print(peak_wk.to_string(index=False)); print(); print(peak_seg.to_string(index=False))
""")

code(r"""
# --- peak-season backtest figure -----------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8), gridspec_kw={"width_ratios": [1.45, 1]})
ax = axes[0]
xl = [d.strftime("%d %b") for d in peak_wk["Date"]]
ax.plot(xl, peak_wk["actual"] / 1e6, color=NAVY, lw=2.6, marker="o", label="Actual")
ax.plot(xl, peak_wk["model"] / 1e6, color=CORAL, lw=2.0, marker="s", label="Selected model, one week ahead")
ax.plot(xl, peak_wk["last_year"] / 1e6, color=TEAL, lw=2.0, ls="--", marker="^", label="Same week last year")
for i, r in peak_wk.iterrows():
    if r["week_type"]:
        ax.annotate(f"{r['model_error_pct']:+.0f}%", (i, r["model"] / 1e6), textcoords="offset points", xytext=(0, 9 if r["model_error_pct"] > 0 else -17), ha="center", fontsize=9.5, color=CORAL, fontweight="bold")
ax.set_ylabel("Weekly chain sales ($ millions)")
ax.set_ylim(38, 86)
ax.set_title("A. Nov-Dec 2011, model trained to 28 Oct 2011")
ax.legend(fontsize=9, loc="upper left")
ax = axes[1]
one = peak_bt[peak_bt["Horizon (weeks)"] == 1].set_index("Method")["WMAE"]
four = peak_bt[peak_bt["Horizon (weeks)"] == 4].set_index("Method")["WMAE"]
bars = [("Same week last year", one["Same week last year (lag 52)"], TEAL), ("Model, 4 weeks ahead", four["Selected model (RF-3), trained to Oct 2011"], "#F4A58F"),
        ("Model + 2010 rows", one["RF-3, F1, training rows without 52-week history added"], "#F4A58F"),
        ("Selected model, 1 week ahead", one["Selected model (RF-3, F1), trained to Oct 2011"], CORAL), ("Last value", one["Last value (lag 1)"], SLATE)]
ax.barh([b[0] for b in bars][::-1], [b[1] for b in bars][::-1], color=[b[2] for b in bars][::-1], height=0.62)
for i, b in enumerate(bars[::-1]):
    ax.text(b[1] + 80, i, f"${b[1]:,.0f}", va="center", fontsize=9.5)
ax.set_xlim(0, one.max() * 1.18)
ax.set_xlabel("WMAE ($, lower is better)")
ax.set_title("B. Peak-season error by method")
ax.grid(axis="y", visible=False)
fig.suptitle("Peak-season backtest: repeating last year beats the model in November and December", fontsize=13, fontweight="bold", color=NAVY, y=1.03)
fig.tight_layout()
savefig(fig, "fig_32_peak_backtest.png")
print("saved fig_32_peak_backtest.png")
""")

md(r"""
**Result: the model loses to last year's sales in the peak.**

| One week ahead, 26,046 rows | WMAE | WAPE | Chain bias | Worst chain week |
|---|---:|---:|---:|---:|
| Same week last year | $2,692 | 13.6% | −3.1% | −11.6% |
| Same week last year x recent growth | $2,773 | 13.7% | −0.6% | −13.9% |
| RF-3 with 2010 rows added | $3,734 | 14.2% | −1.1% | −11.7% |
| **Selected model (RF-3)** | $3,972 | 15.2% | −2.3% | −24.0% |
| Last value | $7,027 | 26.0% | +3.3% | +67.1% |

- **Thanksgiving week:** the model forecast $50.5M and the chain sold $66.5M, a 24% miss. Last year's week was within 2.3%.
- **Pre-Christmas week:** 13.7% too low. Week after Christmas: 23.1% too high, because last week's sales pull the forecast up.
- **In the ordinary weeks around the peak the model is better.** It has the lower WAPE in five of the nine weeks (4, 11 and 18 November, 9 and 16 December).
- **Four weeks ahead** the model scores $3,480, still behind last year's $2,692.

**Why it fails.** A forest averages past outcomes. Its training targets here contain no holiday peak, and it leans on `lag_1`, which is the wrong guide in a week when sales jump by 40%. Adding the 2010 rows shows it a peak and helps, but most of those rows lack `lag_52`.

**What it does and does not prove.** The delivered model was trained to April 2012 and has seen one peak, so it may do better in 2012 than this test suggests. There is no data to check that. The safe reading is to use the model outside the peak and to start from last year's weeks from Thanksgiving to New Year.
""")

md(r"""
### Method checks (Section 6.7)

Several results above depend on a definition or an assumption, and the next cell re-tests them. The checks change none of the reported results. They show how far each reading can be trusted.
""")

code(r"""
# --- method checks: how far do the headline readings hold? -------------------
from scipy import stats as _st
checks = []

def add_check(topic, check, value, reading):
    checks.append({"Topic": topic, "Check": check, "Result": value, "Reading": reading})

# 1) D2 and the last week of December 2011: the baseline averages lag 52 and lag 53
d30 = adf[adf["flag_D2"] & (adf["Date"] == "2011-12-30")]
n30_up = int((d30["Weekly_Sales"] > d30["lag_52"]).sum())

def d2_flags(base, upto=None):
    has = base > 0
    lr = pd.Series(np.where(has, np.log((adf["Weekly_Sales"] / base.where(has)).clip(0.05, 20)), np.nan), index=adf.index)
    ref = lr if upto is None else lr.where(adf["Date"] <= upto)
    keys = [adf["Store"], adf["Dept"]]
    med = ref.groupby(keys).transform("median")
    mad_ = (ref - med).abs().groupby(keys).transform("median")
    delta = lr - med
    z = np.where(mad_ > 0, 0.6745 * delta / mad_, np.nan)
    return has & (np.abs(z) > Z_RATIO) & (delta.abs() > MIN_ABS_LOG_DELTA)

d2_52 = d2_flags(adf["lag_52"])
add_check("Anomaly D2", "Flags on 2011-12-30 that sold MORE than the same week in 2010", f"{n30_up} of {len(d30)}",
          "This cluster is caused by the baseline, which mixes in the 2010 Christmas peak; it is not a sales collapse")
add_check("Anomaly D2", "Flags if the baseline is lag 52 only (as run: mean of lag 52 and 53)", f"{int(d2_52.sum()):,} vs {int(adf['flag_D2'].sum()):,}; {int((d2_52 & adf['flag_D2']).sum()):,} in both",
          "The rule is sensitive to how the seasonal baseline is defined")
is_tr = adf["Date"] <= cutoff
d2_tr = d2_flags(adf["seasonal_base"], cutoff)
add_check("Anomaly D2", "Training-period flags with training-only medians (as run: full series)", f"{int((d2_tr & is_tr).sum()):,} vs {int((adf['flag_D2'] & is_tr).sum()):,}; {int((d2_tr & adf['flag_D2'] & is_tr).sum()):,} in both",
          "Detection is retrospective: the scale of each series uses later weeks, so live flags would differ")

# 2) what winsorizing actually caps
w = adf["winsorized"] == 1
pre_x = adf["Date"].isin(pd.to_datetime(["2010-12-17", "2010-12-24", "2011-12-16", "2011-12-23"]))
add_check("Winsorizing", "Share of capped rows in the two weeks before Christmas", f"{pre_x[w].mean() * 100:.0f}% of {int(w.sum()):,}",
          "The cap mostly removes real Christmas demand, and the May-October holdout cannot show that cost")

# 3) store clusters: silhouette by k
sil = {k: float(silhouette_score(Xs, KMeans(n_clusters=k, n_init=30, random_state=SEED).fit_predict(Xs))) for k in range(2, 9)}
add_check("Store segments", "Rank of k = 4 on silhouette among k = 2 to 8", f"{sorted(sil, key=sil.get, reverse=True).index(4) + 1} of {len(sil)} ({sil[4]:.3f})",
          "k = 4 is a planning choice (balanced, usable groups), not a statistical optimum")
_fd = feat.assign(md=feat[MD_COLS].fillna(0).sum(axis=1), wk=feat["Date"].dt.isocalendar().week.astype(int))
_end = sales["Date"].max()
_era = _fd[(_fd["Date"] >= "2011-11-11") & (_fd["Date"] <= _end)].groupby("Store")["md"].mean()
_era_sales = sw.loc[:, [d for d in sw.columns if d >= pd.Timestamp("2011-11-11")]].mean(axis=1)
S_alt = S[SEG_COLS].copy()
S_alt["md_per_m_sales"] = _era / _era_sales * 1e6
_u12 = _fd[(_fd["Date"].dt.year == 2012) & (_fd["Date"] <= _end)].groupby("Store")["Unemployment"].mean()
S_alt["unemp_change"] = _u12 - u11
_alt = KMeans(n_clusters=4, n_init=30, random_state=SEED).fit_predict(StandardScaler().fit_transform(S_alt))
add_check("Store segments", "Agreement (ARI) if markdown uses programme weeks only and 2012 unemployment uses matched weeks", f"{adjusted_rand_score(S['cluster'], _alt):.2f}",
          "Sensitive to definitions: the flagship group and 13 of 18 mainstream stores merge, so 17 of 45 stores change segment")
_r, _p = _st.spearmanr(S_alt["unemp_change"], S["growth_2012_vs_2011"])
add_check("External factors", "Unemployment change vs growth with matched 2012 weeks", f"rho = {_r:.2f}, p = {_p:.3f}", "Same conclusion as the reported -0.31 and p = 0.041")

# 4) basket rules: replication base rate and the shared calendar
_all = Rd.join(Rv[["lift", "support"]], rsuffix="_val")
base_rate = float(((_all["lift_val"] > 1.2) & (_all["support_val"] >= 0.03)).mean() * 100)
add_check("Basket rules", "Share of ALL discovery pairs that pass the same replication test", f"{base_rate:.0f}% (top 50: {H['basket']['replication_rate_pct']:.0f}%)",
          "Held-out stores share the same calendar weeks, so replication is a weak test")
carried = long.pivot_table(index=["Store", "Date"], columns="Dept", values="item", aggfunc="max").sort_index().notna()

def within_week_lift(a, b):
    m = carried[a] & carried[b]
    x, z = B.loc[m, a], B.loc[m, b]
    wk = x.index.get_level_values("Date")
    expected = (x.groupby(wk).mean() * z.groupby(wk).mean() * x.groupby(wk).size()).sum() / len(x)
    return float((x & z).mean() / expected)

top_all = all_rules.sort_values("lift", ascending=False).head(50).copy()
top_all["within_week_lift"] = [within_week_lift(a, b) for a, b in top_all.index]
basket_checks = top_all[["support", "lift", "within_week_lift"]].reset_index().round(3)
save_table(basket_checks, "basket_within_week_lift.csv")
add_check("Basket rules", "Median lift of the top 50 pairs, before and after comparing stores within the same calendar week", f"{top_all['lift'].median():.2f} to {top_all['within_week_lift'].median():.2f}; {int((top_all['within_week_lift'] > 1.2).sum())} of 50 stay above 1.2",
          "Most of the co-movement is a shared calendar; only the pairs that stay high are worth a bundle test first")

# 5) residual co-movement: does it survive a stricter seasonal adjustment?
yoy_d = dw.T.diff(52).dropna()
for a, b in [(46, 82), (7, 14), (90, 92)]:
    add_check("Co-movement", f"Departments {a} and {b}: correlation of residuals vs correlation of 52-week changes", f"{aff_corr.loc[a, b]:.2f} vs {yoy_d[a].corr(yoy_d[b]):.2f}",
              "Part of the residual correlation is holiday spikes that smooth seasonal terms do not remove")

# 6) markdown fixed effects with clustered standard errors
skm = sales.groupby(["Store", "Date"])["Weekly_Sales"].sum().reset_index().merge(_fd[["Store", "Date", "md"]], on=["Store", "Date"])
skm = skm[skm["Date"] >= "2011-11-11"]

def two_way(v):
    v = v.astype(float).copy()
    for _ in range(25):
        v = v - v.groupby(skm["Store"]).transform("mean")
        v = v - v.groupby(skm["Date"]).transform("mean")
    return v

yr_, xr_ = two_way(skm["Weekly_Sales"]), two_way(skm["md"])
b_ = float((xr_ @ yr_) / (xr_ @ xr_))
e_ = yr_ - b_ * xr_

def cluster_se(key):
    s_ = (xr_ * e_).groupby(key).sum()
    return float(np.sqrt((s_ ** 2).sum()) / (xr_ @ xr_) * np.sqrt(len(s_) / (len(s_) - 1)))

se_store, se_week = cluster_se(skm["Store"]), cluster_se(skm["Date"])
p_store = 2 * (1 - _st.t.cdf(abs(b_ / se_store), 44))
add_check("Markdown", "Standard error clustered by store / by week (conventional: 0.21)", f"{se_store:.2f} / {se_week:.2f} on a coefficient of {b_:.2f}",
          "Significant with store clustering, not significant with week clustering: the evidence is fragile")

# 7) lag alignment: shift(52) counts rows, not calendar weeks
g_dates = df.groupby(["Store", "Dept"], sort=False)["Date"]
gap52 = (df["Date"] - g_dates.shift(52)).dt.days
hm = (df["Date"] > cutoff) & df["lag_52"].notna()
add_check("Lags", "Holdout rows whose 52-row lag is not exactly 52 weeks earlier", f"{int((gap52[hm] != 364).sum()):,} of {int(hm.sum()):,} ({(gap52[hm] != 364).mean() * 100:.1f}%)",
          "Series with missing weeks; the value is always from the past, so this is noise and not leakage")
add_check("Training window", "Distinct target weeks in the lag-model training rows", f"{tr['Date'].nunique()} (from {tr['Date'].min().date()})",
          "The first 52 weeks only supply lags, so the final model has seen one Christmas as a target")

method_checks = pd.DataFrame(checks)
save_table(method_checks, "method_checks.csv")
H["checks"] = {
    "d2_30dec_flags": int(len(d30)), "d2_30dec_above_last_year": n30_up, "d2_lag52_only_flags": int(d2_52.sum()), "d2_lag52_overlap": int((d2_52 & adf["flag_D2"]).sum()),
    "d2_rate_eligible": round(float(adf["flag_D2"].sum() / adf["has_base"].sum() * 1000), 1), "peak_share_eligible_pct": round(float(peak[adf["has_base"]].mean() * 100), 1),
    "winsor_prechristmas_pct": round(float(pre_x[w].mean() * 100), 0), "silhouette_by_k": {str(k): round(v, 3) for k, v in sil.items()},
    "replication_base_rate_pct": round(base_rate, 0), "within_week_lift_median": round(float(top_all["within_week_lift"].median()), 2),
    "within_week_above_1_2": int((top_all["within_week_lift"] > 1.2).sum()), "se_store_cluster": round(se_store, 3), "se_week_cluster": round(se_week, 3), "p_store_cluster": round(float(p_store), 3),
    "ari_alt_features": round(float(adjusted_rand_score(S["cluster"], _alt)), 2), "train_target_weeks": int(tr["Date"].nunique()),
    "md_per_m_era": {k: round(float(v), 0) for k, v in S_alt["md_per_m_sales"].groupby(S["segment"]).mean().items()},
    "within_week_lift_pairs": {f"{a}-{b}": round(float(v), 2) for (a, b), v in top_all["within_week_lift"].head(12).items()},
}
with pd.option_context("display.max_colwidth", 110):
    display(method_checks)
""")

md(r"""
**What the checks change in my conclusions**

1. **Anomalies:** the biggest cluster found by D2 comes from the way its baseline is built. Matching each week to one prior-year week, not the average of two, is the first improvement I would make.
2. **Cleaning:** "winsorizing does not help" is measured on a holdout without a peak, and the capped rows are mostly peak rows. In a peak test I would expect it to hurt more, but I have not measured that.
3. **Segments:** four groups are useful for planning and weak as statistics. Store membership should be reviewed when definitions change.
4. **Basket pairs:** 90-92, 24-33 and 34-35 are the pairs to test first. Most others share a season.
5. **Markdowns:** the $0.64 estimate depends on how the error is calculated. Only a store test can settle it.
""")

md(r"""
### 1. Which Evaluation metrics did you consider for a positive business impact and why?

- **WMAE** is the main metric: average dollar error per department-week, with flagged holiday weeks counted five times. Dollars translate to stock.
- **WAPE** gives the error as a share of sales, so departments of different size can be compared.
- **Chain bias** shows whether the plan is too high or too low in total, which drives over-buying or stock-outs.
- For unsupervised models: silhouette, Davies-Bouldin, Calinski-Harabasz and bootstrap ARI for clusters; support, confidence, lift and held-out replication for rules.

### 2. Which ML model did you choose from the above created models as your final prediction model and why?

**Random Forest RF-3** (100 trees, depth 18, at least 10 rows per leaf). It beat Ridge and Gradient Boosting on the validation weeks, tied with two larger forests, and is small enough to share in a repository. It is the choice for ordinary weeks. For Thanksgiving to New Year the final choice is last year's sales, because the backtest says so.

### 3. Explain the model and feature importance

A Random Forest averages many decision trees, each grown on a different sample. Permutation importance shuffles one column and measures how much the error grows. `lag_1` and `lag_52` dominate; markdown and economic features are worth a few dollars.
""")

md(r"""
## 7. Strategy and recommendations

This section turns the evidence into a playbook for each store segment, a stock framework for departments, a markdown and personalisation plan, and an operating model with its risks. The recommendations give a direction and still need controlled tests. I claim no dollar savings, because none were measured.

### 7.1 Store-segment playbook

| Segment (stores) | Role | Inventory & operations | Markdown & promotion | Marketing / personalisation | Forecast use |
|---|---|---|---|---|---|
| **Flagship anchors** (10) | Traffic and basket engines. ~$1.83M/week, ~$10.3k per 1,000 sq ft, +1.9% growth, lowest local unemployment (7.0%) | Protect availability on top departments (92, 95, 38, 72). Weekly replenishment. High service level on everyday core | Lowest markdown intensity among large formats (~$7.3k per $1M). Avoid blanket discounts, use targeted bundles | Loyalty and basket-building. Cross-sell tests (90↔92, 24↔33) at end-caps. Local events | 1-week operational forecast + 4-week plan. Largest dollar errors (61.5% of total absolute error is Type A), so review top-dept exceptions |
| **Mainstream mid-market** (18) | Growth and volume base. ~$1.00M/week, +3.8% growth (tied strongest), lowest sales density (~$6.9k per 1,000 sq ft) | Standard replenishment. Focus on the seasonal & promo mid-tier. Safety stock for Nov–Dec | Markdown efficiency is the main lever (~$9.7k per $1M). Test depth on positive-elasticity departments | Seasonal campaigns, family/value bundles. Use department affinity groups for shelf adjacency | Weekly forecast by store–dept. Aggregate to a store-level plan |
| **Holiday-dependent value stores** (8) | Peak-season specialists. +8.5% holiday lift, highest markdown intensity (~$11.8k per $1M), most volatile (CV 0.18), highest local unemployment (9.5%), slowest growth (+1.4%) | Pre-position holiday stock for the pre-Christmas ramp. Temporary staffing and space for gift departments (5, 6, 7, 55, 72). Plan January destocking | Plan the markdown ladder before peak. Avoid late clearance. Monitor price sensitivity | Value messaging, early-bird offers, local community events. Bundle holiday-gift departments | Use prior-year weeks for the peak, not the model. Plan with wide uncertainty bands |
| **Small efficient everyday stores** (9) | Convenience and everyday essentials. ~$0.43M/week, highest sales density (~$10.7k per 1,000 sq ft), lowest volatility (CV 0.09), +3.8% growth | Lean, frequent replenishment. No deep seasonal stock. Protect availability of everyday core | Minimal markdown (~$3.0k per $1M). Everyday-low-price positioning | Convenience and repeat-visit offers. Basket completion around top rules | Simple 1–2 week forecast. Stable demand means low forecast risk |

### 7.2 Department playbook and inventory framework

1. **Classify departments on two axes:** share of sales (ABC) and predictability of demand (XYZ). The everyday core (35 departments, 76% of sales) is class A/X, with tight safety stock, a high service level and simple replenishment. Holiday & gift seasonal (5 departments: 5, 6, 7, 55, 72, 10% of sales) and extreme seasonal / clearance (departments 18 and 59, 0.6% of sales) are the Z end. They need stock built up in advance, planned markdown steps and wider forecast ranges. Seasonal & promo mid-tier (28 departments, 13% of sales) needs a lighter version of the same treatment.
2. **Review forecasts by value.** Departments 38, 72, 92, 95 and 11 cause a large share of the absolute error, and the top 10 account for 39.5%. A weekly review of exceptions in the top 20 departments would cover most of the dollar risk.
3. **Plan with the 4-week model and execute with the 1-week model.** WMAE rises only ~6% at two weeks and ~12% at four. Beyond four weeks, rely on seasonal profiles and last year's weeks. From Thanksgiving to New Year, start from last year's weeks adjusted for recent growth. In the 2011 backtest last year's sales beat the model at both one and four weeks.
4. **Plan the peak around the weeks before Christmas.** The two biggest weeks end 24 December 2010 and 23 December 2011 (+58% and +45% vs adjacent weeks). The week with the `IsHoliday` "Christmas" flag (ending 30–31 December) is 25–35% below its neighbours. Thanksgiving (+38–39%) needs stock and staff before the week starts. After the pre-Christmas build-up, stock should be run down and reset in early January.
5. **Set safety stock from the error distribution.** The forecast is a single number, so use the observed error quantiles by store and department (for example the 80th or 90th percentile of weekly absolute error) in place of one global buffer, and re-estimate them after each peak season.

### 7.3 Markdown and personalisation plan

- **Test before scaling.** The data does not establish that markdowns cause extra sales. Run matched store-level tests (for example 10–15 treatment stores vs matched controls for 6–8 weeks) on the six departments with the highest elasticity (59, 18, 72, 5, 55, 6), and measure margin and units as well as revenue.
- **Time markdowns around demand.** Markdowns already cluster in high-demand weeks (holiday store-weeks carry ~2.3x the markdown spend of non-holiday weeks). They are better used to clear slow seasonal lines after the peak. Gift lines should not be discounted before their peak has passed. Departments 18 and 59 (extreme seasonal) and 72, 5, 55 and 6 (holiday-gift) show the strongest positive markdown association, which fits clearance and seasonal movement.
- **Personalise within the limits of the data.** Without customer IDs, personalisation can only work by segment and by basket: store-segment assortments, department-segment promotions, and cross-sell tests starting with the pairs that stay strong within the same calendar week (90↔92, 24↔33, 34↔35). Pairs such as 1↔18 mostly share a season. A customer-level programme needs loyalty or transaction data that this dataset does not contain.
- **Adapt the assortment to the climate.** Temperature-sensitive departments (cold-weather 28, 27, 40, 18, 55, 5 and warm-weather 12, 9, 95, 42, 16, 96) should be planned differently in warmer and colder regions. Warmer regions also have a smaller December peak, so December markdowns should be shallower there.

### 7.4 Forecasting operating model

1. **Weekly cadence:** generate origin-safe 1-week and 4-week store–department forecasts every week from the latest 52+ weeks of history, planned promotions and the last known macro and weather readings.
2. **Model refresh:** refit quarterly, or after a structural change such as a new store, department reset or format change, and monitor WMAE and bias by store, department and month.
3. **Exception workflow:** flag store–dept–weeks where the forecast moves away from the prior week or the same week last year by more than a threshold (the D2 logic). Send them to a planner with the seasonal baseline, markdown calendar and recent anomalies attached.
4. **Holiday override:** from mid-November to the end of December use last year's matched weeks as the base forecast, with the model as a second opinion. The 2011 backtest is the reason.
5. **Governance:** log the model version, feature definitions, WMAE and overrides, and keep a named person responsible for peak-season plans and markdown exceptions.

### 7.5 Real-world challenges and how to manage them

| Challenge | Why it matters here | Mitigation |
|---|---|---|
| **No customer transaction data** | Cannot do true market-basket or individual personalisation | Use store-week basket inference (Section 6.3), segment-level playbooks. Invest in loyalty/transaction capture |
| **Short, dated history (2010–2012, 143 weeks)** | Only 2.75 annual cycles. The holdout misses Christmas | Extend history. Re-validate on a Nov–Jan holdout. Use wider intervals around peak |
| **Weak peak-season forecast** | The holdout ends 2012-10-26, and in the Nov-Dec 2011 backtest the model lost to last year's sales | Plan the peak from last year's weeks and recent growth. Run the model as a shadow forecast until it has seen more peaks |
| **External data lags** | CPI/unemployment are published with a delay. Same-week macro features may not be available | Main model is origin-safe (lagged externals). Treat current-week macro as optional |
| **Markdown endogeneity** | Markdowns are assigned to stores/weeks for unobserved reasons. Observed association is not causal ROI | Matched-store experiments. Instrument or holdout designs. Margin-aware evaluation |
| **Anonymised department IDs** | Cross-sell rules cannot be mapped to product names or margins | Map IDs to merchandise hierarchy in the warehouse. Validate rules with category managers |
| **45 stores, small cross-section** | Segment boundaries are soft. Correlations have wide confidence intervals | Treat segments as decision aids. Re-cluster periodically. Combine with format/size rules |
| **Model decay / promotions** | New stores, formats, assortment changes and e-commerce shift the data-generating process | Monitor drift and WMAE. Refit. Keep a simple baseline as a sanity check |
| **Over-reliance on the forecast** | A 7.6% WAPE point forecast still has meaningful error at low-volume rows | Use error-based safety stock and exception review. Don't automate high-stakes decisions |
""")

# =============================================================================
# SECTION 12 - LIMITATIONS
# =============================================================================
md(r"""
## 8. Limitations, challenges and future work

### Limitations of this study

1. **Scope of the data.** The study covers 45 stores, 81 anonymous departments and 143 weeks (2010-02-05 to 2012-10-26) in one country. The results may not transfer to other retailers, formats or periods.
2. **The model is weak in the peak season, and the holiday flag is misleading.** The last 26 weeks are May–October 2012, and the only flagged holiday week is Labor Day. In the separate Nov–Dec 2011 backtest (Section 6.6) the model lost to last year's sales (WMAE $3,972 against $2,692) and under-forecast Thanksgiving week by 24%. It should not be used on its own for peak plans. The `IsHoliday` "Christmas" flag falls on the week after Christmas, which is 25–35% down, so WMAE's 5x holiday weight does not cover the main shopping weeks.
3. **Cold-start rows are excluded.** 1,431 holdout rows (1.9%) belong to store–department series without a 52-week history and cannot be scored by the lag models. F0 is only a reference for that case. A new department should start from a department-level average.
4. **One split, one period.** The holdout is a single 26-week window. A rolling-origin evaluation over several windows would give a more reliable error estimate. Validation and holdout results differ (WMAE $1,544 vs $1,244), partly because validation covers February–April and the holdout is calmer.
5. **Forecast accuracy is not business value.** WMAE is a statistical metric. The project does not measure lost sales, waste, markdown cost or working capital, and a business case would need unit economics and controlled experiments.
6. **Anomaly detection is heuristic.** D2 needs 52 weeks of history, and averaging lags 52 and 53 creates false flags in the week after Christmas. Medians use the full series, so detection looks back at the past. D1 and D3 mostly rediscover peak and holiday weeks (D3 flags 95.6% holiday rows), and D2's materiality threshold is a judgement call. None of them has calibrated false-positive rates. The D2 "unexplained" group (67% of its flags) is a list to check and not a verdict.
7. **Segments are descriptive and only modestly separated.** Store silhouette at k = 4 is 0.19 (0.26 at k = 3, 0.44 for a size-only k = 2 split) with bootstrap ARI 0.55, and department silhouette is 0.24 at k = 4. The store silhouette at k = 4 is the lowest of k = 2 to 8, and the choice is practical. 45 stores limit statistical power, and the Kruskal–Wallis tests are in-sample.
8. **Association rules are not customer baskets.** Departments can move together because of a shared season, local demand or promotions. Replication in held-out stores (49/50 top rules) shows stability across stores. It is a weak test, because all stores share the calendar (60% of all pairs pass it).
9. **Markdown effects are observational.** The store-week fixed-effects association is $0.64 per $1 with within-R² 0.004. It is significant with store-clustered errors but not with week-clustered errors. Elasticities differ between departments and endogeneity is likely, so I make no causal claim.
10. **External factors are coarse.** CPI and unemployment are slow-moving regional series, temperature is a single store-week average, and fuel is a regional weekly price. Local competition, online demand, price changes, stock-outs and marketing spend are major drivers that this dataset does not contain.
11. **Point forecasts only.** There are no prediction intervals, and uncertainty is probably larger for high-volume and holiday weeks. A real deployment should add quantile or conformal intervals.
12. **No deployment.** The saved model is a research artifact. This repository has no API, monitoring, retraining pipeline or governance process.
13. **Data licensing.** The dataset comes through the course folder without an open-source licence. It is used for coursework with source and access date documented, and the raw files are not republished.

### Future work

- **Data:** three or more full years of history, customer or loyalty transactions for real basket analysis and personalisation, a mapping of departments to categories and margins, and data on competitor prices, stock-outs, online sales, local events and marketing spend.
- **Forecasting:** a holiday-specific model, forecast ranges (quantile regression or conformal prediction), other learners such as LightGBM, CatBoost or a temporal neural network, reconciliation of store–dept forecasts with store and chain plans, and rolling-origin evaluation across several seasons.
- **Anomaly detection:** control limits on seasonal residuals per series, a review step by a person, and separate models for events and data errors.
- **Segmentation:** consensus clustering, mixture models that express uncertainty, and a check of the segments against outcomes such as growth and margin.
- **Causal markdown evaluation:** store-level A/B tests or geo experiments, uplift modelling, and optimisation on margin.
- **Deployment:** scheduled scoring, dashboards for WMAE and bias, drift alerts, a log of overrides, and a model card with sign-off.
""")

# =============================================================================
# SECTION 13 - REPRODUCIBILITY & LINKS
# =============================================================================
md(r"""
## 9. Reproducibility and files

`scripts/build_notebook.py` rebuilds and executes this notebook in about four minutes, once the three data files are in `data/`. Random seeds are fixed (`SEED = 42`). The next cell writes `highlights.json`, the saved model and its metadata, and the report reads its numbers from those files.

| What | Location |
|---|---|
| This notebook, executed | `notebooks/Integrated_Retail_Analytics.ipynb` |
| Detailed report with a visual for every stage | `reports/Integrated_Retail_Analytics_Report` (`.docx`, `.pdf`, `.md`) |
| Figures (34) and result tables | `reports/figures/`, `reports/results/` |
| Peak-season backtest | `reports/results/peak_backtest.csv`, `peak_backtest_weekly.csv`, `peak_backtest_by_dept_segment.csv` |
| Method checks | `reports/results/method_checks.csv`, `basket_within_week_lift.csv` |
| Saved model, metadata and example rows | `models/` |
| Slides | `slides/` |
| Data download steps and checksums | `data/README.md` |
""")

code(r"""
# --- save highlights, model artifacts and sample features -------------------
H["meta"] = {
    "project": "Integrated Retail Analytics for Store Optimization and Demand Forecasting",
    "project_id": 97,
    "module": "Module 8: Advanced Machine Learning",
    "author": "Mitesh Chavan",
    "date": "December 2026",
    "github": "https://github.com/miteshchvm/integrated-retail-analytics",
    "video": "link to be added",
    "dataset_source": "Course Google Drive folder ('Retail Datsets'), accessed 2026-12-21; originally Kaggle Walmart Recruiting - Store Sales Forecasting (2014)",
    "environment": {
        "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
        "scikit-learn": __import__("sklearn").__version__, "statsmodels": __import__("statsmodels").__version__,
    },
    "run_date": pd.Timestamp.today().strftime("%Y-%m-%d"),
}


def _jsonable(o):
    # make JSON strictly serialisable (numpy scalars, tuples, dates, non-string keys)
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return o


def _nonstring_keys(o, path="H", found=None):
    if found is None:
        found = []
    if isinstance(o, dict):
        for k, v in o.items():
            if not isinstance(k, (str, int, float, bool)) or k is None:
                found.append((path, k))
            _nonstring_keys(v, f"{path}[{k!r}]", found)
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            _nonstring_keys(v, f"{path}[{i}]", found)
    return found


# --- selected model artifact -------------------------------------------------
model_path = MODELS / "best_model.joblib"
joblib.dump(best_model, model_path, compress=3)
model_size_mb = round(model_path.stat().st_size / 1e6, 1)
rf_cfg = RF_CONFIGS["RF-" + selected_kind[-1]]
feature_groups = {"calendar_and_context": BASE, "autoregressive": LAG, "lagged_external": EXT_LAG, "lagged_markdown": MD_LAG}
model_limitations = [
    "Holdout ends 2012-10-26 and contains no Thanksgiving or pre-Christmas weeks. In a separate Nov-Dec 2011 backtest the same configuration lost to repeating last year's sales; do not use it alone for peak planning.",
    "Requires 52 weeks of series history; 1,431 holdout rows (1.9%) without it are excluded (use F0 or a department prior for cold start).",
    "Origin-safe by design: uses lagged external and markdown values only; do not feed future actuals.",
    "Point forecasts only; no prediction intervals.",
]

H["model"] = {
    "path": "models/best_model.joblib",
    "model_type": selected_name,
    "model_class": "sklearn.ensemble.RandomForestRegressor",
    "n_features": len(F1),
    "artifact_size_mb": model_size_mb,
    "target": "Weekly_Sales (USD, raw; negative returns retained)",
    "training_rows": int(len(tr)),
    "training_period": ["2010-02-05", str(cutoff.date())],
    "validation_rows": int(len(val)),
    "holdout_rows": int(len(ho)),
    "holdout_period": [str(ho["Date"].min().date()), str(ho["Date"].max().date())],
    "holdout_metrics": main_metrics,
    "baseline_last_wmae": base_last_metrics["WMAE"],
    "hyperparameters": rf_cfg,
    "feature_groups": feature_groups,
    "usage": "model = joblib.load('models/best_model.joblib'); model.predict(df[FEATURES])  # columns in metadata['features'] order",
    "limitations": model_limitations,
}

metadata = {
    "project": H["meta"]["project"],
    "project_id": 97,
    "module": H["meta"]["module"],
    "author": H["meta"]["author"],
    "date": H["meta"]["date"],
    "github": H["meta"]["github"],
    "model_type": selected_name,
    "model_class": "sklearn.ensemble.RandomForestRegressor",
    "target": "Weekly_Sales (USD, raw; negative returns retained)",
    "features": F1,
    "feature_groups": feature_groups,
    "hyperparameters": rf_cfg,
    "training": {"rows": int(len(tr)), "all_rows_including_no_history": int(len(train_all)),
                 "period": ["2010-02-05", str(cutoff.date())], "weeks": 117},
    "validation": {"rows": int(len(val)), "period": [str(val["Date"].min().date()), str(val["Date"].max().date())],
                   "wmae": H["forecast"]["val_wmae_selected"],
                   "selection_rule": f"lowest validation WMAE among F1 models whose compressed artifact is <= {H['forecast']['artifact_limit_mb']} MB"},
    "holdout": {"rows": int(len(ho)), "weeks": int(ho["Date"].nunique()),
                "period": [str(ho["Date"].min().date()), str(ho["Date"].max().date())],
                "metrics": main_metrics,
                "baseline_last_value": base_last_metrics,
                "baseline_seasonal_naive": base_snaive_metrics,
                "wmae_improvement_vs_last_pct": H["forecast"]["wmae_improvement_vs_last_pct"],
                "wmae_improvement_vs_snaive_pct": H["forecast"]["wmae_improvement_vs_snaive_pct"]},
    "artifact": {"path": "models/best_model.joblib", "size_mb": model_size_mb, "serialization": "joblib, compress=3"},
    "companion_files": {"model_comparison": "models/model_comparison.csv", "holdout_predictions": "models/holdout_predictions.csv (written by the notebook, not published)",
                        "feature_importance": "models/feature_importance.csv", "sample_features": "models/sample_features.csv"},
    "usage": "import joblib; model = joblib.load('models/best_model.joblib'); model.predict(df[metadata['features']])",
    "environment": H["meta"]["environment"],
    "run_date": H["meta"]["run_date"],
    "limitations": model_limitations,
}
(MODELS / "model_metadata.json").write_text(json.dumps(_jsonable(metadata), indent=2), encoding="utf-8")

# --- highlights (the report and slides read this file) ----------------------
_bad_keys = _nonstring_keys(H)
if _bad_keys:
    print("NOTE: non-string keys coerced to strings:", _bad_keys[:8])
(RES / "highlights.json").write_text(json.dumps(_jsonable(H), indent=2), encoding="utf-8")

# --- sample of holdout feature rows for scripts/predict_example.py ----------
sample_cols = list(dict.fromkeys(F1 + ["Weekly_Sales", "Date"]))
sample_feats = ho[sample_cols].head(12).copy()
sample_feats["Date"] = sample_feats["Date"].dt.date.astype(str)
sample_feats.to_csv(MODELS / "sample_features.csv", index=False)

print("Wrote reports/results/highlights.json, models/best_model.joblib, models/model_metadata.json, models/sample_features.csv")
print(f"Model artifact: {model_path.name} ({model_size_mb} MB, {len(F1)} features); figures: {len(list(FIG.glob('*.png')))}")
""")

md(r"""
# **Conclusion**

1. **The calendar explains most extreme sales.** The biggest weeks are the ones before Christmas, and the dataset's holiday flag marks the week after. Any plan built on the flag prepares for the wrong week.
2. **Anomalies are better flagged than deleted.** Capping raised the holdout error by $11 and excluding flagged rows changed it by less than 0.3%.
3. **Four store groups and four department groups are workable planning units.** The store groups are weakly separated, so they are a starting point for managers.
4. **Three department pairs are worth a bundle test first:** 90-92, 24-33 and 34-35 stay strong even when stores are compared within the same week.
5. **External factors describe regions better than next week's sales.** Removing them changes the forecast error by 0.35%.
6. **The forecast works in ordinary weeks and fails in the peak.** From May to October 2012 it cut weighted error by 24.7% against last week's sales. In November and December 2011 it lost to last year's sales, so the plan should switch methods at Thanksgiving.

**Next steps:** a peak model built on last year's matched weeks, prediction intervals, a store-level markdown experiment, and customer transactions for a true basket analysis.

### ***Hurrah! You have successfully completed your Machine Learning Capstone Project !!!***

**Author:** Mitesh Chavan · **Date:** December 2026 · **GitHub:** https://github.com/miteshchvm/integrated-retail-analytics · **Video:** Link to be added
""")

# =============================================================================
# BUILD AND EXECUTE
# =============================================================================
def main() -> int:
    from pathlib import Path as _Path


    cells = []
    for kind, text in CELLS:
        if kind == "markdown":
            cells.append(nbf.v4.new_markdown_cell(text))
        else:
            cells.append(nbf.v4.new_code_cell(text))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3 (ipykernel)", "language": "python", "name": KERNEL_NAME}
    nb.metadata["language_info"] = {"name": "python", "version": "3.13.5"}
    nb.metadata["title"] = "Integrated Retail Analytics for Store Optimization and Demand Forecasting"

    print(f"Built notebook with {len(cells)} cells ({sum(1 for k, _ in CELLS if k == 'code')} code, "
          f"{sum(1 for k, _ in CELLS if k == 'markdown')} markdown). Executing...")
    t0 = time.time()
    client = NotebookClient(nb, timeout=1500, kernel_name=KERNEL_NAME, resources={"metadata": {"path": str(ROOT / "notebooks")}})
    client.execute()
    elapsed = time.time() - t0

    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(NB_PATH))
    errors = []
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                errors.append((i, out.get("ename"), out.get("evalue")))
    print(f"Executed {len(cells)} cells in {elapsed:.0f}s; errors: {len(errors)}")
    if errors:
        for e in errors:
            print("  ERROR cell", e)
        return 1
    print(f"Notebook written to {NB_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
