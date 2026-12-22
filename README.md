# Integrated Retail Analytics for Store Optimization and Demand Forecasting

This project analyses 143 weeks of Walmart sales (45 stores, 81 departments, 421,570 rows) to answer practical retail questions. Which weeks are unusual? Which stores can be planned in the same way? Which departments are strong at the same time? How much will each department sell next week? I used three anomaly detectors, K-Means segmentation, association rules on weekly sales, a fixed-effects markdown regression and a Random Forest forecast. The forecast works well in ordinary weeks and loses to a simple rule in the Christmas season, so the final plan switches methods at Thanksgiving.

## Main results

| Question | Result |
|---|---|
| Forecast error, May to October 2012 (WMAE) | Random Forest $1,244, last week's sales $1,652, same week last year $1,781 |
| Other scores on the same 26 weeks | MAE $1,223, WAPE 7.57%, R² 0.9866 |
| Forecast error, November and December 2011 | Random Forest $3,972, same week last year $2,692 |
| Unusual weeks | The seasonal detector flags 1,564 rows. A detector that ignores the calendar flags 4,415, mostly in November and December |
| Store groups | 4 groups of 10, 18, 8 and 9 stores, weakly separated (silhouette 0.19) |
| Department pairs strong in the same week | 90 and 92 (lift 1.49), 24 and 33 (1.34), 34 and 35 (1.27) |
| Effect of weather, fuel, CPI and unemployment on the forecast | Removing them raises the error by 0.35% |

WMAE is the competition metric, a mean absolute error in which holiday weeks count five times.

![Weekly chain sales with the pre-Christmas peaks](reports/figures/fig_02_weekly_chain_sales.png)

The two biggest weeks come just before Christmas. The dataset puts its "Christmas" holiday flag on the week after, which is one of the weakest of the year.

![Peak-season backtest](reports/figures/fig_32_peak_backtest.png)

## Data: download it first

The sales data is **not in this repository**, because the files come from a Kaggle competition and carry no open-source licence. To run the notebook, download three files and put them in `data/`:

1. Get them from the [course folder](https://drive.google.com/drive/folders/1_EfFIvqdA1r89ufJh-V-60gXJSE8vq6n?usp=sharing), which is the copy I used, or from [Walmart Recruiting: Store Sales Forecasting](https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting) on Kaggle.
2. Save them as `data/train.csv` (421,570 rows), `data/features.csv` (8,190 rows) and `data/stores.csv` (45 rows).
3. Check them against the SHA-256 values in [data/README.md](data/README.md). That file also lists the original file names and the date format.

The saved model comes with 12 example rows, so the prediction script works without any download.

## Approach

1. **Checks and features.** I checked the data for gaps and duplicates, kept negative sales as returns, and built 24 features that use only information known before the forecast week. The strongest are last week's sales and the sales of the same week last year.
2. **Anomalies.** I compared a plain robust z-score, a seasonal version based on last year's weeks, and an Isolation Forest.
3. **Segments.** Stores and departments are grouped with K-Means and checked with silhouette, bootstrap stability and Kruskal-Wallis tests.
4. **Department pairs.** The data has no customer baskets, so I mined pairs of departments with above-normal sales in the same store and week, then tested them on 15 held-out stores and within single calendar weeks.
5. **Forecast.** The candidates were Ridge, HistGradientBoosting and Random Forest. I chose the model on 13 validation weeks and scored it on the last 26 weeks. A separate backtest covers the 2011 peak.

## Repository structure

```text
data/README.md     download steps, checksums and notes on the files
notebooks/         executed notebook with all code and outputs
src/               helper functions for loading the model and predicting
scripts/           build_notebook.py and predict_example.py
models/            saved Random Forest (35 MB), metadata, example rows
reports/           report (docx, pdf, md), 34 figures, result tables
slides/            21 slides (pptx, pdf)
```

## How to run

You need Python 3.13. From a terminal:

```bash
git clone https://github.com/miteshchvm/integrated-retail-analytics.git
cd integrated-retail-analytics
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux or macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/predict_example.py
```

The last command loads the saved model and prints predictions next to actual sales for the 12 example rows.

To run the full analysis, add the three data files and then either open `notebooks/Integrated_Retail_Analytics.ipynb` in Jupyter or run:

```bash
python scripts/build_notebook.py
```

This rebuilds and executes the notebook in about four minutes on my computer. It overwrites the notebook, figures, tables and saved model.

## Read more

- [Report (PDF)](reports/Integrated_Retail_Analytics_Report.pdf), also as [Word](reports/Integrated_Retail_Analytics_Report.docx) and [Markdown](reports/Integrated_Retail_Analytics_Report.md)
- [Notebook](notebooks/Integrated_Retail_Analytics.ipynb)
- [Slides (PDF)](slides/Integrated_Retail_Analytics_Slides.pdf) and [PowerPoint](slides/Integrated_Retail_Analytics_Slides.pptx)

Presentation video: link to be added.

## Limitations

- The main test has no Thanksgiving or Christmas. In the 2011 backtest the model forecast Thanksgiving week 24% too low.
- Forecasts need 52 weeks of history, so new departments are not covered.
- Department numbers are anonymous and there are no customer transactions. The pairs are ideas for a store test.
- The markdown result ($0.64 of extra sales per $1) is an association, and it is no longer significant when errors are clustered by week.
- The model gives single numbers without a range, and it has not been deployed.

## Author

Mitesh Chavan, MS in Computer Science: Machine Learning & AI Engineering, AlmaBetter. December 2026.
