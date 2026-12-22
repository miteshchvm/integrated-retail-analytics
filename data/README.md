# Data: how to get it

The raw sales data is **not included in this repository**. It belongs to a Kaggle competition and the files come without an open-source licence, so I link to the source instead of republishing them. The notebook needs three CSV files in this folder.

## Download

1. Open one of the two sources:
   - the course folder: https://drive.google.com/drive/folders/1_EfFIvqdA1r89ufJh-V-60gXJSE8vq6n?usp=sharing (accessed 2026-12-21, and the copy I used)
   - the original Kaggle competition: https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting (a free account is needed, and you have to accept the competition rules)
2. Download the three files and save them here under these names:

| Name in the course folder | Save as | Rows | Size (bytes) | Columns |
|---|---|---:|---:|---|
| `sales data-set.csv` | `data/train.csv` | 421,570 | 13,264,115 | `Store, Dept, Date, Weekly_Sales, IsHoliday` |
| `Features data set.csv` | `data/features.csv` | 8,190 | 600,478 | `Store, Date, Temperature, Fuel_Price, MarkDown1..5, CPI, Unemployment, IsHoliday` |
| `stores data-set.csv` | `data/stores.csv` | 45 | 577 | `Store, Type, Size` |

3. Compare the SHA-256 checksums. In PowerShell use `Get-FileHash data/train.csv`, on Linux or macOS `sha256sum data/train.csv`.

```text
74863777EDE90605341FB00B6AB34F218FEF83FE784ADF5330BE24B679BD408E  train.csv
4A95FB9CDE1AD7239B52065D2CE578A057A407EF3C49AB2A95BAE4253DF8BA88  features.csv
EA58C4068CD855C61E9BD12D48F45B81E254D7F2D90B816B66DE2DD1DCA488DA  stores.csv
```

The checksums belong to the course copy, where dates are written `DD/MM/YYYY`. The notebook reads them with `dayfirst=True`. If your Kaggle copy writes dates in another order, the checksums will differ and the date parsing in the loading cell has to be changed to match. I ran the project only with the course copy.

## What works without the data

`python scripts/predict_example.py` runs with the saved model and the 12 example rows in `models/sample_features.csv`. The executed notebook, the report, the figures and the result tables can be read as they are. Re-running the notebook needs all three files.

## Notes on the files

- **Sales window:** 2010-02-05 to 2012-10-26, 143 consecutive Fridays.
- **Feature window:** 2010-02-05 to 2013-07-26, 182 Fridays. The 39 weeks after 2012-10-26 have no sales and are never used for training.
- **Markdowns** (`MarkDown1..5`) exist only from 2011-11-11 onward. Missing values before that mean there was no markdown programme, so the analysis fills them with 0.
- **CPI and unemployment** are missing only for the 13 feature-only weeks from 2013-05-03 onward. Nothing is missing inside the sales window.
- **Negative weekly sales** (1,285 rows, 0.30%) are returns and reversals. They are kept as real values.
- **Flagged holiday weeks** in the sales window: 2010-02-12, 2010-09-10, 2010-11-26, 2010-12-31, 2011-02-11, 2011-09-09, 2011-11-25, 2011-12-30, 2012-02-10 and 2012-09-07 (Super Bowl, Labor Day, Thanksgiving and Christmas weeks). Thanksgiving and Christmas 2012 fall after the sales data ends.

## Citation

Walmart Recruiting – Store Sales Forecasting (Kaggle, 2014). Copy supplied through the AlmaBetter Module 8 project folder, accessed 2026-12-21.
