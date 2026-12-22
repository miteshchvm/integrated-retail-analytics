"""Load the saved model and score a feature CSV (demo on holdout rows).

Usage (from the project root)
-----------------------------
    python scripts/predict_example.py
    python scripts/predict_example.py --csv models/sample_features.csv
    python scripts/predict_example.py --csv my_features.csv --out my_predictions.csv

The input CSV must contain the 24 origin-safe F1 features listed in
models/model_metadata.json (models/sample_features.csv is a ready example with
12 holdout rows). If a Weekly_Sales column is present, the script also prints
the error against actuals. This is a demo of the saved artifact, not a
production scoring service: for real use, build the features exactly as in
Section 5 of the notebook (lags strictly prior to the target week).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail_pipeline import load_model_bundle, predict_frame  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Score store-department-week features with the saved Random Forest model.")
    parser.add_argument("--csv", default=str(ROOT / "models" / "sample_features.csv"), help="feature CSV (default: models/sample_features.csv)")
    parser.add_argument("--out", default=None, help="optional output CSV path for predictions")
    parser.add_argument("--model-dir", default=str(ROOT / "models"), help="directory containing best_model.joblib and model_metadata.json")
    args = parser.parse_args(argv)

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"CSV not found: {csv_path}")
        return 1

    bundle = load_model_bundle(args.model_dir)
    meta = bundle["metadata"]
    frame = pd.read_csv(csv_path)
    out = predict_frame(bundle, frame)

    shown = [c for c in ["Store", "Dept", "Date", "Weekly_Sales", "prediction"] if c in out.columns]
    display = out[shown].copy()
    for c in ["Weekly_Sales", "prediction"]:
        if c in display.columns:
            display[c] = display[c].round(2)
    print(f"Model : {meta['model_type']}")
    print(f"Target: {meta['target']}")
    print(f"Rows  : {len(out)} | features: {len(bundle['features'])} | holdout WMAE (metadata): ${meta['holdout']['metrics']['WMAE']:,.2f}")
    print()
    print(display.to_string(index=False))

    if "Weekly_Sales" in out.columns:
        err = (out["prediction"] - out["Weekly_Sales"]).abs()
        print()
        print(f"Demo rows: MAE ${err.mean():,.2f} | median abs error ${err.median():,.2f} | rows within 10%: "
              f"{(err / out['Weekly_Sales'].abs() < 0.10).mean() * 100:.0f}%")

    if args.out:
        out_path = Path(args.out)
        out.to_csv(out_path, index=False)
        print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
