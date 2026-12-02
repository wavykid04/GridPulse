"""
main.py — Electricity Theft Detection Orchestrator
===================================================
Runs the full pipeline end-to-end:

    Module 1  Data Loading & Preprocessing
    Module 2  Feature Engineering (7 Rules)
    Module 3  PCA + Isolation Forest
    Module 4  Scoring, Explainability & Output

Usage
-----
    python main.py --data household_power_consumption.txt
    python main.py --data data.txt --meters 50 --contamination 0.05

    # With cuML GPU backend (auto-detected if installed):
    python main.py --data data.txt

Resource Monitoring
-------------------
RAM  : Tracked per-module via psutil (see ram_used_gb() in Module 1).
VRAM : Tracked via pynvml (see print_vram() in Module 3).
       Install: pip install nvidia-ml-py psutil
"""

import argparse
import time
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from gridpulse.data.sources import load_hourly  # noqa: E402
from gridpulse.model.registry import ModelRegistry  # noqa: E402
from gridpulse.model.score import score  # noqa: E402
from gridpulse.model.train import TrainParams, train  # noqa: E402
from gridpulse.scoring.summary import flagged_rows  # noqa: E402


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Smart Meter Electricity Theft Detection"
    )
    p.add_argument(
        "--data", default="household_power_consumption.txt",
        help="Path to UCI dataset (default: household_power_consumption.txt)"
    )
    p.add_argument(
        "--meters", type=int, default=20,
        help="Number of synthetic meters to simulate (default: 20)"
    )
    p.add_argument(
        "--chunksize", type=int, default=200_000,
        help="CSV chunk size for streaming load (default: 200000)"
    )
    p.add_argument(
        "--contamination", type=float, default=0.05,
        help="Expected fraction of anomalies for IsoForest (default: 0.05)"
    )
    p.add_argument(
        "--n-estimators", type=int, default=200,
        help="Isolation Forest trees (default: 200)"
    )
    p.add_argument(
        "--pca-variance", type=float, default=0.95,
        help="PCA variance retention threshold (default: 0.95)"
    )
    p.add_argument(
        "--threshold", type=float, default=0.7,
        help="Alert threshold for Final_Risk_Score (default: 0.7)"
    )
    p.add_argument(
        "--output", default="theft_detection_output.csv",
        help="Full output CSV path (default: theft_detection_output.csv)"
    )
    p.add_argument(
        "--alerts", default="high_risk_alerts.csv",
        help="Alerts-only CSV path (default: high_risk_alerts.csv)"
    )
    p.add_argument(
        "--save-models", action="store_true",
        help="Persist scaler/PCA/IsolationForest to disk"
    )
    return p.parse_args()


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run(args: argparse.Namespace) -> None:
    t0 = time.time()
    df = load_hourly(args.data, n_meters=args.meters, chunksize=args.chunksize)
    bundle = train(df, TrainParams(
        n_estimators=args.n_estimators,
        contamination=args.contamination,
        pca_variance=args.pca_variance,
    ))
    if args.save_models:
        version = ModelRegistry("models").save(bundle)
        print(f"Saved model version {version}")
    result = score(df, bundle, threshold=args.threshold)
    result.to_csv(args.output, float_format="%.4f")
    result[result["Final_Risk_Score"] >= args.threshold].to_csv(args.alerts, float_format="%.4f")
    print(flagged_rows(result).head(10).to_string())
    print(f"Total runtime: {time.time() - t0:.1f}s")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    run(args)
