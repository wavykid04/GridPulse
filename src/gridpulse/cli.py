"""Command line interface: ``gridpulse train|score|run|serve|worker|models``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from gridpulse.config import Settings, get_settings
from gridpulse.logging import configure_logging

if TYPE_CHECKING:
    from gridpulse.model.train import ModelBundle

logger = logging.getLogger("gridpulse.cli")


def _data_args(p: argparse.ArgumentParser, s: Settings) -> None:
    p.add_argument(
        "--data",
        default="household_power_consumption.txt",
        help="input file (default: household_power_consumption.txt)",
    )
    p.add_argument(
        "--source",
        choices=["uci", "meters"],
        default="uci",
        help="input format: UCI file with synthetic meters, or real per-meter CSV/Parquet",
    )
    p.add_argument(
        "--meters",
        type=int,
        default=s.n_meters,
        help=f"synthetic meters for --source uci (default: {s.n_meters})",
    )
    p.add_argument(
        "--chunksize",
        type=int,
        default=s.chunksize,
        help=f"CSV chunk size for streaming load (default: {s.chunksize})",
    )


def _train_args(p: argparse.ArgumentParser, s: Settings) -> None:
    p.add_argument(
        "--contamination",
        type=float,
        default=s.contamination,
        help=f"expected anomaly fraction for IsolationForest (default: {s.contamination})",
    )
    p.add_argument(
        "--n-estimators",
        type=int,
        default=s.n_estimators,
        help=f"IsolationForest trees (default: {s.n_estimators})",
    )
    p.add_argument(
        "--pca-variance",
        type=float,
        default=s.pca_variance,
        help=f"PCA variance retention (default: {s.pca_variance})",
    )


def _score_args(p: argparse.ArgumentParser, s: Settings) -> None:
    p.add_argument(
        "--threshold",
        type=float,
        default=s.alert_threshold,
        help=f"alert threshold for Final_Risk_Score (default: {s.alert_threshold})",
    )
    p.add_argument(
        "--output",
        default="theft_detection_output.csv",
        help="full output path; .parquet or .csv (default: theft_detection_output.csv)",
    )
    p.add_argument(
        "--alerts",
        default="high_risk_alerts.csv",
        help="alerts-only CSV export (default: high_risk_alerts.csv)",
    )


def build_parser(s: Settings) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gridpulse", description="Smart meter theft detection")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=s.model_dir,
        help=f"model registry directory (default: {s.model_dir})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="fit a model on a reference window and register it")
    _data_args(p, s)
    _train_args(p, s)
    p.add_argument("--no-activate", action="store_true", help="register without activating")

    p = sub.add_parser("score", help="score a file with a registered model (no refit)")
    _data_args(p, s)
    _score_args(p, s)
    p.add_argument("--model-version", default=None, help="model version (default: active)")

    p = sub.add_parser("run", help="legacy main.py behaviour: train on --data then score it")
    _data_args(p, s)
    _train_args(p, s)
    _score_args(p, s)
    p.add_argument(
        "--save-models", action="store_true", help="register (and activate) the fitted model"
    )

    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--host", default=s.host)
    p.add_argument("--port", type=int, default=s.port)
    p.add_argument("--reload", action="store_true")

    sub.add_parser("worker", help="run an RQ worker consuming scoring jobs")

    p = sub.add_parser("models", help="list or activate registered models")
    p.add_argument("--activate", metavar="VERSION", default=None)
    return parser


def _load(args: argparse.Namespace, s: Settings) -> pd.DataFrame:
    from gridpulse.data.sources import load_hourly

    return load_hourly(
        args.data,
        source=args.source,
        n_meters=args.meters,
        chunksize=args.chunksize,
        seed=s.synthetic_seed,
    )


def _train(args: argparse.Namespace, s: Settings, df: pd.DataFrame) -> ModelBundle:
    from gridpulse.model.train import TrainParams, train

    params = TrainParams(
        n_estimators=args.n_estimators,
        contamination=args.contamination,
        pca_variance=args.pca_variance,
        random_state=s.random_state,
        use_gpu=s.use_gpu,
    )
    return train(df, params)


def write_outputs(result: pd.DataFrame, output: str, alerts: str, threshold: float) -> None:
    """Write the full result (Parquet or CSV by extension) and the alerts CSV export."""
    out = Path(output)
    if out.suffix.lower() == ".parquet":
        result.to_parquet(out)
    else:
        result.to_csv(out, float_format="%.4f")
    flagged = result[result["Final_Risk_Score"] >= threshold]
    flagged.to_csv(alerts, float_format="%.4f")
    logger.info(
        "outputs written",
        extra={
            "output": str(out),
            "alerts": alerts,
            "rows": len(result),
            "alert_rows": len(flagged),
        },
    )


def _score_and_write(
    args: argparse.Namespace, s: Settings, df: pd.DataFrame, bundle: ModelBundle
) -> None:
    from gridpulse.model.score import score
    from gridpulse.scoring.summary import build_summary

    result = score(
        df,
        bundle,
        threshold=args.threshold,
        if_weight=s.if_weight,
        rule_weight=s.rule_weight,
        rule_weights=s.rule_weights,
    )
    write_outputs(result, args.output, args.alerts, args.threshold)
    summary = build_summary(result, args.threshold)
    keys = (
        "total_records",
        "total_flagged",
        "flag_rate_pct",
        "n_high_risk_meters",
        "max_final_score",
    )
    logger.info("summary", extra={k: summary[k] for k in keys})


def main(argv: Sequence[str] | None = None) -> int:
    s = get_settings()
    args = build_parser(s).parse_args(argv)
    configure_logging(s.log_level, s.log_json)
    t0 = time.perf_counter()

    from gridpulse.model.registry import ModelRegistry

    registry = ModelRegistry(args.model_dir)

    if args.command == "train":
        version = registry.save(_train(args, s, _load(args, s)), activate=not args.no_activate)
        print(version)
    elif args.command == "score":
        version, bundle = registry.load(args.model_version)
        logger.info("model loaded", extra={"version": version})
        _score_and_write(args, s, _load(args, s), bundle)
    elif args.command == "run":
        df = _load(args, s)
        bundle = _train(args, s, df)
        if args.save_models:
            registry.save(bundle)
        _score_and_write(args, s, df, bundle)
    elif args.command == "serve":
        import uvicorn

        uvicorn.run(
            "gridpulse.api.main:create_app",
            factory=True,
            host=args.host,
            port=args.port,
            reload=args.reload,
            log_config=None,
        )
    elif args.command == "worker":
        from gridpulse.worker.tasks import run_worker

        run_worker(s)
    elif args.command == "models":
        if args.activate:
            registry.set_active(args.activate)
        active = registry.active_version()
        for v in registry.list_versions():
            meta = registry.metadata(v)
            print(
                json.dumps(
                    {
                        "version": v,
                        "active": v == active,
                        "created_at": meta["created_at"],
                        "data_window": meta["data_window"],
                    }
                )
            )
    logger.info(
        "done", extra={"command": args.command, "elapsed_s": round(time.perf_counter() - t0, 2)}
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
