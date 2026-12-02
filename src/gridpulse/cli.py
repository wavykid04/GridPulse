"""Command line interface.

``gridpulse ingest|train|score|evaluate|serve|worker|models|detectors``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from gridpulse.config import Settings, get_settings
from gridpulse.logging import configure_logging

logger = logging.getLogger("gridpulse.cli")


def _data_args(p: argparse.ArgumentParser, s: Settings) -> None:
    p.add_argument(
        "--data",
        default=None,
        help="input file: CEEW CSV, per-meter CSV/Parquet, or the ingest cache "
        "(default: the CEEW cache under GRIDPULSE_DATA_DIR)",
    )
    p.add_argument(
        "--source",
        choices=["ceew", "meters"],
        default="meters",
        help="input format of --data (the ingest cache is detected automatically)",
    )
    p.add_argument("--start", default=None, help="first day to use (YYYY-MM-DD)")
    p.add_argument("--end", default=None, help="day after the last day to use (YYYY-MM-DD)")


def _score_args(p: argparse.ArgumentParser, s: Settings) -> None:
    p.add_argument(
        "--threshold",
        type=float,
        default=s.alert_threshold,
        help=f"alert threshold for Final_Risk_Score (default: {s.alert_threshold})",
    )
    p.add_argument(
        "--output", default="gridpulse_scores.csv", help="full output path; .parquet or .csv"
    )
    p.add_argument("--alerts", default="high_risk_alerts.csv", help="alerts-only CSV export")


def build_parser(s: Settings) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gridpulse", description="Smart-meter theft detection")
    parser.add_argument("--model-dir", type=Path, default=s.model_dir)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="convert raw CEEW CSVs to the half-hourly Parquet cache")
    p.add_argument("--raw-dir", type=Path, default=s.ceew_raw_dir)
    p.add_argument("--data-dir", type=Path, default=s.data_dir)
    p.add_argument("--force", action="store_true", help="rebuild even if the cache exists")

    p = sub.add_parser("train", help="fit a detector on a reference window and register it")
    _data_args(p, s)
    p.add_argument("--detector", default=s.detector, help=f"detector (default: {s.detector})")
    p.add_argument("--no-activate", action="store_true", help="register without activating")

    p = sub.add_parser("score", help="score a file with a registered model (no refit)")
    _data_args(p, s)
    _score_args(p, s)
    p.add_argument("--model-version", default=None, help="model version (default: active)")

    p = sub.add_parser("evaluate", help="injected-theft evaluation on the CEEW cache")
    p.add_argument("--data", default=None, help="CEEW cache (default: under GRIDPULSE_DATA_DIR)")
    p.add_argument("--seeds", type=int, default=5, help="number of seeds 0..N-1 (default: 5)")
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--detectors", default=None, help="comma-separated subset (default: all)")
    p.add_argument("--max-meters", type=int, default=None, help="subsample meters for speed")

    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--host", default=s.host)
    p.add_argument("--port", type=int, default=s.port)
    p.add_argument("--reload", action="store_true")

    sub.add_parser("worker", help="run an RQ worker consuming scoring jobs")
    sub.add_parser("detectors", help="list registered detectors")

    p = sub.add_parser("models", help="list or activate registered models")
    p.add_argument("--activate", metavar="VERSION", default=None)
    return parser


def _cache_path(s: Settings) -> Path:
    from gridpulse.data.ceew import CACHE_NAME

    return s.data_dir / CACHE_NAME


def _load(args: argparse.Namespace, s: Settings):  # type: ignore[no-untyped-def]
    from gridpulse.data.sources import load_days

    path = Path(args.data) if args.data else _cache_path(s)
    days = load_days(path, source=args.source)
    start = pd.Timestamp(args.start) if args.start else None
    end = pd.Timestamp(args.end) if args.end else None
    return days.between(start, end) if (start is not None or end is not None) else days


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


def main(argv: Sequence[str] | None = None) -> int:
    s = get_settings()
    args = build_parser(s).parse_args(argv)
    configure_logging(s.log_level, s.log_json)
    t0 = time.perf_counter()

    from gridpulse.model.registry import ModelRegistry

    registry = ModelRegistry(args.model_dir)

    if args.command == "ingest":
        from gridpulse.data.ceew import ingest

        print(ingest(args.raw_dir, args.data_dir, force=args.force))
    elif args.command == "train":
        from gridpulse.model.train import train

        bundle = train(_load(args, s), detector=args.detector)
        print(registry.save(bundle, activate=not args.no_activate))
    elif args.command == "score":
        from gridpulse.model.score import score

        version, bundle = registry.load(args.model_version)
        logger.info("model loaded", extra={"version": version})
        result = score(_load(args, s), bundle, threshold=args.threshold)
        write_outputs(result, args.output, args.alerts, args.threshold)
    elif args.command == "evaluate":
        from gridpulse.eval.runner import EvalConfig, run_from_cache

        cfg = EvalConfig(seeds=tuple(range(args.seeds)), max_meters=args.max_meters)
        if args.detectors:
            cfg.detectors = tuple(d.strip() for d in args.detectors.split(",") if d.strip())
        cache = args.data or str(_cache_path(s))
        public = run_from_cache(cache, str(args.out), cfg)
        print(json.dumps({"best_detector": public["best_detector"], "out": str(args.out)}))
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
    elif args.command == "detectors":
        from gridpulse.detectors import create, registered

        for name in registered():
            print(f"{name:16s} {create(name).description}")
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
                        "detector": meta.get("detector"),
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
