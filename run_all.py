"""One-command pipeline & Control Tower launcher for Celeris Automobili Industrial.

Usage:
  python run_all.py                  # default: --pipeline-only
  python run_all.py --pipeline-only --skip-clean --skip-anomalies
  python run_all.py --full           # run pipeline, then launch FastAPI + Vite dev server
"""
from __future__ import annotations

import argparse
import logging
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from src import anomalies, clean, config as cfg, forecast, summaries, validate_submission

log = logging.getLogger("celeris.run_all")


def _require_files(paths: list[Path], step_name: str) -> None:
    missing = [p for p in paths if not p.exists()]
    if missing:
        joined = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(f"[{step_name}] Expected output file(s) missing: {joined}")


def _run_step(name: str, skip: bool, expected: list[Path], fn) -> float:
    t0 = time.perf_counter()
    if skip:
        log.info("SKIP %s (--skip flag set); verifying existing outputs", name)
        _require_files(expected, name)
        dt = time.perf_counter() - t0
        log.info("OK   %s (reused existing outputs in %.2fs)", name, dt)
        return dt

    log.info("RUN  %s ...", name)
    fn()
    _require_files(expected, name)
    dt = time.perf_counter() - t0
    log.info("OK   %s completed in %.2fs", name, dt)
    return dt


def _print_final_report(timings: dict[str, float], val_res: dict) -> None:
    sub = pd.read_csv(cfg.SUBMISSION_CSV)
    bt = pd.read_parquet(cfg.BACKTEST_METRICS)
    ov = bt[(bt["origin"] == "ALL_FOLDS") & (bt["segment_type"] == "overall")][
        ["model", "wape", "bias", "pred_sum", "actual_sum"]
    ].sort_values("wape")

    print("\n" + "=" * 72)
    print("CELERIS DEMAND CONTROL TOWER — PIPELINE REPORT")
    print("=" * 72)
    print("Step timings (s):")
    for k, v in timings.items():
        print(f"  - {k:<24s}: {v:6.2f}s")
    print(f"\nSubmission: {cfg.SUBMISSION_CSV}")
    print(f"  Rows       : {val_res['rows']:,}")
    print(f"  Date range : {sub['Date'].min()} .. {sub['Date'].max()} ({val_res['months']} months)")
    print(f"  Total units: {val_res['total_units_forecast']:,} (P10={val_res.get('p10_total', 0):,}, P90={val_res.get('p90_total', 0):,})")

    print("\nBacktest WAPE & Bias (ALL_FOLDS overall):")
    print(ov.to_string(index=False))

    print("\nKey Outputs:")
    all_outputs = [
        cfg.TRAIN_CLEAN,
        cfg.MACRO_CLEAN,
        cfg.TEST_CLEAN,
        cfg.SKU_MASTER_CLEAN,
        cfg.EVENTS_CLEAN,
        cfg.STOCKOUTS_CLEAN,
        cfg.PRICE_TABLE,
        cfg.TRAIN_UNCONSTRAINED,
        cfg.ANOMALY_REGISTER,
        cfg.FORECAST_PARQUET,
        cfg.SUBMISSION_CSV,
        cfg.BACKTEST_METRICS,
        cfg.HIERARCHY_RECONCILIATION,
        cfg.DQ_REPORT,
        *summaries.SUMMARY_OUTPUTS,
    ]
    for p in all_outputs:
        rel = p.relative_to(cfg.ROOT) if p.is_relative_to(cfg.ROOT) else p
        print(f"  - {rel}")
    print("=" * 72 + "\n")


def _launch_servers(backend_port: int, frontend_port: int) -> int:
    backend_file = cfg.ROOT / "backend" / "main.py"
    frontend_dir = cfg.ROOT / "frontend"
    if not backend_file.exists():
        log.error("Cannot start backend: %s does not exist yet (complete Stage 5 first).", backend_file)
        return 1
    if not (frontend_dir / "package.json").exists():
        log.error("Cannot start frontend: %s/package.json does not exist yet (complete Stage 6 first).", frontend_dir)
        return 1

    npm_bin = shutil.which("npm")
    if npm_bin is None:
        log.error("`npm` executable not found in PATH.")
        return 1

    procs: list[subprocess.Popen] = []

    def _shutdown(*_) -> None:
        log.info("Shutting down backend and frontend subprocesses...")
        for p in procs:
            if p.poll() is None:
                p.terminate()
        deadline = time.time() + 5.0
        for p in procs:
            if p.poll() is None:
                rem = max(0.2, deadline - time.time())
                try:
                    p.wait(timeout=rem)
                except subprocess.TimeoutExpired:
                    p.kill()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    log.info("Starting FastAPI backend on http://127.0.0.1:%d", backend_port)
    be_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(backend_port)],
        cwd=str(cfg.ROOT),
    )
    procs.append(be_proc)

    log.info("Starting Vite frontend on http://127.0.0.1:%d", frontend_port)
    fe_proc = subprocess.Popen(
        [npm_bin, "run", "dev", "--", "--port", str(frontend_port)],
        cwd=str(frontend_dir),
    )
    procs.append(fe_proc)

    log.info("Control Tower running. Press Ctrl+C to stop.")
    try:
        while True:
            if be_proc.poll() is not None:
                log.error("Backend exited unexpectedly with code %s", be_proc.returncode)
                _shutdown()
                return be_proc.returncode or 1
            if fe_proc.poll() is not None:
                log.error("Frontend exited unexpectedly with code %s", fe_proc.returncode)
                _shutdown()
                return fe_proc.returncode or 1
            time.sleep(1.0)
    except KeyboardInterrupt:
        _shutdown()
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Celeris Demand Control Tower runner")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pipeline-only", action="store_true", help="Run batch pipeline only (default)")
    mode.add_argument("--full", action="store_true", help="Run pipeline, then start FastAPI + Vite dev server")
    parser.add_argument("--skip-clean", action="store_true", help="Reuse existing outputs/cleaned/ artefacts")
    parser.add_argument("--skip-anomalies", action="store_true", help="Reuse existing train_unconstrained & anomaly_register")
    parser.add_argument("--skip-forecast", action="store_true", help="Reuse existing forecast & submission outputs")
    parser.add_argument("--backend-port", type=int, default=8000, help="Uvicorn port for --full mode")
    parser.add_argument("--frontend-port", type=int, default=5173, help="Vite dev server port for --full mode")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args(argv)
    t_all = time.perf_counter()
    timings: dict[str, float] = {}

    try:
        timings["1_clean"] = _run_step(
            "Stage 1: clean",
            args.skip_clean,
            [cfg.TRAIN_CLEAN, cfg.MACRO_CLEAN, cfg.TEST_CLEAN, cfg.SKU_MASTER_CLEAN, cfg.EVENTS_CLEAN, cfg.STOCKOUTS_CLEAN, cfg.PRICE_TABLE, cfg.DQ_REPORT],
            lambda: clean.run(write=True),
        )
        timings["2_anomalies"] = _run_step(
            "Stage 2: anomalies",
            args.skip_anomalies,
            [cfg.TRAIN_UNCONSTRAINED, cfg.ANOMALY_REGISTER, cfg.DQ_REPORT],
            lambda: anomalies.run(write=True),
        )
        timings["3_forecast"] = _run_step(
            "Stage 3: forecast",
            args.skip_forecast,
            [cfg.FORECAST_PARQUET, cfg.SUBMISSION_CSV, cfg.BACKTEST_METRICS, cfg.HIERARCHY_RECONCILIATION],
            lambda: forecast.run_forecast_pipeline(write=True),
        )

        t_val = time.perf_counter()
        log.info("RUN  Stage 3b: validate_submission ...")
        val_res = validate_submission.validate(cfg.SUBMISSION_CSV, cfg.TEST_CSV, cfg.FORECAST_PARQUET, cfg.SKU_MASTER_CLEAN)
        timings["3b_validate_submission"] = time.perf_counter() - t_val
        log.info("OK   Stage 3b: validate_submission completed in %.2fs", timings["3b_validate_submission"])

        timings["4_summaries"] = _run_step(
            "Stage 4: summaries",
            False,
            summaries.SUMMARY_OUTPUTS,
            lambda: summaries.run(write=True),
        )
    except Exception as exc:
        log.error("Pipeline failed: %s", exc)
        return 1

    timings["TOTAL_PIPELINE"] = time.perf_counter() - t_all
    _print_final_report(timings, val_res)

    if args.full:
        return _launch_servers(args.backend_port, args.frontend_port)
    return 0


if __name__ == "__main__":
    sys.exit(main())