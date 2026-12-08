#!/usr/bin/env python3
"""Red-team adversarial audit suite for Hawkes MLE, CLI handling, dashboard fallback, and SQL parity."""

from __future__ import annotations

import csv
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

import calibrate_hawkes_mle as mle
import dashboard


def find_simulator_exe() -> Path:
    for candidate in (
        REPO_ROOT / "build" / "hft_sim.exe",
        REPO_ROOT / "build" / "hft_sim",
        REPO_ROOT / "build" / "Release" / "hft_sim.exe",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Compiled simulator binary not found in build/")


def test_mle_numerical_stability() -> None:
    # 1. Exact O(N) vs naive O(N^2) cross-check on synthetic 2D sample (N ~ 200)
    rng = np.random.default_rng(2026)
    ts = np.cumsum(rng.exponential(0.02, size=200))
    dims = rng.integers(0, 2, size=200)
    horizon = float(ts[-1]) + 0.05
    theta = np.array([12.5, 18.0, 9.0, 45.0], dtype=np.float64)

    neg_ll_fast, grad = mle.row_neg_loglik_and_grad(theta, ts, dims, 0, 2, horizon)
    ll_naive = mle.naive_o_n2_row_loglik(theta, ts, dims, 0, 2, horizon)
    diff = abs((-neg_ll_fast) - ll_naive)
    assert diff < 1e-9, f"O(N) vs O(N^2) mismatch: {diff}"
    assert np.all(np.isfinite(grad)), f"Non-finite gradient: {grad}"

    # 2. Zero-delta (duplicate/identical timestamps) & unsorted timestamps
    ts_dup = np.array([0.05, 0.05, 0.05, 0.12, 0.12, 0.25, 0.40, 0.40, 0.55, 0.90], dtype=np.float64)
    ts_unsorted = ts_dup[[5, 0, 8, 1, 9, 2, 4, 3, 7, 6]]
    neg_ll_dup, grad_dup = mle.row_neg_loglik_and_grad(
        np.array([5.0, 10.0, 30.0]), ts_dup, np.zeros(len(ts_dup), dtype=np.int64), 0, 1, 1.0
    )
    assert math.isfinite(neg_ll_dup) and np.all(np.isfinite(grad_dup)), "NaN/inf on dt==0 timestamps"

    fit_sorted = mle.calibrate_univariate(ts_dup, horizon=1.0, beta_init=30.0)
    fit_unsorted = mle.calibrate_univariate(ts_unsorted, horizon=1.0, beta_init=30.0)
    for a, b in zip(fit_sorted, fit_unsorted):
        assert math.isfinite(a) and abs(a - b) < 1e-10, f"Sorted vs unsorted mismatch: {fit_sorted} vs {fit_unsorted}"

    # 3. Near-critical regime (rho = alpha / beta = 0.95) & slow decay (beta = 0.4)
    ts_crit = mle.simulate_univariate_ogata(mu=5.0, alpha=47.5, beta=50.0, horizon=100.0, seed=99)
    mu_c, alpha_c, beta_c, ll_c = mle.calibrate_univariate(ts_crit, horizon=100.0, beta_init=40.0)
    assert all(math.isfinite(x) for x in (mu_c, alpha_c, beta_c, ll_c)), "Non-finite MLE in near-critical regime"
    assert mu_c > 0.0 and alpha_c >= 0.0 and beta_c > 0.0, "Invalid negative parameter in near-critical MLE"
    assert 0.80 < (alpha_c / beta_c) < 1.05, f"Unexpected near-critical ratio: {alpha_c / beta_c}"

    ts_slow = mle.simulate_univariate_ogata(mu=2.0, alpha=0.2, beta=0.4, horizon=400.0, seed=55)
    mu_s, alpha_s, beta_s, ll_s = mle.calibrate_univariate(ts_slow, horizon=400.0, beta_init=0.5)
    assert 0.1 < beta_s < 1.0, f"Slow decay beta clamped incorrectly: {beta_s}"

    # 4. Small CSV (N=150 < 1000) via CLI --csv --skip-recovery
    with tempfile.TemporaryDirectory() as tmpdir:
        small_csv = Path(tmpdir) / "small_arrivals.csv"
        with small_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp_ns", "dimension", "order_type", "side", "price_ticks", "quantity", "is_toxic"])
            for k in range(150):
                writer.writerow([int(k * 1_000_000), k % 4, "LIMIT", "BUY", 10000, 10, "false"])
        res = subprocess.run(
            [sys.executable, str(SCRIPT_DIR / "calibrate_hawkes_mle.py"), "--csv", str(small_csv), "--skip-recovery"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert res.returncode == 0, f"Small CSV MLE failed: {res.stderr}"

    print(f"[PASS] MLE numerical audit (O(N)-O(N^2) diff={diff:.3e}, near-crit ratio={alpha_c/beta_c:.4f}, slow beta={beta_s:.3f})")


def test_cli_error_handling() -> None:
    sim_exe = find_simulator_exe()
    bad_invocations = [
        ["--unknown-flag"],
        ["--config", "does_not_exist_12345.yaml"],
        ["--seed", "not_a_number"],
        ["--seed", "42abc"],
        ["--duration", "-5.0"],
        ["--duration", "10abc"],
    ]
    for args in bad_invocations:
        res = subprocess.run([str(sim_exe), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert res.returncode != 0, f"Expected non-zero exit for args={args}"
        assert res.stderr.strip(), f"Expected clear error message on stderr for args={args}"
    print("[PASS] CLI error handling audit (all invalid flags/args exited cleanly with non-zero status)")


def test_dashboard_and_sql_audit() -> None:
    # 1. Verify SQL queries in upload_to_neon.py and dashboard.py contain zero f-string SQL interpolation
    for script_name in ("upload_to_neon.py", "dashboard.py"):
        src = (SCRIPT_DIR / script_name).read_text(encoding="utf-8")
        assert not re.search(r'cur\.execute(?:many)?\(\s*f["\']', src), f"f-string SQL detected in {script_name}"

    # 2. Verify dashboard handles missing files & empty CSVs cleanly
    with tempfile.TemporaryDirectory() as tmpdir:
        fake_root = Path(tmpdir)
        mode, runs, msg = dashboard.list_available_runs(fake_root)
        assert mode == "local" and runs == [], f"Unexpected response on empty repo: {(mode, runs, msg)}"

        sim_dir = fake_root / "data" / "simulated"
        sim_dir.mkdir(parents=True)
        (sim_dir / "run_summary.json").write_text(json.dumps({"run_id": "abc", "seed": 1, "final_pnl": 0.0}), encoding="utf-8")
        # Empty trades.csv (header only) and missing l2_snapshots.csv
        (sim_dir / "trades.csv").write_text("trade_id,timestamp_ns,price,price_ticks,quantity,aggressor_side,is_maker_fill,is_toxic\n", encoding="utf-8")
        summary, metrics, snapshots, trades = dashboard.load_local_telemetry(fake_root)
        assert summary["run_id"] == "abc" and metrics == [] and snapshots == [] and trades == []

    print("[PASS] Dashboard fallback & parameterized SQL audit")


def main() -> int:
    test_mle_numerical_stability()
    test_cli_error_handling()
    test_dashboard_and_sql_audit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
