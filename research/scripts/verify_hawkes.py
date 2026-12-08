#!/usr/bin/env python3
"""Independent statistical & determinism verification of the simulator's Hawkes order flow."""

from __future__ import annotations

import csv
import hashlib
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml


def resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def find_simulator_exe(repo_root: Path) -> Path:
    for candidate in (
        repo_root / "build" / "hft_sim.exe",
        repo_root / "build" / "hft_sim",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Compiled simulator binary not found in build/")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_arrival_timestamps_sec(csv_path: Path) -> np.ndarray:
    timestamps = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            timestamps.append(float(row["timestamp_ns"]) / 1e9)
    return np.asarray(timestamps, dtype=np.float64)


def compute_fano_factor(timestamps_sec: np.ndarray, duration_sec: float, bin_width_sec: float = 0.05) -> float:
    n_bins = max(10, int(round(duration_sec / bin_width_sec)))
    counts, _ = np.histogram(timestamps_sec, bins=n_bins, range=(0.0, duration_sec))
    mean = float(np.mean(counts))
    var = float(np.var(counts, ddof=1))
    return var / mean if mean > 0.0 else 0.0


def theoretical_hawkes_stationary_rate(cfg: dict, include_toxic_regime: bool) -> tuple[float, np.ndarray]:
    hawkes = cfg["hawkes"]
    mu = np.asarray(hawkes["mu"], dtype=np.float64)
    alpha = np.asarray(hawkes["alpha"], dtype=np.float64)
    beta = np.asarray(hawkes["beta"], dtype=np.float64)
    G = alpha / beta
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(G))))
    if spectral_radius >= 1.0:
        raise ValueError(f"Unstable Hawkes branching matrix: spectral radius {spectral_radius:.4f} >= 1")

    mu_eff = mu.copy()
    if include_toxic_regime and cfg.get("toxic_flow", {}).get("enabled", False):
        tf = cfg["toxic_flow"]
        p_norm = tf["mean_normal_duration_ms"] / (tf["mean_normal_duration_ms"] + tf["mean_toxic_duration_ms"])
        p_tox = 1.0 - p_norm
        p_buy = tf.get("toxic_buy_prob", 0.5)
        mult = tf["toxic_intensity_multiplier"]
        mult_buy = np.array([1.5, 0.7, mult, 0.5], dtype=np.float64)
        mult_sell = np.array([0.7, 1.5, 0.5, mult], dtype=np.float64)
        avg_mult = p_norm * np.ones(4) + p_tox * (p_buy * mult_buy + (1.0 - p_buy) * mult_sell)
        mu_eff = mu * avg_mult

    inv_i_minus_g = np.linalg.inv(np.eye(4) - G)
    lambda_inf = inv_i_minus_g @ mu_eff
    return float(np.sum(lambda_inf)), lambda_inf


def main() -> int:
    repo_root = resolve_repo_root()
    sim_exe = find_simulator_exe(repo_root)
    cfg_path = repo_root / "configs" / "sim_config.yaml"
    arrivals_path = repo_root / "data" / "simulated" / "order_arrivals.csv"

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    duration_sec = float(cfg["simulation"]["duration_seconds"])
    timestamps_default = load_arrival_timestamps_sec(arrivals_path)
    emp_rate_default = len(timestamps_default) / duration_sec
    fano_default = compute_fano_factor(timestamps_default, duration_sec, bin_width_sec=0.05)
    theo_rate_with_toxic, _ = theoretical_hawkes_stationary_rate(cfg, include_toxic_regime=True)

    print("=== 1. Default Config (data/simulated/order_arrivals.csv) ===")
    print(f"  Arrivals Count           : {len(timestamps_default)}")
    print(f"  Empirical Arrival Rate   : {emp_rate_default:.2f} orders/sec")
    print(f"  Theoretical Rate (Regime): {theo_rate_with_toxic:.2f} orders/sec")
    print(f"  Fano Factor (50ms bins)  : {fano_default:.4f} (must be > 1.0)")

    assert fano_default > 1.0, f"Expected overdispersed Hawkes Fano factor > 1.0, got {fano_default:.4f}"

    # 2. Pure stationary Hawkes check (60s, toxic_flow disabled -> exact lambda_inf = (I - G)^-1 * mu)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        pure_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        pure_cfg["simulation"]["duration_seconds"] = 60.0
        pure_cfg["toxic_flow"]["enabled"] = False
        pure_cfg_path = tmp_path / "pure_hawkes.yaml"
        pure_cfg_path.write_text(yaml.safe_dump(pure_cfg, sort_keys=False), encoding="utf-8")

        pure_out = tmp_path / "pure_out"
        res = subprocess.run(
            [str(sim_exe), "--config", str(pure_cfg_path), "--output", str(pure_out)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Simulator failed ({res.returncode}): {res.stderr}\n{res.stdout}")
        pure_ts = load_arrival_timestamps_sec(pure_out / "order_arrivals.csv")
        emp_pure_rate = len(pure_ts) / 60.0
        fano_pure = compute_fano_factor(pure_ts, 60.0, bin_width_sec=0.05)
        theo_pure_rate, theo_vec = theoretical_hawkes_stationary_rate(pure_cfg, include_toxic_regime=False)
        rel_err = abs(emp_pure_rate - theo_pure_rate) / theo_pure_rate

        print("=== 2. Pure Stationary Hawkes Verification (60s, toxic_flow=false) ===")
        print(f"  Arrivals Count           : {len(pure_ts)}")
        print(f"  Empirical Arrival Rate   : {emp_pure_rate:.2f} orders/sec")
        print(f"  Theoretical (I-G)^-1*mu  : {theo_pure_rate:.2f} orders/sec (rel_err={rel_err*100:.2f}%)")
        print(f"  Per-dim Theoretical      : {[round(float(x), 2) for x in theo_vec]}")
        print(f"  Fano Factor (50ms bins)  : {fano_pure:.4f} (must be > 1.0)")

        assert fano_pure > 1.05, f"Expected pure Hawkes Fano factor > 1.05, got {fano_pure:.4f}"
        assert rel_err < 0.05, f"Empirical rate {emp_pure_rate:.2f} deviates >5% from theoretical {theo_pure_rate:.2f}"

        # 3. Byte-for-byte determinism check across two independent simulator runs with same seed
        run_a = tmp_path / "run_a"
        run_b = tmp_path / "run_b"
        for out_dir in (run_a, run_b):
            subprocess.run(
                [str(sim_exe), "--config", str(cfg_path), "--output", str(out_dir), "--seed", "42"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

        print("=== 3. Byte-for-Byte Determinism Verification (seed=42) ===")
        deterministic_files = ("order_arrivals.csv", "trades.csv", "l2_snapshots.csv", "strategy_metrics.csv")
        for fname in deterministic_files:
            ha = sha256_file(run_a / fname)
            hb = sha256_file(run_b / fname)
            print(f"  {fname:<22} : sha256={ha[:16]}... == {hb[:16]}... -> {'MATCH' if ha == hb else 'MISMATCH'}")
            assert ha == hb, f"Determinism failure in {fname}: {ha} != {hb}"

    print("[PASS] verify_hawkes.py: all clustering, stationary-rate, and determinism checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
