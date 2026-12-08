#!/usr/bin/env python3
"""Exact O(N) Maximum Likelihood Estimation (MLE) calibrator for univariate & multivariate Hawkes processes."""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import check_grad, minimize
import yaml


def resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def find_simulator_exe(repo_root: Path) -> Path:
    for candidate in (
        repo_root / "build" / "hft_sim.exe",
        repo_root / "build" / "hft_sim",
        repo_root / "build" / "Release" / "hft_sim.exe",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Compiled simulator binary not found in build/")


def load_arrivals(csv_path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    timestamps = []
    dims = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        has_dim = reader.fieldnames is not None and "dimension" in reader.fieldnames
        for row in reader:
            ts_ns = float(row["timestamp_ns"])
            timestamps.append(ts_ns / 1e9)
            dims.append(int(row["dimension"]) if has_dim else 0)
    ts = np.asarray(timestamps, dtype=np.float64)
    d = np.asarray(dims, dtype=np.int64)
    order = np.argsort(ts, kind="mergesort")
    ts = ts[order]
    d = d[order]
    horizon = float(ts[-1]) if len(ts) > 0 else 0.0
    return ts, d, horizon


def row_neg_loglik_and_grad(
    theta: np.ndarray,
    timestamps: np.ndarray,
    dims: np.ndarray,
    target_dim: int,
    num_dims: int,
    horizon: float,
) -> tuple[float, np.ndarray]:
    """
    Exact O(N) negative log-likelihood and analytical gradient for target dimension i
    with parameters theta = [mu_i, alpha_{i,0}, ..., alpha_{i,D-1}, beta_i].
    """
    mu = float(theta[0])
    alphas = theta[1 : 1 + num_dims]
    beta = float(theta[1 + num_dims])

    if mu <= 1e-12 or beta <= 1e-12 or np.any(alphas < 0.0):
        return 1e18, np.zeros_like(theta)

    s = np.zeros(num_dims, dtype=np.float64)
    ds_dbeta = np.zeros(num_dims, dtype=np.float64)

    ll = 0.0
    grad_mu = 0.0
    grad_alphas = np.zeros(num_dims, dtype=np.float64)
    grad_beta = 0.0

    ts_list = timestamps.tolist()
    dim_list = dims.tolist()
    alpha_list = alphas.tolist()
    n = len(ts_list)

    prev_t = 0.0
    for k in range(n):
        t_k = ts_list[k]
        d_k = dim_list[k]
        if k > 0:
            dt = t_k - prev_t
            if dt > 0.0:
                decay = math.exp(-beta * dt)
                for j in range(num_dims):
                    s_j = s[j]
                    ds_j = ds_dbeta[j]
                    ds_dbeta[j] = decay * (ds_j - dt * s_j)
                    s[j] = decay * s_j

        if d_k == target_dim:
            lam = mu
            for j in range(num_dims):
                lam += alpha_list[j] * s[j]
            if lam <= 1e-15:
                return 1e18, np.zeros_like(theta)
            inv_lam = 1.0 / lam
            ll += math.log(lam)
            grad_mu += inv_lam
            dlam_dbeta = 0.0
            for j in range(num_dims):
                grad_alphas[j] += s[j] * inv_lam
                dlam_dbeta += alpha_list[j] * ds_dbeta[j]
            grad_beta += dlam_dbeta * inv_lam

        s[d_k] += 1.0
        prev_t = t_k

    # Vectorized compensator and exact derivatives
    ll -= mu * horizon
    grad_mu -= horizon

    rem = horizon - timestamps
    exp_rem = np.exp(-beta * rem)
    one_minus_exp = 1.0 - exp_rem
    d_one_minus_exp = rem * exp_rem

    for j in range(num_dims):
        mask = dims == j
        if not np.any(mask):
            continue
        c_j = float(np.sum(one_minus_exp[mask]))
        dc_j = float(np.sum(d_one_minus_exp[mask]))
        ll -= (alpha_list[j] / beta) * c_j
        grad_alphas[j] -= c_j / beta
        grad_beta -= alpha_list[j] * (dc_j / beta - c_j / (beta * beta))

    grad = np.empty_like(theta)
    grad[0] = -grad_mu
    grad[1 : 1 + num_dims] = -grad_alphas
    grad[1 + num_dims] = -grad_beta
    return -ll, grad


def prepare_sorted_inputs(
    timestamps: np.ndarray,
    dims: np.ndarray | None = None,
    horizon: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    ts = np.asarray(timestamps, dtype=np.float64)
    if ts.ndim != 1 or len(ts) == 0:
        raise ValueError("Hawkes calibration requires a non-empty 1D timestamp array")
    if not np.all(np.isfinite(ts)) or np.any(ts < 0.0):
        raise ValueError("Timestamps must be finite and non-negative")
    d = np.zeros(len(ts), dtype=np.int64) if dims is None else np.asarray(dims, dtype=np.int64)
    if len(d) != len(ts):
        raise ValueError("Timestamps and dims arrays must have equal length")

    if len(ts) > 1 and np.any(np.diff(ts) < 0.0):
        order = np.argsort(ts, kind="mergesort")
        ts = ts[order]
        d = d[order]

    eff_horizon = float(ts[-1]) if horizon is None else float(horizon)
    if not math.isfinite(eff_horizon) or eff_horizon < float(ts[-1]):
        raise ValueError("Horizon must be finite and >= max(timestamps)")
    eff_horizon = max(eff_horizon, 1e-9)
    return ts, d, eff_horizon


def naive_o_n2_row_loglik(
    theta: np.ndarray,
    timestamps: np.ndarray,
    dims: np.ndarray,
    target_dim: int,
    num_dims: int,
    horizon: float,
) -> float:
    """Reference O(N^2) textbook Hawkes log-likelihood for cross-checking recursive O(N)."""
    mu = float(theta[0])
    alphas = np.asarray(theta[1 : 1 + num_dims], dtype=np.float64)
    beta = float(theta[1 + num_dims])
    ll = 0.0
    n = len(timestamps)
    for k in range(n):
        if dims[k] == target_dim:
            lam = mu
            t_k = timestamps[k]
            for m in range(k):
                lam += alphas[dims[m]] * math.exp(-beta * (t_k - timestamps[m]))
            ll += math.log(lam)
    ll -= mu * horizon
    for m in range(n):
        ll -= (alphas[dims[m]] / beta) * (1.0 - math.exp(-beta * (horizon - timestamps[m])))
    return ll


def fit_hawkes_row(
    timestamps: np.ndarray,
    dims: np.ndarray,
    target_dim: int,
    num_dims: int,
    horizon: float,
    beta_init: float = 100.0,
) -> tuple[float, np.ndarray, float, float]:
    target_rate = max(1e-3, float(np.sum(dims == target_dim)) / max(horizon, 1e-9))
    b_init = max(1e-2, float(beta_init))
    x0 = np.empty(num_dims + 2, dtype=np.float64)
    x0[0] = max(1e-4, 0.35 * target_rate)
    x0[1 : 1 + num_dims] = 0.25 * b_init / num_dims
    x0[1 + num_dims] = b_init

    bounds = [(1e-6, None)] + [(0.0, None)] * num_dims + [(1e-3, 10000.0)]

    res = minimize(
        fun=row_neg_loglik_and_grad,
        x0=x0,
        args=(timestamps, dims, target_dim, num_dims, horizon),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-11, "gtol": 1e-8, "maxiter": 400},
    )
    mu_hat = float(res.x[0])
    alpha_hat = res.x[1 : 1 + num_dims].copy()
    beta_hat = float(res.x[1 + num_dims])
    return mu_hat, alpha_hat, beta_hat, float(-res.fun)


def calibrate_univariate(
    timestamps: np.ndarray,
    horizon: float,
    beta_init: float = 50.0,
) -> tuple[float, float, float, float]:
    ts, zeros, eff_horizon = prepare_sorted_inputs(timestamps, None, horizon)
    mu_hat, alpha_arr, beta_hat, ll = fit_hawkes_row(
        timestamps=ts,
        dims=zeros,
        target_dim=0,
        num_dims=1,
        horizon=eff_horizon,
        beta_init=beta_init,
    )
    return mu_hat, float(alpha_arr[0]), beta_hat, ll


def calibrate_multivariate(
    timestamps: np.ndarray,
    dims: np.ndarray,
    num_dims: int,
    horizon: float,
    beta_inits: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    ts, d, eff_horizon = prepare_sorted_inputs(timestamps, dims, horizon)
    mu_hat = np.zeros(num_dims, dtype=np.float64)
    alpha_hat = np.zeros((num_dims, num_dims), dtype=np.float64)
    beta_hat = np.zeros(num_dims, dtype=np.float64)
    total_ll = 0.0

    for i in range(num_dims):
        b0 = float(beta_inits[i]) if beta_inits is not None else 100.0
        m, a_row, b, ll_i = fit_hawkes_row(ts, d, i, num_dims, eff_horizon, beta_init=b0)
        mu_hat[i] = m
        alpha_hat[i, :] = a_row
        beta_hat[i] = b
        total_ll += ll_i

    return mu_hat, alpha_hat, beta_hat, total_ll


def simulate_univariate_ogata(mu: float, alpha: float, beta: float, horizon: float, seed: int = 123) -> np.ndarray:
    """Reference exact Ogata thinning univariate Hawkes sample for recovery verification."""
    rng = np.random.default_rng(seed)
    t = 0.0
    r = 0.0
    events = []
    while True:
        upper = mu + r
        dt = rng.exponential(1.0 / upper)
        t_cand = t + dt
        if t_cand > horizon:
            break
        r_cand = r * math.exp(-beta * dt)
        lam = mu + r_cand
        if rng.uniform() * upper <= lam:
            events.append(t_cand)
            r = r_cand + alpha
        else:
            r = r_cand
        t = t_cand
    return np.asarray(events, dtype=np.float64)


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate Hawkes parameters via exact O(N) MLE.")
    parser.add_argument("--csv", type=Path, default=None, help="Path to order_arrivals.csv")
    parser.add_argument("--config", type=Path, default=None, help="Path to sim_config.yaml")
    parser.add_argument("--stationary-seconds", type=float, default=120.0,
                        help="Duration (s) for stationary parameter recovery simulation")
    parser.add_argument("--skip-recovery", action="store_true",
                        help="Only calibrate on --csv without running stationary recovery check")
    args = parser.parse_args()

    repo_root = resolve_repo_root()
    cfg_path = args.config or (repo_root / "configs" / "sim_config.yaml")
    csv_path = args.csv or (repo_root / "data" / "simulated" / "order_arrivals.csv")

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    gt_mu = np.asarray(cfg["hawkes"]["mu"], dtype=np.float64)
    gt_alpha = np.asarray(cfg["hawkes"]["alpha"], dtype=np.float64)
    gt_beta = np.asarray(cfg["hawkes"]["beta"], dtype=np.float64)
    gt_beta_row = np.mean(gt_beta, axis=1)
    gt_g = gt_alpha / gt_beta
    gt_rho = float(np.max(np.abs(np.linalg.eigvals(gt_g))))
    gt_lambda_inf = np.linalg.inv(np.eye(4) - gt_g) @ gt_mu

    # 1. Calibrate on existing data/simulated/order_arrivals.csv
    if csv_path.exists():
        ts, dims, horizon = load_arrivals(csv_path)
        if len(ts) == 0:
            raise ValueError(f"Arrivals CSV {csv_path} contains zero rows")
        n_chk = min(len(ts), 200)
        chk_horizon = float(ts[n_chk - 1])
        # Verify analytical gradient and O(N) vs naive O(N^2) log-likelihood on subset
        test_theta = np.array([gt_mu[0], gt_alpha[0, 0], gt_alpha[0, 1], gt_alpha[0, 2], gt_alpha[0, 3], gt_beta_row[0]])
        neg_ll_fast, analytical_g = row_neg_loglik_and_grad(test_theta, ts[:n_chk], dims[:n_chk], 0, 4, chk_horizon)
        ll_naive = naive_o_n2_row_loglik(test_theta, ts[:n_chk], dims[:n_chk], 0, 4, chk_horizon)
        ll_diff = abs((-neg_ll_fast) - ll_naive)
        assert ll_diff < 1e-9, f"O(N) vs O(N^2) log-likelihood mismatch: {ll_diff}"

        grad_err = check_grad(
            lambda x: row_neg_loglik_and_grad(x, ts[:n_chk], dims[:n_chk], 0, 4, chk_horizon)[0],
            lambda x: row_neg_loglik_and_grad(x, ts[:n_chk], dims[:n_chk], 0, 4, chk_horizon)[1],
            test_theta,
            epsilon=1e-6,
        )
        rel_grad_err = grad_err / max(1.0, float(np.linalg.norm(analytical_g)))
        assert rel_grad_err < 1e-5, f"Analytical gradient mismatch: abs={grad_err}, rel={rel_grad_err}"

        mu_hat, alpha_hat, beta_hat, total_ll = calibrate_multivariate(ts, dims, 4, horizon, beta_inits=gt_beta_row)
        g_hat = alpha_hat / beta_hat[:, None]
        rho_hat = float(np.max(np.abs(np.linalg.eigvals(g_hat))))

        u_mu, u_alpha, u_beta, u_ll = calibrate_univariate(ts, horizon, beta_init=120.0)

        print(f"=== 1. Live Simulator Data Calibration ({csv_path.name}, N={len(ts)}, T={horizon:.2f}s) ===")
        print(f"  O(N) vs O(N^2) LogLik Error     : {ll_diff:.3e}")
        print(f"  Analytical Gradient Check Error : abs={grad_err:.3e}, rel={rel_grad_err:.3e}")
        print(f"  4D Log-Likelihood               : {total_ll:.2f}")
        print(f"  4D MLE mu_hat                   : {[round(float(x), 2) for x in mu_hat]}")
        print(f"  4D MLE beta_hat                 : {[round(float(x), 2) for x in beta_hat]}")
        print(f"  4D MLE Spectral Radius rho(G)   : {rho_hat:.4f} (config normal={gt_rho:.4f})")
        print(f"  1D Aggregate MLE (mu, alpha, beta, alpha/beta) : "
              f"({u_mu:.2f}, {u_alpha:.2f}, {u_beta:.2f}, {u_alpha/u_beta:.4f}), ll={u_ll:.2f}")

    if args.skip_recovery:
        return 0

    # 2. Stationary Parameter Recovery Verification
    # A) Univariate recovery check (mu=15.0, alpha=30.0, beta=50.0, T=300s)
    uni_gt = (15.0, 30.0, 50.0)
    uni_ts = simulate_univariate_ogata(*uni_gt, horizon=300.0, seed=77)
    u_mu_r, u_alpha_r, u_beta_r, _ = calibrate_univariate(uni_ts, horizon=300.0, beta_init=45.0)
    u_br_gt = uni_gt[1] / uni_gt[2]
    u_br_hat = u_alpha_r / u_beta_r
    print(f"\n=== 2A. Univariate Hawkes MLE Recovery (T=300s, N={len(uni_ts)}) ===")
    print(f"  mu    : true={uni_gt[0]:.2f}, est={u_mu_r:.2f} (rel_err={abs(u_mu_r-uni_gt[0])/uni_gt[0]*100:.2f}%)")
    print(f"  alpha : true={uni_gt[1]:.2f}, est={u_alpha_r:.2f} (rel_err={abs(u_alpha_r-uni_gt[1])/uni_gt[1]*100:.2f}%)")
    print(f"  beta  : true={uni_gt[2]:.2f}, est={u_beta_r:.2f} (rel_err={abs(u_beta_r-uni_gt[2])/uni_gt[2]*100:.2f}%)")
    print(f"  ratio : true={u_br_gt:.4f}, est={u_br_hat:.4f} (rel_err={abs(u_br_hat-u_br_gt)/u_br_gt*100:.2f}%)")

    assert abs(u_mu_r - uni_gt[0]) / uni_gt[0] < 0.08
    assert abs(u_br_hat - u_br_gt) / u_br_gt < 0.08

    # B) 4D Multivariate simulator recovery check (stationary regime: toxic_flow=false)
    sim_exe = find_simulator_exe(repo_root)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        stat_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        stat_cfg["simulation"]["duration_seconds"] = float(args.stationary_seconds)
        stat_cfg["toxic_flow"]["enabled"] = False
        stat_cfg_path = tmp / "stationary.yaml"
        stat_out = tmp / "out"
        stat_cfg_path.write_text(yaml.safe_dump(stat_cfg, sort_keys=False), encoding="utf-8")

        subprocess.run(
            [str(sim_exe), "--config", str(stat_cfg_path), "--output", str(stat_out)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        st_ts, st_dims, st_horizon = load_arrivals(stat_out / "order_arrivals.csv")
        st_mu, st_alpha, st_beta, _ = calibrate_multivariate(st_ts, st_dims, 4, st_horizon, beta_inits=gt_beta_row)
        st_g = st_alpha / st_beta[:, None]
        st_rho = float(np.max(np.abs(np.linalg.eigvals(st_g))))
        st_lambda_inf = np.linalg.inv(np.eye(4) - st_g) @ st_mu

        dim_names = ["BuyLimit", "SellLimit", "BuyMarket", "SellMarket"]
        print(f"\n=== 2B. 4D Simulator Stationary Hawkes MLE Recovery (T={st_horizon:.1f}s, N={len(st_ts)}) ===")
        print(f"  {'Dim':<12} {'mu_true':>8} {'mu_hat':>8} {'rel_err':>8} | {'beta_true':>9} {'beta_hat':>9} | {'lam_true':>8} {'lam_hat':>8}")
        for i, name in enumerate(dim_names):
            mu_err = abs(st_mu[i] - gt_mu[i]) / gt_mu[i] * 100.0
            print(
                f"  {name:<12} {gt_mu[i]:8.2f} {st_mu[i]:8.2f} {mu_err:7.2f}% | "
                f"{gt_beta_row[i]:9.2f} {st_beta[i]:9.2f} | "
                f"{gt_lambda_inf[i]:8.2f} {st_lambda_inf[i]:8.2f}"
            )
        rho_err = abs(st_rho - gt_rho) / gt_rho * 100.0
        tot_rate_err = abs(np.sum(st_lambda_inf) - np.sum(gt_lambda_inf)) / np.sum(gt_lambda_inf) * 100.0
        print(f"  Branching Spectral Radius rho(G) : true={gt_rho:.4f}, est={st_rho:.4f} (rel_err={rho_err:.2f}%)")
        print(f"  Total Stationary Intensity       : true={np.sum(gt_lambda_inf):.2f}, est={np.sum(st_lambda_inf):.2f} (rel_err={tot_rate_err:.2f}%)")

        assert np.all(np.abs(st_mu - gt_mu) / gt_mu < 0.15), "Recovered baseline mu deviated >15% from config"
        assert rho_err < 10.0, f"Recovered spectral radius deviated >10% ({rho_err:.2f}%)"
        assert tot_rate_err < 2.0, f"Recovered stationary intensity deviated >2% ({tot_rate_err:.2f}%)"

    print("\n[PASS] calibrate_hawkes_mle.py: O(N) gradient verified and parameters recovered.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
