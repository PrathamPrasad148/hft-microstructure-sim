#!/usr/bin/env python3
"""Generate publication-grade microstructure research plots in docs/images/."""

from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


def resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def find_simulator_exe(repo_root: Path) -> Path:
    for candidate in (repo_root / "build" / "hft_sim.exe", repo_root / "build" / "hft_sim"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Compiled simulator binary not found in build/. Build the project first.")


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAFAFA",
            "axes.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#D1D5DB",
        }
    )


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_hawkes_clustering(repo_root: Path, cfg: dict, out_dir: Path) -> None:
    arrivals = load_csv(repo_root / "data" / "simulated" / "order_arrivals.csv")
    ts_sec = np.array([float(r["timestamp_ns"]) / 1e9 for r in arrivals], dtype=np.float64)
    is_toxic = np.array([r["is_toxic"].lower() == "true" for r in arrivals], dtype=bool)
    duration_sec = float(cfg["simulation"]["duration_seconds"])

    bin_w = 0.05  # 50 ms bins
    n_bins = int(round(duration_sec / bin_w))
    edges = np.linspace(0.0, duration_sec, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    all_counts, _ = np.histogram(ts_sec, bins=edges)
    tox_counts, _ = np.histogram(ts_sec[is_toxic], bins=edges)
    all_rates = all_counts / bin_w
    tox_rates = tox_counts / bin_w

    mean_count = float(np.mean(all_counts))
    var_count = float(np.var(all_counts, ddof=1))
    fano_hawkes = var_count / mean_count
    emp_rate = len(ts_sec) / duration_sec

    # Matched-rate homogeneous Poisson reference for visual inter-arrival comparison
    rng = np.random.default_rng(42)
    poisson_inter = rng.exponential(scale=1.0 / emp_rate, size=len(ts_sec) - 1)
    hawkes_inter = np.diff(ts_sec)
    hawkes_inter = hawkes_inter[hawkes_inter > 0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.45, 1.0]})

    ax1.plot(centers, all_rates, color="#0F766E", linewidth=1.3, label="Total Order Arrival Rate (50ms bins)")
    ax1.fill_between(centers, 0.0, tox_rates, color="#DC2626", alpha=0.35, label="Toxic / Informed Flow Component")
    ax1.axhline(emp_rate, color="#1E293B", linestyle="--", linewidth=1.2, label=f"Mean Rate ({emp_rate:.1f} orders/s)")
    ax1.set_title("Multivariate Hawkes Arrival Intensity & Toxic Bursts")
    ax1.set_xlabel("Simulation Time (s)")
    ax1.set_ylabel("Arrival Intensity (orders / sec)")
    ax1.set_xlim(0.0, duration_sec)
    ax1.set_ylim(0.0, float(np.max(all_rates)) * 1.18)
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.text(
        0.02,
        0.92,
        f"Fano Factor (50ms): {fano_hawkes:.2f} (Poisson = 1.00)",
        transform=ax1.transAxes,
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#0F766E", alpha=0.9),
    )

    # Empirical CCDF of inter-arrival times (ms) on log-log / semi-log axes
    h_sorted = np.sort(hawkes_inter * 1000.0)
    p_sorted = np.sort(poisson_inter * 1000.0)
    ccdf_h = 1.0 - np.arange(1, len(h_sorted) + 1) / (len(h_sorted) + 1.0)
    ccdf_p = 1.0 - np.arange(1, len(p_sorted) + 1) / (len(p_sorted) + 1.0)

    ax2.semilogy(h_sorted, ccdf_h, color="#0F766E", linewidth=1.8, label="Simulated Hawkes (clustered)")
    ax2.semilogy(p_sorted, ccdf_p, color="#64748B", linestyle="--", linewidth=1.5, label="Equal-Rate Poisson")
    ax2.set_title("Inter-Arrival Tail & Burst Clustering (CCDF)")
    ax2.set_xlabel("Inter-Arrival Time (ms)")
    ax2.set_ylabel("P(Δt > x)  [log scale]")
    ax2.set_xlim(0.0, min(15.0, float(np.percentile(p_sorted, 99.7))))
    ax2.set_ylim(1e-3, 1.05)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "hawkes_clustering.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_mm_ablation(sim_exe: Path, base_cfg: dict, out_dir: Path) -> None:
    ablation_cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
    ablation_cfg["simulation"]["seed"] = 1337
    ablation_cfg["simulation"]["duration_seconds"] = 15.0
    ablation_cfg["toxic_flow"]["enabled"] = True
    ablation_cfg["toxic_flow"]["mean_normal_duration_ms"] = 250.0
    ablation_cfg["toxic_flow"]["mean_toxic_duration_ms"] = 250.0
    ablation_cfg["toxic_flow"]["toxic_intensity_multiplier"] = 7.0
    ablation_cfg["toxic_flow"]["toxic_price_jump_ticks"] = 4
    ablation_cfg["toxic_flow"]["toxic_buy_prob"] = 0.65
    ablation_cfg["strategy"]["gamma"] = 0.15
    ablation_cfg["strategy"]["kappa"] = 2.0
    ablation_cfg["strategy"]["sigma_ticks"] = 2.0
    ablation_cfg["strategy"]["horizon_seconds"] = 1.0
    ablation_cfg["strategy"]["max_inventory"] = 1000
    ablation_cfg["strategy"]["quote_size"] = 20

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        results = {}
        for label, skew in (("naive", False), ("aware", True)):
            run_cfg = yaml.safe_load(yaml.safe_dump(ablation_cfg))
            run_cfg["strategy"]["inventory_skew_enabled"] = skew
            cfg_file = tmp / f"{label}.yaml"
            out_sub = tmp / f"out_{label}"
            cfg_file.write_text(yaml.safe_dump(run_cfg, sort_keys=False), encoding="utf-8")
            subprocess.run(
                [str(sim_exe), "--config", str(cfg_file), "--output", str(out_sub)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            rows = load_csv(out_sub / "strategy_metrics.csv")
            results[label] = {
                "t": np.array([float(r["timestamp_ns"]) / 1e9 for r in rows]),
                "pnl": np.array([float(r["total_pnl"]) for r in rows]),
                "inv": np.array([float(r["inventory"]) for r in rows]),
                "net_markout": float(rows[-1]["net_markout"]),
            }

    n = results["naive"]
    a = results["aware"]
    var_n = float(np.var(n["inv"], ddof=1))
    var_a = float(np.var(a["inv"], ddof=1))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.0, 6.8), sharex=True)

    ax1.plot(a["t"], a["pnl"], color="#0F766E", linewidth=1.9,
             label=f"Inventory-Aware Avellaneda-Stoikov (Final PnL: ${a['pnl'][-1]:.2f}, Net Markout: ${a['net_markout']:.2f})")
    ax1.plot(n["t"], n["pnl"], color="#DC2626", linewidth=1.6, alpha=0.88,
             label=f"Naive Symmetric MM (Final PnL: ${n['pnl'][-1]:.2f}, Net Markout: ${n['net_markout']:.2f})")
    ax1.axhline(0.0, color="#64748B", linewidth=0.9, linestyle=":")
    ax1.set_title("High Toxic Flow Ablation: Naive Symmetric vs. Inventory-Aware Market Maker")
    ax1.set_ylabel("Cumulative PnL ($)")
    leg1 = ax1.legend(loc="upper left", fontsize=9)
    for txt in leg1.get_texts():
        txt.set_parse_math(False)

    ax2.plot(n["t"], n["inv"], color="#DC2626", linewidth=1.4, alpha=0.85,
             label=f"Naive Symmetric Inventory (Max |q|: {int(np.max(np.abs(n['inv'])))}, Var: {var_n:,.0f})")
    ax2.plot(a["t"], a["inv"], color="#0F766E", linewidth=1.7,
             label=f"Avellaneda-Stoikov Inventory (Max |q|: {int(np.max(np.abs(a['inv'])))}, Var: {var_a:,.0f})")
    ax2.axhline(0.0, color="#64748B", linewidth=0.9, linestyle=":")
    ax2.set_xlabel("Simulation Time (s)")
    ax2.set_ylabel("Inventory (shares)")
    ax2.set_xlim(0.0, 15.0)
    ax2.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "mm_ablation_pnl_inventory.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_l2_depth(repo_root: Path, out_dir: Path) -> None:
    snaps = load_csv(repo_root / "data" / "simulated" / "l2_snapshots.csv")
    t = np.array([float(r["timestamp_ns"]) / 1e9 for r in snaps])
    best_bid = np.array([float(r["best_bid"]) for r in snaps])
    best_ask = np.array([float(r["best_ask"]) for r in snaps])
    mid = np.array([float(r["mid_price"]) for r in snaps])
    micro = np.array([float(r["microprice"]) for r in snaps])
    bd1 = np.array([float(r["bid_depth_l1"]) for r in snaps])
    ad1 = np.array([float(r["ask_depth_l1"]) for r in snaps])
    bd5 = np.array([float(r["bid_depth_l5"]) for r in snaps])
    ad5 = np.array([float(r["ask_depth_l5"]) for r in snaps])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.0, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0]})

    ax1.step(t, best_ask, where="post", color="#DC2626", linewidth=1.1, alpha=0.85, label="Best Ask")
    ax1.step(t, best_bid, where="post", color="#0284C7", linewidth=1.1, alpha=0.85, label="Best Bid")
    ax1.fill_between(t, best_bid, best_ask, step="post", color="#94A3B8", alpha=0.18, label="Bid-Ask Spread")
    ax1.plot(t, mid, color="#0F172A", linewidth=1.4, label="Mid Price")
    ax1.plot(t, micro, color="#D97706", linewidth=1.1, linestyle="--", alpha=0.85, label="Microprice")
    ax1.set_title("L2 Order Book Top-of-Book Dynamics & Aggregated Depth")
    ax1.set_ylabel("Price ($)")
    ax1.legend(loc="upper left", ncol=3, fontsize=8.5)

    ax2.fill_between(t, 0.0, bd5, color="#0284C7", alpha=0.25, label="Bid Depth (Top 5 Levels)")
    ax2.fill_between(t, 0.0, bd1, color="#0284C7", alpha=0.65, label="Bid Depth (L1)")
    ax2.fill_between(t, 0.0, -ad5, color="#DC2626", alpha=0.25, label="Ask Depth (Top 5 Levels)")
    ax2.fill_between(t, 0.0, -ad1, color="#DC2626", alpha=0.65, label="Ask Depth (L1)")
    ax2.axhline(0.0, color="#334155", linewidth=0.9)
    ax2.set_xlabel("Simulation Time (s)")
    ax2.set_ylabel("Resting Volume (+Bid / -Ask)")
    ax2.set_xlim(t[0], t[-1])
    ax2.set_ylim(-float(np.max(ad5)) * 1.12, float(np.max(bd5)) * 1.48)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "l2_orderbook_depth.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    configure_style()
    repo_root = resolve_repo_root()
    sim_exe = find_simulator_exe(repo_root)
    cfg_path = repo_root / "configs" / "sim_config.yaml"
    out_dir = repo_root / "docs" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Ensure data/simulated/ is freshly generated from configs/sim_config.yaml
    subprocess.run([str(sim_exe), "--config", str(cfg_path)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    plot_hawkes_clustering(repo_root, cfg, out_dir)
    plot_mm_ablation(sim_exe, cfg, out_dir)
    plot_l2_depth(repo_root, out_dir)

    for fname in ("hawkes_clustering.png", "mm_ablation_pnl_inventory.png", "l2_orderbook_depth.png"):
        p = out_dir / fname
        size = p.stat().st_size if p.exists() else 0
        if size <= 0:
            raise RuntimeError(f"Generated chart missing or empty: {p}")
        print(f"[plot_results] Saved {p} ({size:,} bytes)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
