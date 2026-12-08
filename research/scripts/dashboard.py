#!/usr/bin/env python3
"""Interactive Streamlit & Plotly telemetry dashboard for HFT microstructure runs."""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from dotenv import load_dotenv

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import streamlit as st
    _UI_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:
    go = None  # type: ignore[assignment]
    make_subplots = None  # type: ignore[assignment]
    st = None  # type: ignore[assignment]
    _UI_IMPORT_ERROR = exc


PLACEHOLDER_MARKERS = ("ep-example", "user:password@", "example.neon.tech")


def resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def is_placeholder_url(url: str) -> bool:
    return any(marker in url for marker in PLACEHOLDER_MARKERS)


def redact_secrets(text: str) -> str:
    masked = re.sub(r"postgres(?:ql)?://[^@\s/]+@", "postgresql://***:***@", text, flags=re.IGNORECASE)
    masked = re.sub(r"(password\s*=\s*)(\S+)", r"\1***", masked, flags=re.IGNORECASE)
    masked = re.sub(r"npg_[A-Za-z0-9_-]+", "npg_***", masked)
    return masked


def validate_neon_url(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in ("postgres", "postgresql") or not parsed.hostname:
        raise ValueError("Invalid DATABASE_URL format")
    params = {k.lower(): [v.lower() for v in vals] for k, vals in parse_qs(parsed.query).items()}
    sslmodes = params.get("sslmode", [])
    if any(m in ("disable", "allow", "prefer") for m in sslmodes):
        raise ValueError("Insecure sslmode forbidden; require sslmode=require")
    return url


def _get_pg_connect():
    try:
        import psycopg2  # type: ignore
        return psycopg2.connect
    except ImportError:
        import psycopg  # type: ignore
        return psycopg.connect


def _read_csv_typed(path: Path, int_cols: set[str], float_cols: set[str], bool_cols: set[str]) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            for raw in csv.DictReader(f):
                row: dict[str, Any] = {}
                for k, v in raw.items():
                    if k is None:
                        continue
                    val = "" if v is None else v.strip()
                    if k in int_cols:
                        row[k] = int(val) if val else 0
                    elif k in float_cols:
                        row[k] = float(val) if val else 0.0
                    elif k in bool_cols:
                        row[k] = val.lower() == "true"
                    else:
                        row[k] = val
                rows.append(row)
    except (OSError, csv.Error, ValueError):
        return []
    return rows


def load_local_runs(repo_root: Path) -> list[dict[str, Any]]:
    summary_path = repo_root / "data" / "simulated" / "run_summary.json"
    if not summary_path.exists():
        return []
    try:
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)
        return [summary] if isinstance(summary, dict) else []
    except (OSError, json.JSONDecodeError):
        return []


def load_local_telemetry(repo_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sim_dir = repo_root / "data" / "simulated"
    summary_path = sim_dir / "run_summary.json"
    summary: dict[str, Any] = {}
    if summary_path.exists():
        try:
            with summary_path.open("r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    summary = loaded
        except (OSError, json.JSONDecodeError):
            summary = {}

    metrics = _read_csv_typed(
        sim_dir / "strategy_metrics.csv",
        int_cols={"timestamp_ns", "inventory"},
        float_cols={
            "cash", "realized_pnl", "unrealized_pnl", "total_pnl",
            "reservation_price", "quoted_bid", "quoted_ask",
            "spread_capture", "adverse_selection_cost", "net_markout", "fill_rate",
        },
        bool_cols=set(),
    )
    snapshots = _read_csv_typed(
        sim_dir / "l2_snapshots.csv",
        int_cols={"timestamp_ns", "bid_depth_l1", "ask_depth_l1", "bid_depth_l5", "ask_depth_l5"},
        float_cols={"best_bid", "best_ask", "mid_price", "spread_ticks", "microprice", "imbalance"},
        bool_cols=set(),
    )
    trades = _read_csv_typed(
        sim_dir / "trades.csv",
        int_cols={"trade_id", "timestamp_ns", "price_ticks", "quantity"},
        float_cols={"price"},
        bool_cols={"is_maker_fill", "is_toxic"},
    )
    return summary, metrics, snapshots, trades


def list_available_runs(repo_root: Path) -> tuple[str, list[dict[str, Any]], str]:
    env_path = repo_root / ".env"
    if not env_path.exists():
        return "local", load_local_runs(repo_root), "Local CSV fallback (.env not found)"

    load_dotenv(dotenv_path=env_path)
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url or is_placeholder_url(database_url):
        return "local", load_local_runs(repo_root), "Local CSV fallback (DATABASE_URL not configured)"

    try:
        validate_neon_url(database_url)
        connect_fn = _get_pg_connect()
        with connect_fn(database_url, sslmode="require", connect_timeout=10) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT run_id::text, created_at::text, seed, duration_ns, total_events, total_trades,
                           maker_fills, toxic_maker_fills, final_pnl, realized_pnl, unrealized_pnl,
                           final_inventory, max_inventory, spread_capture, adverse_selection_cost,
                           net_markout, fill_rate, throughput_eps, config_json
                    FROM simulation_runs
                    ORDER BY created_at DESC
                    LIMIT 50
                    """
                )
                cols = [desc[0] for desc in cur.description]
                runs = [dict(zip(cols, row)) for row in cur.fetchall()]
        if runs:
            return "neon", runs, "Connected to Neon Postgres"
        return "local", load_local_runs(repo_root), "Neon simulation_runs empty; showing local CSVs"
    except Exception as exc:
        safe_err = redact_secrets(type(exc).__name__)
        return "local", load_local_runs(repo_root), f"Local CSV fallback (Neon unavailable: {safe_err})"


def load_neon_telemetry(
    database_url: str, run_summary: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    validate_neon_url(database_url)
    connect_fn = _get_pg_connect()
    run_id = run_summary["run_id"]
    with connect_fn(database_url, sslmode="require", connect_timeout=10) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT timestamp_ns, inventory, cash, realized_pnl, unrealized_pnl, total_pnl,
                       reservation_price, quoted_bid, quoted_ask, spread_capture,
                       adverse_selection_cost, net_markout, fill_rate
                FROM strategy_metrics
                WHERE run_id = %s::uuid
                ORDER BY timestamp_ns ASC
                """,
                (run_id,),
            )
            m_cols = [d[0] for d in cur.description]
            metrics = [dict(zip(m_cols, r)) for r in cur.fetchall()]

            cur.execute(
                """
                SELECT timestamp_ns, best_bid, best_ask, mid_price, spread_ticks, microprice,
                       bid_depth_l1, ask_depth_l1, bid_depth_l5, ask_depth_l5, imbalance
                FROM l2_snapshots
                WHERE run_id = %s::uuid
                ORDER BY timestamp_ns ASC
                """,
                (run_id,),
            )
            s_cols = [d[0] for d in cur.description]
            snapshots = [dict(zip(s_cols, r)) for r in cur.fetchall()]

            cur.execute(
                """
                SELECT trade_id, timestamp_ns, price, price_ticks, quantity,
                       aggressor_side, is_maker_fill, is_toxic
                FROM trades
                WHERE run_id = %s::uuid
                ORDER BY timestamp_ns ASC
                """,
                (run_id,),
            )
            t_cols = [d[0] for d in cur.description]
            trades = [dict(zip(t_cols, r)) for r in cur.fetchall()]

    return run_summary, metrics, snapshots, trades


def render_dashboard() -> None:
    if _UI_IMPORT_ERROR is not None:
        raise RuntimeError(
            "Streamlit/Plotly dependencies are required to launch the UI. "
            "Install with: pip install -r research/requirements.txt"
        ) from _UI_IMPORT_ERROR

    st.set_page_config(page_title="HFT Microstructure Telemetry", layout="wide")
    st.title("High-Frequency Market Microstructure & Order Flow Dashboard")

    repo_root = resolve_repo_root()
    source_mode, runs, status_msg = list_available_runs(repo_root)

    st.sidebar.header("Telemetry Source")
    if source_mode == "neon":
        st.sidebar.success(status_msg)
    else:
        st.sidebar.info(status_msg)

    if not runs:
        st.error("No simulation runs found in Neon Postgres or data/simulated/. Run ./build/hft_sim first.")
        return

    run_labels = [
        f"{str(r.get('run_id', 'local'))[:8]}... | seed={r.get('seed', 0)} | PnL=${float(r.get('final_pnl', 0.0)):.2f}"
        for r in runs
    ]
    selected_idx = st.sidebar.selectbox("Select Simulation Run", range(len(runs)), format_func=lambda i: run_labels[i])
    selected_run = runs[selected_idx]

    if source_mode == "neon":
        database_url = os.getenv("DATABASE_URL", "").strip()
        summary, metrics, snapshots, trades = load_neon_telemetry(database_url, selected_run)
    else:
        summary, metrics, snapshots, trades = load_local_telemetry(repo_root)

    # KPI Cards
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Final PnL ($)", f"${float(summary.get('final_pnl', 0.0)):.2f}",
              delta=f"Realized ${float(summary.get('realized_pnl', 0.0)):.2f}")
    c2.metric("Spread Capture ($)", f"${float(summary.get('spread_capture', 0.0)):.2f}")
    c3.metric("Adverse Selection ($)", f"${float(summary.get('adverse_selection_cost', 0.0)):.2f}")
    c4.metric("Net Markout ($)", f"${float(summary.get('net_markout', 0.0)):.2f}")
    c5.metric("Max |Inventory|", f"{int(summary.get('max_inventory', 0))}",
              delta=f"Fill Rate {float(summary.get('fill_rate', 0.0)) * 100.0:.1f}%")

    with st.expander("Run Configuration & Summary Metadata", expanded=False):
        st.json(summary)

    # PnL, Markout & Inventory Curves
    if metrics:
        mt = [m["timestamp_ns"] / 1e9 for m in metrics]
        fig_mm = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
            subplot_titles=("Cumulative PnL & Markout Decomposition ($)", "Inventory & Avellaneda-Stoikov Skew"),
        )
        fig_mm.add_trace(go.Scatter(x=mt, y=[m["total_pnl"] for m in metrics], name="Total PnL", line=dict(color="#0F766E", width=2)), row=1, col=1)
        fig_mm.add_trace(go.Scatter(x=mt, y=[m["spread_capture"] for m in metrics], name="Spread Capture", line=dict(color="#0284C7", dash="dot")), row=1, col=1)
        fig_mm.add_trace(go.Scatter(x=mt, y=[m["adverse_selection_cost"] for m in metrics], name="Adverse Selection Cost", line=dict(color="#DC2626", dash="dash")), row=1, col=1)
        fig_mm.add_trace(go.Scatter(x=mt, y=[m["net_markout"] for m in metrics], name="Net Markout", line=dict(color="#D97706", width=1.6)), row=1, col=1)

        fig_mm.add_trace(go.Scatter(x=mt, y=[m["inventory"] for m in metrics], name="Inventory (shares)", line=dict(color="#334155", width=1.8), fill="tozeroy"), row=2, col=1)
        fig_mm.update_layout(height=560, hovermode="x unified", template="plotly_white")
        fig_mm.update_xaxes(title_text="Simulation Time (s)", row=2, col=1)
        st.plotly_chart(fig_mm, use_container_width=True)

    # L2 Order Book Spread & Depth
    if snapshots:
        st_t = [s["timestamp_ns"] / 1e9 for s in snapshots]
        fig_l2 = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
            subplot_titles=("L2 Best Bid / Ask, Mid-Price & Microprice", "L2 Order Book Depth (+Bid / -Ask) & Spread"),
        )
        fig_l2.add_trace(go.Scatter(x=st_t, y=[s["best_ask"] for s in snapshots], name="Best Ask", line=dict(color="#DC2626", width=1.2)), row=1, col=1)
        fig_l2.add_trace(go.Scatter(x=st_t, y=[s["best_bid"] for s in snapshots], name="Best Bid", line=dict(color="#0284C7", width=1.2)), row=1, col=1)
        fig_l2.add_trace(go.Scatter(x=st_t, y=[s["mid_price"] for s in snapshots], name="Mid Price", line=dict(color="#0F172A", width=1.8)), row=1, col=1)
        fig_l2.add_trace(go.Scatter(x=st_t, y=[s["microprice"] for s in snapshots], name="Microprice", line=dict(color="#D97706", dash="dash", width=1.2)), row=1, col=1)

        fig_l2.add_trace(go.Bar(x=st_t, y=[s["bid_depth_l5"] for s in snapshots], name="Bid L5 Depth", marker_color="rgba(2, 132, 199, 0.45)"), row=2, col=1)
        fig_l2.add_trace(go.Bar(x=st_t, y=[-s["ask_depth_l5"] for s in snapshots], name="Ask L5 Depth", marker_color="rgba(220, 38, 38, 0.45)"), row=2, col=1)
        fig_l2.update_layout(height=560, barmode="overlay", hovermode="x unified", template="plotly_white")
        fig_l2.update_xaxes(title_text="Simulation Time (s)", row=2, col=1)
        st.plotly_chart(fig_l2, use_container_width=True)

    # Trade Summary
    if trades:
        maker_trades = [t for t in trades if t["is_maker_fill"]]
        toxic_trades = [t for t in maker_trades if t["is_toxic"]]
        st.subheader("Execution Telemetry Summary")
        t1, t2, t3 = st.columns(3)
        t1.metric("Total Executed Trades", f"{len(trades):,}")
        t2.metric("Maker Fills", f"{len(maker_trades):,}")
        t3.metric("Toxic Counterparty Fills", f"{len(toxic_trades):,}")


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--self-test":
        repo_root = resolve_repo_root()
        mode, runs, msg = list_available_runs(repo_root)
        assert runs, f"No runs found in {mode} mode ({msg})"
        summary, metrics, snapshots, trades = load_local_telemetry(repo_root)
        assert len(metrics) > 0 and len(snapshots) > 0 and len(trades) > 0
        print(
            f"[dashboard --self-test] OK (mode={mode}, msg='{msg}', "
            f"metrics={len(metrics)}, snapshots={len(snapshots)}, trades={len(trades)}, "
            f"net_markout={summary['net_markout']})"
        )
        return 0

    render_dashboard()
    return 0


if __name__ == "__main__":
    sys.exit(main())
