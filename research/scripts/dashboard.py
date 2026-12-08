#!/usr/bin/env python3
"""Institutional Streamlit & Plotly telemetry dashboard for HFT microstructure runs."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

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
MAX_RUNS_LIMIT = 50
MAX_METRICS_LIMIT = 25000
MAX_SNAPSHOTS_LIMIT = 25000
MAX_TRADES_LIMIT = 50000
DB_STATEMENT_TIMEOUT_MS = 5000


def resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def is_placeholder_url(url: str) -> bool:
    return any(marker in url for marker in PLACEHOLDER_MARKERS)


def redact_secrets(text: str) -> str:
    masked = re.sub(r"postgres(?:ql)?://[^@\s/]+@", "postgresql://***:***@", text, flags=re.IGNORECASE)
    masked = re.sub(r"(password\s*=\s*)(\S+)", r"\1***", masked, flags=re.IGNORECASE)
    masked = re.sub(r"npg_[A-Za-z0-9_-]+", "npg_***", masked)
    masked = re.sub(r"[A-Za-z0-9.-]+\.neon\.tech", "***.neon.tech", masked, flags=re.IGNORECASE)
    masked = re.sub(r"\bep-[A-Za-z0-9-]+", "ep-***", masked, flags=re.IGNORECASE)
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


def validate_uuid(run_id: str) -> str:
    return str(uuid.UUID(str(run_id).strip()))


def _strip_channel_binding(url: str) -> str:
    parsed = urlsplit(url)
    filtered = [(k, v) for k, v in parse_qs(parsed.query, keep_blank_values=True).items() if k.lower() != "channel_binding"]
    flat = [(k, item) for k, vals in filtered for item in vals]
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(flat), parsed.fragment))


def _resolve_database_url(repo_root: Path) -> str:
    if _UI_IMPORT_ERROR is None and st is not None:
        try:
            if "DATABASE_URL" in st.secrets:
                secret_val = str(st.secrets["DATABASE_URL"]).strip()
                if secret_val and not is_placeholder_url(secret_val):
                    return secret_val
        except Exception:
            pass

    env_path = repo_root / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
    env_val = os.getenv("DATABASE_URL", "").strip()
    if env_val and not is_placeholder_url(env_val):
        return env_val
    return ""


def _get_pg_driver() -> tuple[Any, bool]:
    try:
        import psycopg2  # type: ignore
        return psycopg2.connect, True
    except ImportError:
        import psycopg  # type: ignore
        return psycopg.connect, False


@contextlib.contextmanager
def _open_readonly_neon_conn(database_url: str):
    validate_neon_url(database_url)
    connect_fn, is_psycopg2 = _get_pg_driver()
    try:
        conn = connect_fn(database_url, sslmode="require", connect_timeout=10)
    except Exception as exc:
        if "channel_binding" in str(exc).lower():
            conn = connect_fn(_strip_channel_binding(database_url), sslmode="require", connect_timeout=10)
        else:
            raise

    with contextlib.closing(conn):
        if is_psycopg2:
            conn.set_session(readonly=True, autocommit=False)
        else:
            conn.read_only = True
        with conn:
            with conn.cursor() as cur:
                cur.execute("SET statement_timeout = %s", (DB_STATEMENT_TIMEOUT_MS,))
            yield conn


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
    )[:MAX_METRICS_LIMIT]
    snapshots = _read_csv_typed(
        sim_dir / "l2_snapshots.csv",
        int_cols={"timestamp_ns", "bid_depth_l1", "ask_depth_l1", "bid_depth_l5", "ask_depth_l5"},
        float_cols={"best_bid", "best_ask", "mid_price", "spread_ticks", "microprice", "imbalance"},
        bool_cols=set(),
    )[:MAX_SNAPSHOTS_LIMIT]
    trades = _read_csv_typed(
        sim_dir / "trades.csv",
        int_cols={"trade_id", "timestamp_ns", "price_ticks", "quantity"},
        float_cols={"price"},
        bool_cols={"is_maker_fill", "is_toxic"},
    )[:MAX_TRADES_LIMIT]
    return summary, metrics, snapshots, trades


def list_available_runs(repo_root: Path) -> tuple[str, list[dict[str, Any]], str]:
    database_url = _resolve_database_url(repo_root)
    if not database_url:
        return "local", load_local_runs(repo_root), "Local CSV Fallback (No Neon secret configured)"

    try:
        with _open_readonly_neon_conn(database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT run_id::text, created_at::text, seed, duration_ns, total_events, total_trades,
                           maker_fills, toxic_maker_fills, final_pnl, realized_pnl, unrealized_pnl,
                           final_inventory, max_inventory, spread_capture, adverse_selection_cost,
                           net_markout, fill_rate, throughput_eps, config_json
                    FROM simulation_runs
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (MAX_RUNS_LIMIT,),
                )
                cols = [desc[0] for desc in cur.description]
                runs = [dict(zip(cols, row)) for row in cur.fetchall()]
        if runs:
            return "neon", runs, "Neon Postgres (Read-Only TLS)"
        return "local", load_local_runs(repo_root), "Local CSV Fallback (Neon runs table empty)"
    except Exception:
        return "local", load_local_runs(repo_root), "Local CSV Fallback (Neon connection unavailable)"


def load_neon_telemetry(
    database_url: str, run_summary: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    safe_run_id = validate_uuid(str(run_summary["run_id"]))
    with _open_readonly_neon_conn(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT timestamp_ns, inventory, cash, realized_pnl, unrealized_pnl, total_pnl,
                       reservation_price, quoted_bid, quoted_ask, spread_capture,
                       adverse_selection_cost, net_markout, fill_rate
                FROM strategy_metrics
                WHERE run_id = %s::uuid
                ORDER BY timestamp_ns ASC
                LIMIT %s
                """,
                (safe_run_id, MAX_METRICS_LIMIT),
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
                LIMIT %s
                """,
                (safe_run_id, MAX_SNAPSHOTS_LIMIT),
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
                LIMIT %s
                """,
                (safe_run_id, MAX_TRADES_LIMIT),
            )
            t_cols = [d[0] for d in cur.description]
            trades = [dict(zip(t_cols, r)) for r in cur.fetchall()]

    return run_summary, metrics, snapshots, trades


def _metrics_to_csv_bytes(metrics: list[dict[str, Any]]) -> bytes:
    if not metrics:
        return b""
    buf = io.StringIO()
    cols = [
        "timestamp_ns", "inventory", "cash", "realized_pnl", "unrealized_pnl",
        "total_pnl", "reservation_price", "quoted_bid", "quoted_ask",
        "spread_capture", "adverse_selection_cost", "net_markout", "fill_rate",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(metrics)
    return buf.getvalue().encode("utf-8")


def _cached_list_runs(repo_root_str: str) -> tuple[str, list[dict[str, Any]], str]:
    return list_available_runs(Path(repo_root_str))


def _cached_load_neon_telemetry(
    run_id: str, run_summary_json: str, repo_root_str: str
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    safe_id = validate_uuid(run_id)
    summary = json.loads(run_summary_json)
    summary["run_id"] = safe_id
    db_url = _resolve_database_url(Path(repo_root_str))
    return load_neon_telemetry(db_url, summary)


if _UI_IMPORT_ERROR is None and st is not None:
    try:
        from streamlit import runtime as _st_runtime
        if _st_runtime.exists():
            _cached_list_runs = st.cache_data(ttl=120, max_entries=32)(_cached_list_runs)
            _cached_load_neon_telemetry = st.cache_data(ttl=120, max_entries=32)(_cached_load_neon_telemetry)
    except Exception:
        pass


def _filter_by_time(rows: list[dict[str, Any]], t_min_s: float, t_max_s: float) -> list[dict[str, Any]]:
    lo = t_min_s * 1e9
    hi = t_max_s * 1e9
    return [r for r in rows if lo <= float(r["timestamp_ns"]) <= hi]


def render_dashboard() -> None:
    if _UI_IMPORT_ERROR is not None:
        raise RuntimeError(
            "Streamlit/Plotly dependencies are required to launch the UI. "
            "Install with: pip install -r requirements.txt"
        ) from _UI_IMPORT_ERROR

    st.set_page_config(
        page_title="HFT Microstructure & Order Flow Telemetry",
        page_icon=":chart_with_upwards_trend:",
        layout="wide",
    )
    st.title("High-Frequency Market Microstructure & Order Flow Telemetry")
    st.caption("C++20 L3 Matching Engine | Multivariate Hawkes Flow | Avellaneda-Stoikov Market Making")

    repo_root = resolve_repo_root()
    source_mode, runs, status_msg = _cached_list_runs(str(repo_root))

    st.sidebar.header("Telemetry & Controls")
    if source_mode == "neon":
        st.sidebar.success(status_msg)
    else:
        st.sidebar.info(status_msg)

    if not runs:
        st.warning("No simulation runs available in Neon Postgres or `data/simulated/`.")
        st.info("Run `./build/hft_sim --config configs/sim_config.yaml` to generate a deterministic run.")
        return

    run_labels = [
        f"{str(r.get('run_id', 'local'))[:8]}... | seed={r.get('seed', 0)} | PnL=${float(r.get('final_pnl', 0.0)):.2f}"
        for r in runs
    ]
    selected_idx = st.sidebar.selectbox(
        "Simulation Run",
        range(len(runs)),
        format_func=lambda i: run_labels[i],
    )
    selected_run = runs[selected_idx]

    if source_mode == "neon":
        try:
            summary, metrics, snapshots, trades = _cached_load_neon_telemetry(
                str(selected_run["run_id"]),
                json.dumps(selected_run, default=str),
                str(repo_root),
            )
        except Exception:
            st.warning("Could not load selected Neon run telemetry; falling back to local CSVs.")
            summary, metrics, snapshots, trades = load_local_telemetry(repo_root)
    else:
        summary, metrics, snapshots, trades = load_local_telemetry(repo_root)

    duration_s = max(0.01, float(summary.get("duration_ns", 10_000_000_000)) / 1e9)
    t_range = st.sidebar.slider(
        "Time Window (seconds)",
        min_value=0.0,
        max_value=round(duration_s, 3),
        value=(0.0, round(duration_s, 3)),
        step=max(0.05, round(duration_s / 100.0, 3)),
    )

    with st.sidebar.expander("Methodology & Equations", expanded=False):
        st.markdown("**1. Multivariate Hawkes Intensity**")
        st.latex(r"\lambda_i(t) = \mu_i + \sum_{j=1}^4 \int_0^t \alpha_{ij} e^{-\beta_{ij}(t-s)} dN_j(s)")
        st.markdown("**2. Avellaneda-Stoikov Quotes**")
        st.latex(r"r(s,q) = s - q_{\text{lots}}\gamma\sigma^2\tau, \quad \delta^* = \gamma\sigma^2\tau + \frac{2}{\gamma}\ln\!\left(1+\frac{\gamma}{\kappa}\right)")
        st.markdown("**3. Markout Decomposition**")
        st.latex(r"\text{Net Markout} = \text{Spread Capture} - \text{Adverse Selection Cost}")

    f_metrics = _filter_by_time(metrics, t_range[0], t_range[1])
    f_snapshots = _filter_by_time(snapshots, t_range[0], t_range[1])
    f_trades = _filter_by_time(trades, t_range[0], t_range[1])

    cfg_raw = summary.get("config_json", {})
    if isinstance(cfg_raw, str):
        try:
            cfg_raw = json.loads(cfg_raw)
        except json.JSONDecodeError:
            cfg_raw = {}
    max_inv_limit = int(cfg_raw.get("strategy", {}).get("max_inventory", 200)) if isinstance(cfg_raw, dict) else 200

    tab_overview, tab_book, tab_trades = st.tabs([
        "Overview & PnL Analytics",
        "Order Book & Microstructure",
        "Trade Tape & Export",
    ])

    with tab_overview:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(
            "Final PnL ($)",
            f"${float(summary.get('final_pnl', 0.0)):.2f}",
            delta=f"Realized ${float(summary.get('realized_pnl', 0.0)):.2f}",
        )
        c2.metric("Spread Capture ($)", f"${float(summary.get('spread_capture', 0.0)):.2f}")
        c3.metric("Adverse Selection ($)", f"${float(summary.get('adverse_selection_cost', 0.0)):.2f}")
        c4.metric("Net Markout ($)", f"${float(summary.get('net_markout', 0.0)):.2f}")
        c5.metric(
            "Max |Inventory|",
            f"{int(summary.get('max_inventory', 0))}",
            delta=f"Fill Rate {float(summary.get('fill_rate', 0.0)) * 100.0:.1f}%",
        )

        if not f_metrics:
            st.info("No strategy metrics available in the selected time window.")
        else:
            mt = [m["timestamp_ns"] / 1e9 for m in f_metrics]
            fig_pnl = make_subplots(
                rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
                subplot_titles=(
                    "Cumulative PnL & Decomposed Markout ($)",
                    "Strategy Inventory vs. Risk Limits (shares)",
                ),
            )
            fig_pnl.add_trace(go.Scatter(x=mt, y=[m["total_pnl"] for m in f_metrics], name="Total PnL", line=dict(color="#0F766E", width=2.2)), row=1, col=1)
            fig_pnl.add_trace(go.Scatter(x=mt, y=[m["realized_pnl"] for m in f_metrics], name="Realized PnL", line=dict(color="#1E293B", width=1.4)), row=1, col=1)
            fig_pnl.add_trace(go.Scatter(x=mt, y=[m["spread_capture"] for m in f_metrics], name="Spread Capture", line=dict(color="#0284C7", dash="dot")), row=1, col=1)
            fig_pnl.add_trace(go.Scatter(x=mt, y=[m["adverse_selection_cost"] for m in f_metrics], name="Adverse Selection Cost", line=dict(color="#DC2626", dash="dash")), row=1, col=1)
            fig_pnl.add_trace(go.Scatter(x=mt, y=[m["net_markout"] for m in f_metrics], name="Net Markout", line=dict(color="#D97706", width=1.7)), row=1, col=1)

            fig_pnl.add_trace(go.Scatter(x=mt, y=[m["inventory"] for m in f_metrics], name="Inventory", line=dict(color="#0F766E", width=1.8), fill="tozeroy"), row=2, col=1)
            fig_pnl.add_hline(y=max_inv_limit, line_dash="dash", line_color="#DC2626", annotation_text="+Max Inv", row=2, col=1)
            fig_pnl.add_hline(y=-max_inv_limit, line_dash="dash", line_color="#DC2626", annotation_text="-Max Inv", row=2, col=1)
            fig_pnl.update_layout(height=600, hovermode="x unified", template="plotly_white")
            fig_pnl.update_xaxes(title_text="Simulation Time (s)", row=2, col=1)
            st.plotly_chart(fig_pnl, use_container_width=True)

        with st.expander("Run Configuration & Summary Metadata", expanded=False):
            st.json(summary)

    with tab_book:
        if not f_snapshots:
            st.info("No L2 order book snapshots available in the selected time window.")
        else:
            st_t = [s["timestamp_ns"] / 1e9 for s in f_snapshots]
            fig_l2 = make_subplots(
                rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
                subplot_titles=(
                    "L2 Top-of-Book: Best Bid / Best Ask / Mid / Microprice",
                    "Mirrored L2 Order Book Depth (+Bid L5 / -Ask L5)",
                ),
            )
            fig_l2.add_trace(go.Scatter(x=st_t, y=[s["best_ask"] for s in f_snapshots], name="Best Ask", line=dict(color="#DC2626", width=1.2)), row=1, col=1)
            fig_l2.add_trace(go.Scatter(x=st_t, y=[s["best_bid"] for s in f_snapshots], name="Best Bid", line=dict(color="#0284C7", width=1.2)), row=1, col=1)
            fig_l2.add_trace(go.Scatter(x=st_t, y=[s["mid_price"] for s in f_snapshots], name="Mid Price", line=dict(color="#0F172A", width=1.8)), row=1, col=1)
            fig_l2.add_trace(go.Scatter(x=st_t, y=[s["microprice"] for s in f_snapshots], name="Microprice", line=dict(color="#D97706", dash="dash", width=1.3)), row=1, col=1)

            fig_l2.add_trace(go.Bar(x=st_t, y=[s["bid_depth_l5"] for s in f_snapshots], name="Bid L5 Depth", marker_color="rgba(2, 132, 199, 0.50)"), row=2, col=1)
            fig_l2.add_trace(go.Bar(x=st_t, y=[-s["ask_depth_l5"] for s in f_snapshots], name="Ask L5 Depth", marker_color="rgba(220, 38, 38, 0.50)"), row=2, col=1)
            fig_l2.update_layout(height=580, barmode="overlay", hovermode="x unified", template="plotly_white")
            fig_l2.update_xaxes(title_text="Simulation Time (s)", row=2, col=1)
            st.plotly_chart(fig_l2, use_container_width=True)

            spreads = [s["spread_ticks"] for s in f_snapshots]
            fig_sp = go.Figure(data=[go.Histogram(x=spreads, marker_color="#0F766E", opacity=0.85, nbinsx=20)])
            fig_sp.update_layout(
                title="Bid-Ask Spread Distribution (ticks)",
                xaxis_title="Spread (ticks)",
                yaxis_title="Snapshot Count",
                height=300,
                template="plotly_white",
            )
            st.plotly_chart(fig_sp, use_container_width=True)

    with tab_trades:
        maker_trades = [t for t in f_trades if t["is_maker_fill"]]
        toxic_trades = [t for t in f_trades if t["is_toxic"]]
        toxic_maker = [t for t in maker_trades if t["is_toxic"]]

        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Trades in Window", f"{len(f_trades):,}")
        t2.metric("Maker Fills", f"{len(maker_trades):,}")
        t3.metric("Toxic Market Fills", f"{len(toxic_trades):,}")
        tox_pct = (len(toxic_maker) / len(maker_trades) * 100.0) if maker_trades else 0.0
        t4.metric("Toxic Share of Maker Fills", f"{tox_pct:.1f}%")

        tape_filter = st.radio(
            "Filter Execution Tape",
            ["All Trades", "Maker Fills Only", "Toxic Flow Only"],
            horizontal=True,
        )
        if tape_filter == "Maker Fills Only":
            shown_trades = maker_trades
        elif tape_filter == "Toxic Flow Only":
            shown_trades = toxic_trades
        else:
            shown_trades = f_trades

        if shown_trades:
            tt = [t["timestamp_ns"] / 1e9 for t in shown_trades]
            fig_tr = go.Figure()
            benign = [t for t in shown_trades if not t["is_toxic"]]
            toxic = [t for t in shown_trades if t["is_toxic"]]
            if benign:
                fig_tr.add_trace(go.Scatter(
                    x=[t["timestamp_ns"] / 1e9 for t in benign],
                    y=[t["price"] for t in benign],
                    mode="markers",
                    name="Benign Flow",
                    marker=dict(color="#0284C7", size=6, opacity=0.7),
                ))
            if toxic:
                fig_tr.add_trace(go.Scatter(
                    x=[t["timestamp_ns"] / 1e9 for t in toxic],
                    y=[t["price"] for t in toxic],
                    mode="markers",
                    name="Toxic / Informed Flow",
                    marker=dict(color="#DC2626", size=8, symbol="diamond", opacity=0.85),
                ))
            fig_tr.update_layout(
                title=f"Execution Price Timeline ({len(tt):,} trades)",
                xaxis_title="Simulation Time (s)",
                yaxis_title="Execution Price ($)",
                height=340,
                template="plotly_white",
            )
            st.plotly_chart(fig_tr, use_container_width=True)
            st.dataframe(shown_trades[:500], use_container_width=True)
        else:
            st.info("No trades match the selected filter and time window.")

        csv_bytes = _metrics_to_csv_bytes(f_metrics)
        run_tag = str(summary.get("run_id", "local"))[:8]
        st.download_button(
            label="Export Filtered Strategy Metrics (CSV)",
            data=csv_bytes,
            file_name=f"strategy_metrics_{run_tag}.csv",
            mime="text/csv",
            disabled=(len(csv_bytes) == 0),
        )


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--self-test":
        repo_root = resolve_repo_root()
        mode, runs, msg = list_available_runs(repo_root)
        assert runs, f"No runs found in {mode} mode ({msg})"
        summary, metrics, snapshots, trades = load_local_telemetry(repo_root)
        assert len(metrics) > 0 and len(snapshots) > 0 and len(trades) > 0
        assert "neondb" not in msg and "npg_" not in msg and "postgresql://" not in msg
        print(
            f"[dashboard --self-test] OK (mode={mode}, msg='{msg}', "
            f"metrics={len(metrics)}, snapshots={len(snapshots)}, trades={len(trades)}, "
            f"net_markout={summary.get('net_markout')})"
        )
        return 0

    render_dashboard()
    return 0


if __name__ == "__main__":
    sys.exit(main())
