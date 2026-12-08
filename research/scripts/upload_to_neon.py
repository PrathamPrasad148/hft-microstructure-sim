#!/usr/bin/env python3
"""Ingests simulated HFT microstructure telemetry from data/simulated/ into Neon Postgres."""

from __future__ import annotations

import contextlib
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

from dotenv import load_dotenv


PLACEHOLDER_MARKERS = ("ep-example", "user:password@", "example.neon.tech")


def is_placeholder_url(url: str) -> bool:
    return any(marker in url for marker in PLACEHOLDER_MARKERS)


def redact_secrets(text: str) -> str:
    masked = re.sub(r"postgres(?:ql)?://[^@\s/]+@", "postgresql://***:***@", text, flags=re.IGNORECASE)
    masked = re.sub(r"(password\s*=\s*)(\S+)", r"\1***", masked, flags=re.IGNORECASE)
    masked = re.sub(r"npg_[A-Za-z0-9_-]+", "npg_***", masked)
    masked = re.sub(r"[A-Za-z0-9.-]+\.neon\.tech", "***.neon.tech", masked, flags=re.IGNORECASE)
    return masked


def validate_neon_url(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in ("postgres", "postgresql") or not parsed.hostname:
        raise ValueError("DATABASE_URL must be a valid postgresql:// URI with a hostname")
    params = {k.lower(): [v.lower() for v in vals] for k, vals in parse_qs(parsed.query).items()}
    sslmodes = params.get("sslmode", [])
    if any(m in ("disable", "allow", "prefer") for m in sslmodes):
        raise ValueError("Insecure sslmode is forbidden; Neon connections require sslmode=require or stricter")
    return url


def _strip_channel_binding(url: str) -> str:
    parsed = urlsplit(url)
    filtered = [(k, v) for k, v in parse_qs(parsed.query, keep_blank_values=True).items() if k.lower() != "channel_binding"]
    flat = [(k, item) for k, vals in filtered for item in vals]
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(flat), parsed.fragment))


def _connect_tls(connect_fn: Any, database_url: str) -> Any:
    try:
        return connect_fn(database_url, sslmode="require", connect_timeout=15)
    except Exception as exc:
        if "channel_binding" in str(exc).lower():
            return connect_fn(_strip_channel_binding(database_url), sslmode="require", connect_timeout=15)
        raise


def resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _batch_insert(cur: Any, execute_values_fn: Any, sql_values_tpl: str, sql_row_tpl: str, rows: list[tuple[Any, ...]]) -> None:
    if not rows:
        return
    if execute_values_fn is not None:
        execute_values_fn(cur, sql_values_tpl, rows, page_size=1000)
    else:
        cur.executemany(sql_row_tpl, rows)


def main() -> int:
    repo_root = resolve_repo_root()
    env_path = repo_root / ".env"

    if not env_path.exists():
        print(
            f"[upload_to_neon] Skipping upload: .env file not found at {env_path}. "
            "Copy .env.example to .env and set DATABASE_URL to enable Neon ingestion."
        )
        return 0

    load_dotenv(dotenv_path=env_path)
    database_url = os.getenv("DATABASE_URL", "").strip()

    if not database_url or is_placeholder_url(database_url):
        print(
            "[upload_to_neon] Skipping upload: DATABASE_URL in .env is unset or still uses "
            "the placeholder value. Configure a valid Neon connection string to upload."
        )
        return 0

    try:
        validate_neon_url(database_url)
    except ValueError as exc:
        print(f"[upload_to_neon] Invalid DATABASE_URL: {exc}", file=sys.stderr)
        return 1

    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else (repo_root / "data" / "simulated")
    summary_path = data_dir / "run_summary.json"
    if not summary_path.exists():
        print(f"[upload_to_neon] Error: {summary_path} not found. Run the simulator first.", file=sys.stderr)
        return 1

    execute_values_fn: Any = None
    try:
        import psycopg  # type: ignore
        connect_fn: Any = psycopg.connect
    except ImportError:
        try:
            import psycopg2  # type: ignore
            from psycopg2.extras import execute_values  # type: ignore
            connect_fn = psycopg2.connect
            execute_values_fn = execute_values
        except ImportError:
            print(
                "[upload_to_neon] Neither 'psycopg' nor 'psycopg2' is installed. "
                "Install with: pip install 'psycopg[binary]'",
                file=sys.stderr,
            )
            return 1

    try:
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)
        schema_path = repo_root / "db" / "migrations" / "001_init_schema.sql"
        schema_sql = schema_path.read_text(encoding="utf-8")
        trades_rows = load_csv_rows(data_dir / "trades.csv")
        l2_rows = load_csv_rows(data_dir / "l2_snapshots.csv")
        metrics_rows = load_csv_rows(data_dir / "strategy_metrics.csv")
        run_id = summary["run_id"]
    except (OSError, json.JSONDecodeError, csv.Error, KeyError, ValueError) as exc:
        print(f"[upload_to_neon] Invalid telemetry input: {redact_secrets(str(exc))}", file=sys.stderr)
        return 1

    try:
        with contextlib.closing(_connect_tls(connect_fn, database_url)) as conn:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(schema_sql)
                    cur.execute(
                        """
                        INSERT INTO simulation_runs (
                            run_id, seed, duration_ns, total_events, total_trades,
                            maker_fills, toxic_maker_fills, final_pnl, realized_pnl,
                            unrealized_pnl, final_inventory, max_inventory,
                            spread_capture, adverse_selection_cost, net_markout,
                            fill_rate, throughput_eps, config_json
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                        ON CONFLICT (run_id) DO NOTHING
                        RETURNING run_id
                        """,
                        (
                            run_id,
                            int(summary["seed"]),
                            int(summary["duration_ns"]),
                            int(summary["total_events"]),
                            int(summary["total_trades"]),
                            int(summary["maker_fills"]),
                            int(summary["toxic_maker_fills"]),
                            float(summary["final_pnl"]),
                            float(summary["realized_pnl"]),
                            float(summary["unrealized_pnl"]),
                            int(summary["final_inventory"]),
                            int(summary["max_inventory"]),
                            float(summary["spread_capture"]),
                            float(summary["adverse_selection_cost"]),
                            float(summary["net_markout"]),
                            float(summary["fill_rate"]),
                            float(summary["throughput_eps"]),
                            json.dumps(summary.get("config_json", {})),
                        ),
                    )
                    inserted = cur.fetchone()
                    if inserted is None:
                        print(f"[upload_to_neon] Run {run_id} already exists in simulation_runs; skipping duplicate child inserts.")
                        return 0

                    trade_tuples = [
                        (
                            run_id,
                            int(r["trade_id"]),
                            int(r["timestamp_ns"]),
                            float(r["price"]),
                            int(r["price_ticks"]),
                            int(r["quantity"]),
                            r["aggressor_side"],
                            r["is_maker_fill"].lower() == "true",
                            r["is_toxic"].lower() == "true",
                        )
                        for r in trades_rows
                    ]
                    _batch_insert(
                        cur,
                        execute_values_fn,
                        """
                        INSERT INTO trades (
                            run_id, trade_id, timestamp_ns, price, price_ticks,
                            quantity, aggressor_side, is_maker_fill, is_toxic
                        )
                        VALUES %s
                        """,
                        """
                        INSERT INTO trades (
                            run_id, trade_id, timestamp_ns, price, price_ticks,
                            quantity, aggressor_side, is_maker_fill, is_toxic
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        trade_tuples,
                    )

                    l2_tuples = [
                        (
                            run_id,
                            int(r["timestamp_ns"]),
                            float(r["best_bid"]),
                            float(r["best_ask"]),
                            float(r["mid_price"]),
                            float(r["spread_ticks"]),
                            float(r["microprice"]),
                            int(r["bid_depth_l1"]),
                            int(r["ask_depth_l1"]),
                            int(r["bid_depth_l5"]),
                            int(r["ask_depth_l5"]),
                            float(r["imbalance"]),
                        )
                        for r in l2_rows
                    ]
                    _batch_insert(
                        cur,
                        execute_values_fn,
                        """
                        INSERT INTO l2_snapshots (
                            run_id, timestamp_ns, best_bid, best_ask, mid_price,
                            spread_ticks, microprice, bid_depth_l1, ask_depth_l1,
                            bid_depth_l5, ask_depth_l5, imbalance
                        )
                        VALUES %s
                        """,
                        """
                        INSERT INTO l2_snapshots (
                            run_id, timestamp_ns, best_bid, best_ask, mid_price,
                            spread_ticks, microprice, bid_depth_l1, ask_depth_l1,
                            bid_depth_l5, ask_depth_l5, imbalance
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        l2_tuples,
                    )

                    metric_tuples = [
                        (
                            run_id,
                            int(r["timestamp_ns"]),
                            int(r["inventory"]),
                            float(r["cash"]),
                            float(r["realized_pnl"]),
                            float(r["unrealized_pnl"]),
                            float(r["total_pnl"]),
                            float(r["reservation_price"]),
                            float(r["quoted_bid"]),
                            float(r["quoted_ask"]),
                            float(r["spread_capture"]),
                            float(r["adverse_selection_cost"]),
                            float(r["net_markout"]),
                            float(r["fill_rate"]),
                        )
                        for r in metrics_rows
                    ]
                    _batch_insert(
                        cur,
                        execute_values_fn,
                        """
                        INSERT INTO strategy_metrics (
                            run_id, timestamp_ns, inventory, cash, realized_pnl,
                            unrealized_pnl, total_pnl, reservation_price,
                            quoted_bid, quoted_ask, spread_capture,
                            adverse_selection_cost, net_markout, fill_rate
                        )
                        VALUES %s
                        """,
                        """
                        INSERT INTO strategy_metrics (
                            run_id, timestamp_ns, inventory, cash, realized_pnl,
                            unrealized_pnl, total_pnl, reservation_price,
                            quoted_bid, quoted_ask, spread_capture,
                            adverse_selection_cost, net_markout, fill_rate
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        metric_tuples,
                    )
    except Exception as exc:
        print(
            f"[upload_to_neon] Database error ({type(exc).__name__}): {redact_secrets(str(exc))}",
            file=sys.stderr,
        )
        return 1

    print(
        f"[upload_to_neon] Uploaded run {run_id}: "
        f"{len(trades_rows)} trades, {len(l2_rows)} L2 snapshots, {len(metrics_rows)} strategy metrics."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
