-- Neon Postgres Schema for High-Frequency Market Microstructure & Order Flow Simulator

CREATE TABLE IF NOT EXISTS simulation_runs (
    run_id UUID PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    seed BIGINT NOT NULL,
    duration_ns BIGINT NOT NULL,
    total_events BIGINT NOT NULL,
    total_trades BIGINT NOT NULL,
    maker_fills BIGINT NOT NULL,
    toxic_maker_fills BIGINT NOT NULL,
    final_pnl DOUBLE PRECISION NOT NULL,
    realized_pnl DOUBLE PRECISION NOT NULL,
    unrealized_pnl DOUBLE PRECISION NOT NULL,
    final_inventory BIGINT NOT NULL,
    max_inventory BIGINT NOT NULL,
    spread_capture DOUBLE PRECISION NOT NULL,
    adverse_selection_cost DOUBLE PRECISION NOT NULL,
    net_markout DOUBLE PRECISION NOT NULL,
    fill_rate DOUBLE PRECISION NOT NULL,
    throughput_eps DOUBLE PRECISION NOT NULL,
    config_json JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS trades (
    id BIGSERIAL PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
    trade_id BIGINT NOT NULL,
    timestamp_ns BIGINT NOT NULL,
    price DOUBLE PRECISION NOT NULL,
    price_ticks BIGINT NOT NULL,
    quantity BIGINT NOT NULL,
    aggressor_side TEXT NOT NULL CHECK (aggressor_side IN ('BUY', 'SELL')),
    is_maker_fill BOOLEAN NOT NULL,
    is_toxic BOOLEAN NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_trades_run_ts ON trades (run_id, timestamp_ns);

CREATE TABLE IF NOT EXISTS l2_snapshots (
    id BIGSERIAL PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
    timestamp_ns BIGINT NOT NULL,
    best_bid DOUBLE PRECISION NOT NULL,
    best_ask DOUBLE PRECISION NOT NULL,
    mid_price DOUBLE PRECISION NOT NULL,
    spread_ticks DOUBLE PRECISION NOT NULL,
    microprice DOUBLE PRECISION NOT NULL,
    bid_depth_l1 BIGINT NOT NULL,
    ask_depth_l1 BIGINT NOT NULL,
    bid_depth_l5 BIGINT NOT NULL,
    ask_depth_l5 BIGINT NOT NULL,
    imbalance DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_l2_snapshots_run_ts ON l2_snapshots (run_id, timestamp_ns);

CREATE TABLE IF NOT EXISTS strategy_metrics (
    id BIGSERIAL PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
    timestamp_ns BIGINT NOT NULL,
    inventory BIGINT NOT NULL,
    cash DOUBLE PRECISION NOT NULL,
    realized_pnl DOUBLE PRECISION NOT NULL,
    unrealized_pnl DOUBLE PRECISION NOT NULL,
    total_pnl DOUBLE PRECISION NOT NULL,
    reservation_price DOUBLE PRECISION NOT NULL,
    quoted_bid DOUBLE PRECISION NOT NULL,
    quoted_ask DOUBLE PRECISION NOT NULL,
    spread_capture DOUBLE PRECISION NOT NULL,
    adverse_selection_cost DOUBLE PRECISION NOT NULL,
    net_markout DOUBLE PRECISION NOT NULL,
    fill_rate DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_strategy_metrics_run_ts ON strategy_metrics (run_id, timestamp_ns);
