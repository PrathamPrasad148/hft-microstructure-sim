#pragma once

#include "hft_sim/core/config.hpp"
#include "hft_sim/matching/trade.hpp"
#include "hft_sim/orderbook/order.hpp"
#include "hft_sim/strategies/market_maker.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hft_sim {

struct OrderArrivalRecord {
    TimestampNs timestamp{0};
    size_t dimension{0};
    OrderType order_type{OrderType::Limit};
    Side side{Side::Buy};
    PriceTicks price_ticks{0};
    Quantity quantity{0};
    bool is_toxic{false};
};

struct SimulationSummary {
    std::string run_id;
    uint64_t seed{0};
    TimestampNs duration_ns{0};
    uint64_t total_events{0};
    uint64_t total_trades{0};
    uint64_t maker_fills{0};
    uint64_t toxic_maker_fills{0};
    double final_pnl{0.0};
    double realized_pnl{0.0};
    double unrealized_pnl{0.0};
    Quantity final_inventory{0};
    Quantity max_inventory{0};
    double spread_capture{0.0};
    double adverse_selection_cost{0.0};
    double net_markout{0.0};
    double fill_rate{0.0};
    double wall_time_ms{0.0};
    double throughput_eps{0.0};
    bool invariants_verified{false};
};

/// Buffers and exports simulation arrivals, trades, L2 snapshots, strategy metrics, and run summary.
class TelemetryExporter {
public:
    explicit TelemetryExporter(double tick_size) noexcept : tick_size_(tick_size) {}

    void record_order_arrival(const OrderArrivalRecord& arrival);
    void record_trade(const Trade& trade);
    void record_l2_snapshot(const L2Snapshot& snapshot);
    void record_strategy_metric(const StrategyStateSnapshot& metric);

    void export_all(const std::string& output_dir,
                    const SimulationSummary& summary,
                    const SimulationConfig& config) const;

    [[nodiscard]] const std::vector<OrderArrivalRecord>& order_arrivals() const noexcept { return arrivals_; }
    [[nodiscard]] const std::vector<Trade>& trades() const noexcept { return trades_; }
    [[nodiscard]] const std::vector<L2Snapshot>& snapshots() const noexcept { return snapshots_; }
    [[nodiscard]] const std::vector<StrategyStateSnapshot>& metrics() const noexcept { return metrics_; }

private:
    double tick_size_;
    std::vector<OrderArrivalRecord> arrivals_;
    std::vector<Trade> trades_;
    std::vector<L2Snapshot> snapshots_;
    std::vector<StrategyStateSnapshot> metrics_;
};

}  // namespace hft_sim
