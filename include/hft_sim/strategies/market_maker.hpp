#pragma once

#include "hft_sim/core/config.hpp"
#include "hft_sim/core/types.hpp"
#include "hft_sim/matching/matching_engine.hpp"
#include "hft_sim/matching/trade.hpp"
#include "hft_sim/orderbook/order_book.hpp"

#include <cstdint>
#include <deque>

namespace hft_sim {

struct StrategyStateSnapshot {
    TimestampNs timestamp{0};
    Quantity inventory{0};
    double cash{0.0};
    double realized_pnl{0.0};
    double unrealized_pnl{0.0};
    double total_pnl{0.0};
    double reservation_price{0.0};
    double quoted_bid{0.0};
    double quoted_ask{0.0};
    double spread_capture{0.0};
    double adverse_selection_cost{0.0};
    double net_markout{0.0};
    double fill_rate{0.0};
};

/// Inventory-aware Avellaneda-Stoikov market-making strategy with adverse selection tracking.
class MarketMakerStrategy {
public:
    MarketMakerStrategy(const SimulationConfig& config,
                        OrderBook& book,
                        MatchingEngine& matching);

    /// Periodic quote-refresh callback invoked on StrategyTick.
    void on_tick(TimestampNs ts);

    /// Trade notification callback; processes fills where maker is resting or aggressor.
    void on_trade(const Trade& trade);

    /// Evaluates any remaining pending adverse selection markouts at end of simulation.
    void finalize(TimestampNs end_ts);

    /// Pure calculation helpers (also directly testable).
    [[nodiscard]] double compute_reservation_price_ticks(double mid_ticks) const noexcept;
    [[nodiscard]] double compute_optimal_spread_ticks() const noexcept;

    [[nodiscard]] StrategyStateSnapshot snapshot(TimestampNs ts) const noexcept;

    [[nodiscard]] Quantity inventory() const noexcept { return inventory_; }
    [[nodiscard]] Quantity max_abs_inventory() const noexcept { return max_abs_inventory_; }
    [[nodiscard]] double cash() const noexcept { return cash_; }
    [[nodiscard]] double realized_pnl() const noexcept { return realized_pnl_; }
    [[nodiscard]] double unrealized_pnl() const noexcept;
    [[nodiscard]] double total_pnl() const noexcept { return realized_pnl_ + unrealized_pnl(); }
    [[nodiscard]] double spread_capture() const noexcept { return spread_capture_; }
    [[nodiscard]] double adverse_selection_cost() const noexcept { return adverse_selection_cost_; }
    [[nodiscard]] double net_markout() const noexcept { return spread_capture_ - adverse_selection_cost_; }
    [[nodiscard]] uint64_t quotes_submitted() const noexcept { return quotes_submitted_; }
    [[nodiscard]] uint64_t quotes_cancelled() const noexcept { return quotes_cancelled_; }
    [[nodiscard]] uint64_t fills_count() const noexcept { return fills_count_; }
    [[nodiscard]] uint64_t toxic_fills_count() const noexcept { return toxic_fills_count_; }
    [[nodiscard]] Quantity filled_volume() const noexcept { return filled_volume_; }
    [[nodiscard]] Quantity quoted_volume() const noexcept { return quoted_volume_; }
    [[nodiscard]] Quantity toxic_filled_volume() const noexcept { return toxic_filled_volume_; }
    [[nodiscard]] double fill_rate() const noexcept;
    [[nodiscard]] PriceTicks current_bid_ticks() const noexcept { return quoted_bid_ticks_; }
    [[nodiscard]] PriceTicks current_ask_ticks() const noexcept { return quoted_ask_ticks_; }
    [[nodiscard]] double current_sigma_ticks() const noexcept { return sigma_ticks_; }

private:
    struct PendingAdverseEval {
        TimestampNs eval_ts{0};
        Side maker_side{Side::Buy};
        double fill_mid_price{0.0};
        Quantity quantity{0};
    };

    OrderId next_maker_order_id() noexcept;
    double current_mid_price() const noexcept;
    void update_volatility(double mid_ticks, TimestampNs ts) noexcept;
    void update_quote_side(Side side, bool should_quote, PriceTicks target_ticks, Quantity target_qty, TimestampNs ts);
    void apply_fill(Side side, double fill_price, Quantity qty);
    void evaluate_adverse_selection(TimestampNs current_ts, bool force_flush);

    const SimulationConfig& config_;
    OrderBook& book_;
    MatchingEngine& matching_;

    uint64_t next_seq_{1};
    OrderId active_bid_id_{kInvalidOrderId};
    OrderId active_ask_id_{kInvalidOrderId};
    PriceTicks quoted_bid_ticks_{kInvalidPrice};
    PriceTicks quoted_ask_ticks_{kInvalidPrice};

    Quantity inventory_{0};
    Quantity max_abs_inventory_{0};
    double avg_entry_price_{0.0};
    double cash_{0.0};
    double realized_pnl_{0.0};

    double sigma_ticks_{1.0};
    double last_mid_ticks_{0.0};
    TimestampNs last_vol_ts_{0};
    bool has_last_mid_{false};
    double last_reservation_price_{0.0};

    uint64_t quotes_submitted_{0};
    uint64_t quotes_cancelled_{0};
    uint64_t fills_count_{0};
    uint64_t toxic_fills_count_{0};
    Quantity quoted_volume_{0};
    Quantity filled_volume_{0};
    Quantity toxic_filled_volume_{0};

    double spread_capture_{0.0};
    double adverse_selection_cost_{0.0};
    std::deque<PendingAdverseEval> pending_adverse_evals_;
};

}  // namespace hft_sim
