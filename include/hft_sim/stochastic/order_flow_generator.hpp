#pragma once

#include "hft_sim/core/config.hpp"
#include "hft_sim/core/event_engine.hpp"
#include "hft_sim/core/prng.hpp"
#include "hft_sim/matching/matching_engine.hpp"
#include "hft_sim/orderbook/order_book.hpp"
#include "hft_sim/stochastic/hawkes_process.hpp"

#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

namespace hft_sim {

/// Generates realistic Hawkes-clustered limit/market/cancel/modify order flow
/// and Markov-modulated toxic (informed) flow bursts.
class OrderFlowGenerator {
public:
    using ArrivalCallback = std::function<void(TimestampNs, size_t, OrderType, Side, PriceTicks, Quantity, bool)>;

    OrderFlowGenerator(const SimulationConfig& config,
                       DeterministicRng& rng,
                       EventEngine& engine,
                       OrderBook& book);

    void set_arrival_callback(ArrivalCallback cb);

    /// Populates initial resting depth around initial_mid_price and schedules initial events.
    void initialize();

    /// Handlers invoked by EventEngine.
    void on_flow_arrival(const Event& ev);
    void on_regime_switch(const Event& ev);
    void schedule_next_maintenance(TimestampNs from_ts);

    /// Callbacks to keep active background order index synchronized when orders rest/fill/cancel.
    void on_order_rested(OrderId order_id, ParticipantId participant_id);
    void on_order_removed(OrderId order_id, ParticipantId participant_id);

    [[nodiscard]] size_t active_background_order_count() const noexcept { return active_bg_orders_.size(); }

    [[nodiscard]] FlowRegime current_regime() const noexcept { return regime_; }
    [[nodiscard]] PriceTicks fundamental_price_ticks() const noexcept { return fundamental_ticks_; }
    [[nodiscard]] uint64_t toxic_orders_generated() const noexcept { return toxic_orders_generated_; }
    [[nodiscard]] uint64_t total_orders_generated() const noexcept { return total_orders_generated_; }
    [[nodiscard]] const HawkesProcess& hawkes() const noexcept { return hawkes_; }

private:
    OrderId next_background_order_id() noexcept;
    OrderId next_informed_order_id() noexcept;
    Quantity sample_order_size();
    PriceTicks sample_limit_price(Side side, bool is_toxic);

    void schedule_next_hawkes_arrival();
    void schedule_next_regime_switch(TimestampNs from_ts);
    void update_regime_multipliers();

    const SimulationConfig& config_;
    DeterministicRng& rng_;
    EventEngine& engine_;
    OrderBook& book_;

    HawkesProcess hawkes_;
    FlowRegime regime_{FlowRegime::Normal};
    PriceTicks fundamental_ticks_{0};
    TimestampNs end_time_ns_{0};

    uint64_t next_bg_seq_{1};
    uint64_t next_inf_seq_{1};
    uint64_t toxic_orders_generated_{0};
    uint64_t total_orders_generated_{0};

    std::vector<OrderId> active_bg_orders_;
    std::unordered_map<OrderId, size_t> bg_order_pos_;
    ArrivalCallback on_arrival_;
};

}  // namespace hft_sim
