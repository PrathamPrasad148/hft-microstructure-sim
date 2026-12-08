#pragma once

#include "hft_sim/core/types.hpp"

#include <array>
#include <cstdint>
#include <string>

namespace hft_sim {

struct SimulationParams {
    uint64_t seed{42ULL};
    double duration_seconds{10.0};
    double tick_size{0.01};
    double initial_mid_price{100.00};
    Quantity lot_size{10};
};

struct OrderBookParams {
    int initial_levels{10};
    Quantity initial_qty_per_level{100};
    int64_t snapshot_interval_ms{50};
    int l2_depth_levels{5};
};

struct HawkesParams {
    // Dimensions: 0 = BuyLimit, 1 = SellLimit, 2 = BuyMarket, 3 = SellMarket
    std::array<double, 4> mu{120.0, 120.0, 35.0, 35.0};
    std::array<std::array<double, 4>, 4> alpha{{
        {{35.0, 5.0, 15.0, 2.0}},
        {{5.0, 35.0, 2.0, 15.0}},
        {{20.0, 3.0, 25.0, 2.0}},
        {{3.0, 20.0, 2.0, 25.0}}
    }};
    std::array<std::array<double, 4>, 4> beta{{
        {{120.0, 120.0, 120.0, 120.0}},
        {{120.0, 120.0, 120.0, 120.0}},
        {{140.0, 140.0, 140.0, 140.0}},
        {{140.0, 140.0, 140.0, 140.0}}
    }};
    double cancel_rate_per_order{2.5};
    double modify_rate_per_order{1.0};
    double limit_offset_mean_ticks{2.0};
    double order_size_mean{25.0};
    double order_size_std{12.0};
};

struct ToxicFlowParams {
    bool enabled{true};
    double mean_normal_duration_ms{800.0};
    double mean_toxic_duration_ms{150.0};
    double toxic_buy_prob{0.5};
    double toxic_intensity_multiplier{4.5};
    PriceTicks toxic_price_jump_ticks{2};
};

struct StrategyParams {
    bool enabled{true};
    bool inventory_skew_enabled{true};
    int64_t tick_interval_ms{5};
    double gamma{0.08};
    double kappa{1.5};
    double sigma_ticks{1.8};
    double horizon_seconds{1.0};
    Quantity max_inventory{200};
    Quantity quote_size{20};
    PriceTicks min_spread_ticks{1};
    PriceTicks max_spread_ticks{12};
    double vol_ewma_alpha{0.05};
    int64_t adverse_selection_horizon_ms{100};
};

struct TelemetryParams {
    std::string output_dir{"data/simulated"};
    bool export_order_arrivals{true};
    bool export_trades{true};
    bool export_l2_snapshots{true};
    bool export_strategy_metrics{true};
    int64_t metrics_interval_ms{25};
};

struct SimulationConfig {
    SimulationParams simulation{};
    OrderBookParams order_book{};
    HawkesParams hawkes{};
    ToxicFlowParams toxic_flow{};
    StrategyParams strategy{};
    TelemetryParams telemetry{};

    [[nodiscard]] static SimulationConfig load_from_yaml(const std::string& path);
    void validate() const;
    [[nodiscard]] std::string to_json() const;
};

}  // namespace hft_sim
