#include "hft_sim/core/config.hpp"
#include "hft_sim/core/event_engine.hpp"
#include "hft_sim/core/prng.hpp"
#include "hft_sim/core/simulator.hpp"
#include "hft_sim/matching/matching_engine.hpp"
#include "hft_sim/orderbook/order_book.hpp"
#include "hft_sim/stochastic/order_flow_generator.hpp"
#include "hft_sim/strategies/market_maker.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("PnL/Toxic Audit failed: " + msg);
    }
}

struct ToxicAuditMetrics {
    hft_sim::SimulationSummary summary;
    hft_sim::Quantity filled_volume{0};
    double inventory_variance{0.0};
    double max_pnl_conservation_error{0.0};
};

ToxicAuditMetrics run_instrumented_toxic_sim(const hft_sim::SimulationConfig& cfg) {
    hft_sim::DeterministicRng rng(cfg.simulation.seed);
    hft_sim::EventEngine engine;
    hft_sim::OrderBook book;
    hft_sim::MatchingEngine matching(book);
    hft_sim::OrderFlowGenerator flow(cfg, rng, engine, book);
    hft_sim::MarketMakerStrategy strategy(cfg, book, matching);

    const hft_sim::TimestampNs duration_ns =
        static_cast<hft_sim::TimestampNs>(std::llround(cfg.simulation.duration_seconds * 1e9));
    const hft_sim::TimestampNs strategy_interval_ns =
        std::max<hft_sim::TimestampNs>(1, cfg.strategy.tick_interval_ms) * hft_sim::kNsPerMillisecond;

    double max_conservation_err = 0.0;
    std::vector<double> inventories;
    inventories.reserve(4096);

    auto check_conservation = [&]() {
        const double mid_ticks = book.mid_price_ticks();
        const double mid = (mid_ticks > 0.0) ? (mid_ticks * cfg.simulation.tick_size) : cfg.simulation.initial_mid_price;
        const double lhs = strategy.realized_pnl() + strategy.unrealized_pnl();
        const double rhs = strategy.cash() + static_cast<double>(strategy.inventory()) * mid;
        const double err = std::abs(lhs - rhs);
        max_conservation_err = std::max(max_conservation_err, err);
        check(err < 1e-7, "PnL conservation drift detected: err=" + std::to_string(err));
    };

    matching.set_trade_callback([&](const hft_sim::Trade& trade) {
        strategy.on_trade(trade);
        check_conservation();
    });

    matching.set_order_removed_callback([&](hft_sim::OrderId oid, hft_sim::ParticipantId pid) {
        flow.on_order_removed(oid, pid);
    });

    engine.register_handler(hft_sim::EventType::LimitOrder, [&](const hft_sim::Event& ev) {
        hft_sim::Order ord{ev.order_id, ev.participant_id, ev.side, ev.price, ev.quantity, ev.quantity, ev.timestamp, ev.is_toxic};
        const auto rpt = matching.submit_limit_order(ord);
        if (rpt.resting_on_book) flow.on_order_rested(ev.order_id, ev.participant_id);
        else flow.on_order_removed(ev.order_id, ev.participant_id);
    });

    engine.register_handler(hft_sim::EventType::MarketOrder, [&](const hft_sim::Event& ev) {
        hft_sim::Order ord{ev.order_id, ev.participant_id, ev.side, 0, ev.quantity, ev.quantity, ev.timestamp, ev.is_toxic};
        matching.submit_market_order(ord);
    });

    engine.register_handler(hft_sim::EventType::CancelOrder, [&](const hft_sim::Event& ev) {
        if (ev.order_id != hft_sim::kInvalidOrderId && !matching.cancel_order(ev.order_id)) {
            flow.on_order_removed(ev.order_id, ev.participant_id);
        }
        flow.schedule_next_maintenance(ev.timestamp);
    });

    engine.register_handler(hft_sim::EventType::ModifyOrder, [&](const hft_sim::Event& ev) {
        if (ev.order_id != hft_sim::kInvalidOrderId && ev.new_quantity > 0) {
            const auto rpt = matching.modify_order(ev.order_id, ev.new_price, ev.new_quantity, ev.timestamp);
            if (rpt.resting_on_book) flow.on_order_rested(ev.order_id, ev.participant_id);
            else flow.on_order_removed(ev.order_id, ev.participant_id);
        }
        flow.schedule_next_maintenance(ev.timestamp);
    });

    engine.register_handler(hft_sim::EventType::FlowArrival, [&](const hft_sim::Event& ev) { flow.on_flow_arrival(ev); });
    engine.register_handler(hft_sim::EventType::RegimeSwitch, [&](const hft_sim::Event& ev) { flow.on_regime_switch(ev); });

    engine.register_handler(hft_sim::EventType::StrategyTick, [&](const hft_sim::Event& ev) {
        strategy.on_tick(ev.timestamp);
        check_conservation();
        inventories.push_back(static_cast<double>(strategy.inventory()));
        const hft_sim::TimestampNs next_ts = ev.timestamp + strategy_interval_ns;
        if (next_ts <= duration_ns) {
            hft_sim::Event next{};
            next.timestamp = next_ts;
            next.type = hft_sim::EventType::StrategyTick;
            engine.schedule(next);
        }
    });

    flow.initialize();
    if (strategy_interval_ns <= duration_ns) {
        hft_sim::Event st{};
        st.timestamp = strategy_interval_ns;
        st.type = hft_sim::EventType::StrategyTick;
        engine.schedule(st);
    }

    engine.run_until(duration_ns);
    strategy.finalize(duration_ns);
    check_conservation();
    check(book.verify_invariants(), "book invariants hold at end of toxic run");

    double mean_inv = 0.0;
    for (double q : inventories) mean_inv += q;
    mean_inv /= static_cast<double>(inventories.size());
    double var_inv = 0.0;
    for (double q : inventories) {
        const double d = q - mean_inv;
        var_inv += d * d;
    }
    var_inv /= static_cast<double>(std::max<size_t>(1, inventories.size() - 1));

    ToxicAuditMetrics out{};
    out.summary.total_events = engine.total_events_processed();
    out.summary.total_trades = matching.total_trades();
    out.summary.maker_fills = strategy.fills_count();
    out.summary.toxic_maker_fills = strategy.toxic_fills_count();
    out.summary.final_pnl = strategy.total_pnl();
    out.summary.realized_pnl = strategy.realized_pnl();
    out.summary.unrealized_pnl = strategy.unrealized_pnl();
    out.summary.final_inventory = strategy.inventory();
    out.summary.max_inventory = strategy.max_abs_inventory();
    out.summary.spread_capture = strategy.spread_capture();
    out.summary.adverse_selection_cost = strategy.adverse_selection_cost();
    out.summary.net_markout = strategy.net_markout();
    out.summary.fill_rate = strategy.fill_rate();
    out.filled_volume = strategy.filled_volume();
    out.inventory_variance = var_inv;
    out.max_pnl_conservation_error = max_conservation_err;
    return out;
}

}  // namespace

int main() {
    try {
        hft_sim::SimulationConfig base_cfg;
        base_cfg.simulation.seed = 1337ULL;
        base_cfg.simulation.duration_seconds = 15.0;
        base_cfg.toxic_flow.enabled = true;
        base_cfg.toxic_flow.mean_normal_duration_ms = 250.0;
        base_cfg.toxic_flow.mean_toxic_duration_ms = 250.0;
        base_cfg.toxic_flow.toxic_intensity_multiplier = 7.0;
        base_cfg.toxic_flow.toxic_price_jump_ticks = 4;
        base_cfg.toxic_flow.toxic_buy_prob = 0.65;

        base_cfg.strategy.enabled = true;
        base_cfg.strategy.gamma = 0.15;
        base_cfg.strategy.kappa = 2.0;
        base_cfg.strategy.sigma_ticks = 2.0;
        base_cfg.strategy.horizon_seconds = 1.0;
        base_cfg.strategy.max_inventory = 1000;
        base_cfg.strategy.quote_size = 20;

        auto naive_cfg = base_cfg;
        naive_cfg.strategy.inventory_skew_enabled = false;

        auto aware_cfg = base_cfg;
        aware_cfg.strategy.inventory_skew_enabled = true;

        const auto naive = run_instrumented_toxic_sim(naive_cfg);
        const auto aware = run_instrumented_toxic_sim(aware_cfg);

        // Also verify config parameter sensitivity (changing seed, tick_size, or hawkes.mu changes output).
        auto diff_hawkes_cfg = aware_cfg;
        diff_hawkes_cfg.hawkes.mu[0] *= 1.5;
        diff_hawkes_cfg.hawkes.mu[1] *= 1.5;
        const auto diff_hawkes = hft_sim::Simulator(diff_hawkes_cfg).run(false);
        check(diff_hawkes.total_events != aware.summary.total_events,
              "Changing hawkes.mu must change simulation event count");

        auto diff_tick_cfg = aware_cfg;
        diff_tick_cfg.simulation.tick_size = 0.05;
        const auto diff_tick = hft_sim::Simulator(diff_tick_cfg).run(false);
        check(std::abs(diff_tick.final_pnl - aware.summary.final_pnl) > 1e-6,
              "Changing tick_size must change dollar PnL");

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "=== Toxic Flow Audit: Naive Symmetric vs Inventory-Aware MM ===\n"
                  << "  PnL Conservation Max Err (Naive / Aware): "
                  << std::scientific << naive.max_pnl_conservation_error << " / "
                  << aware.max_pnl_conservation_error << std::fixed << "\n"
                  << "  [Naive Symmetric MM]   fills=" << naive.summary.maker_fills
                  << " (toxic=" << naive.summary.toxic_maker_fills << ", vol=" << naive.filled_volume << ")"
                  << ", max_inv=" << naive.summary.max_inventory
                  << ", inv_var=" << std::setprecision(1) << naive.inventory_variance
                  << ", spread_cap=" << std::setprecision(4) << naive.summary.spread_capture
                  << ", adv_sel_cost=" << naive.summary.adverse_selection_cost
                  << ", net_markout=" << naive.summary.net_markout
                  << ", final_pnl=" << naive.summary.final_pnl << "\n"
                  << "  [Inventory-Aware MM]   fills=" << aware.summary.maker_fills
                  << " (toxic=" << aware.summary.toxic_maker_fills << ", vol=" << aware.filled_volume << ")"
                  << ", max_inv=" << aware.summary.max_inventory
                  << ", inv_var=" << std::setprecision(1) << aware.inventory_variance
                  << ", spread_cap=" << std::setprecision(4) << aware.summary.spread_capture
                  << ", adv_sel_cost=" << aware.summary.adverse_selection_cost
                  << ", net_markout=" << aware.summary.net_markout
                  << ", final_pnl=" << aware.summary.final_pnl << "\n";

        check(std::abs(naive.summary.net_markout - (naive.summary.spread_capture - naive.summary.adverse_selection_cost)) < 1e-12,
              "Naive net_markout == spread_capture - adverse_selection_cost");
        check(std::abs(aware.summary.net_markout - (aware.summary.spread_capture - aware.summary.adverse_selection_cost)) < 1e-12,
              "Aware net_markout == spread_capture - adverse_selection_cost");
        check(aware.inventory_variance < naive.inventory_variance,
              "Inventory-aware MM must achieve strictly lower inventory variance than naive symmetric MM");
        check(aware.summary.max_inventory <= naive.summary.max_inventory,
              "Inventory-aware MM must achieve <= max inventory than naive symmetric MM");
        check(aware.summary.net_markout > naive.summary.net_markout,
              "Inventory-aware MM must achieve strictly higher net markout than naive symmetric MM");

        std::cout << "[PASS] test_audit_pnl_and_toxic\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] test_audit_pnl_and_toxic: " << ex.what() << "\n";
        return 1;
    }
}
