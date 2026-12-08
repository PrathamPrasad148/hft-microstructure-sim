#include "hft_sim/core/simulator.hpp"

#include "hft_sim/core/event_engine.hpp"
#include "hft_sim/core/prng.hpp"
#include "hft_sim/matching/matching_engine.hpp"
#include "hft_sim/orderbook/order_book.hpp"
#include "hft_sim/stochastic/order_flow_generator.hpp"
#include "hft_sim/strategies/market_maker.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace hft_sim {
namespace {

std::string make_uuid_v4_from_config(uint64_t seed, const std::string& config_json) {
    uint64_t cfg_hash = 14695981039346656037ULL;
    for (char ch : config_json) {
        cfg_hash ^= static_cast<uint64_t>(static_cast<unsigned char>(ch));
        cfg_hash *= 1099511628211ULL;
    }
    DeterministicRng id_rng(seed ^ cfg_hash ^ 0xA5A5A5A55A5A5A5AULL);
    uint64_t hi = id_rng.next_u64();
    uint64_t lo = id_rng.next_u64();
    // Set UUID version 4 and variant 10xx bits.
    hi = (hi & 0xFFFFFFFFFFFF0FFFULL) | 0x0000000000004000ULL;
    lo = (lo & 0x3FFFFFFFFFFFFFFFULL) | 0x8000000000000000ULL;

    std::ostringstream oss;
    oss << std::hex << std::setfill('0')
        << std::setw(8) << static_cast<uint32_t>(hi >> 32U) << "-"
        << std::setw(4) << static_cast<uint16_t>((hi >> 16U) & 0xFFFFU) << "-"
        << std::setw(4) << static_cast<uint16_t>(hi & 0xFFFFU) << "-"
        << std::setw(4) << static_cast<uint16_t>(lo >> 48U) << "-"
        << std::setw(12) << (lo & 0x0000FFFFFFFFFFFFULL);
    return oss.str();
}

}  // namespace

Simulator::Simulator(SimulationConfig config) : config_(std::move(config)) {
    config_.validate();
}

SimulationSummary Simulator::run(bool export_telemetry) {
    config_.validate();
    const auto wall_start = std::chrono::steady_clock::now();

    DeterministicRng rng(config_.simulation.seed);
    EventEngine engine;
    OrderBook book;
    MatchingEngine matching(book);
    OrderFlowGenerator flow(config_, rng, engine, book);
    MarketMakerStrategy strategy(config_, book, matching);
    TelemetryExporter telemetry(config_.simulation.tick_size);

    const TimestampNs duration_ns =
        static_cast<TimestampNs>(std::llround(config_.simulation.duration_seconds * static_cast<double>(kNsPerSecond)));
    const TimestampNs strategy_interval_ns =
        std::max<TimestampNs>(1, config_.strategy.tick_interval_ms) * kNsPerMillisecond;
    const TimestampNs snapshot_interval_ns =
        std::max<TimestampNs>(1, config_.order_book.snapshot_interval_ms) * kNsPerMillisecond;
    const TimestampNs metrics_interval_ns =
        std::max<TimestampNs>(1, config_.telemetry.metrics_interval_ms) * kNsPerMillisecond;

    bool all_invariants_ok = true;
    TimestampNs next_metrics_ts = metrics_interval_ns;

    matching.set_trade_callback([&](const Trade& trade) {
        strategy.on_trade(trade);
        telemetry.record_trade(trade);
    });

    matching.set_order_removed_callback([&](OrderId oid, ParticipantId pid) {
        flow.on_order_removed(oid, pid);
    });

    flow.set_arrival_callback([&](TimestampNs ts,
                                  size_t dim,
                                  OrderType ot,
                                  Side side,
                                  PriceTicks price_ticks,
                                  Quantity qty,
                                  bool is_toxic) {
        telemetry.record_order_arrival(OrderArrivalRecord{ts, dim, ot, side, price_ticks, qty, is_toxic});
    });

    engine.register_handler(EventType::LimitOrder, [&](const Event& ev) {
        Order ord{};
        ord.order_id = ev.order_id;
        ord.participant_id = ev.participant_id;
        ord.side = ev.side;
        ord.price = ev.price;
        ord.initial_qty = ev.quantity;
        ord.remaining_qty = ev.quantity;
        ord.entry_ts = ev.timestamp;
        ord.is_toxic = ev.is_toxic;

        const ExecutionReport rpt = matching.submit_limit_order(ord);
        if (rpt.resting_on_book) {
            flow.on_order_rested(ev.order_id, ev.participant_id);
        } else {
            flow.on_order_removed(ev.order_id, ev.participant_id);
        }
    });

    engine.register_handler(EventType::MarketOrder, [&](const Event& ev) {
        Order ord{};
        ord.order_id = ev.order_id;
        ord.participant_id = ev.participant_id;
        ord.side = ev.side;
        ord.price = 0;
        ord.initial_qty = ev.quantity;
        ord.remaining_qty = ev.quantity;
        ord.entry_ts = ev.timestamp;
        ord.is_toxic = ev.is_toxic;
        matching.submit_market_order(ord);
    });

    engine.register_handler(EventType::CancelOrder, [&](const Event& ev) {
        if (ev.order_id != kInvalidOrderId) {
            if (!matching.cancel_order(ev.order_id)) {
                flow.on_order_removed(ev.order_id, ev.participant_id);
            }
        }
        flow.schedule_next_maintenance(ev.timestamp);
    });

    engine.register_handler(EventType::ModifyOrder, [&](const Event& ev) {
        if (ev.order_id != kInvalidOrderId && ev.new_quantity > 0) {
            const ExecutionReport rpt = matching.modify_order(ev.order_id, ev.new_price, ev.new_quantity, ev.timestamp);
            if (rpt.resting_on_book) {
                flow.on_order_rested(ev.order_id, ev.participant_id);
            } else {
                flow.on_order_removed(ev.order_id, ev.participant_id);
            }
        }
        flow.schedule_next_maintenance(ev.timestamp);
    });

    engine.register_handler(EventType::FlowArrival, [&](const Event& ev) {
        flow.on_flow_arrival(ev);
    });

    engine.register_handler(EventType::RegimeSwitch, [&](const Event& ev) {
        flow.on_regime_switch(ev);
    });

    engine.register_handler(EventType::StrategyTick, [&](const Event& ev) {
        strategy.on_tick(ev.timestamp);
        if (ev.timestamp >= next_metrics_ts && ev.timestamp < duration_ns) {
            telemetry.record_strategy_metric(strategy.snapshot(ev.timestamp));
            next_metrics_ts += metrics_interval_ns;
        }
        const TimestampNs next_ts = ev.timestamp + strategy_interval_ns;
        if (next_ts <= duration_ns) {
            Event next{};
            next.timestamp = next_ts;
            next.type = EventType::StrategyTick;
            engine.schedule(next);
        }
    });

    engine.register_handler(EventType::SnapshotTick, [&](const Event& ev) {
        if (!book.verify_invariants()) {
            all_invariants_ok = false;
        }
        telemetry.record_l2_snapshot(
            book.get_l2_snapshot(ev.timestamp, config_.order_book.l2_depth_levels, config_.simulation.tick_size));
        const TimestampNs next_ts = ev.timestamp + snapshot_interval_ns;
        if (next_ts <= duration_ns) {
            Event next{};
            next.timestamp = next_ts;
            next.type = EventType::SnapshotTick;
            engine.schedule(next);
        }
    });

    flow.initialize();
    all_invariants_ok = all_invariants_ok && book.verify_invariants();

    // Schedule initial periodic strategy and L2 snapshot ticks.
    if (strategy_interval_ns <= duration_ns) {
        Event st{};
        st.timestamp = strategy_interval_ns;
        st.type = EventType::StrategyTick;
        engine.schedule(st);
    }
    if (snapshot_interval_ns <= duration_ns) {
        Event sn{};
        sn.timestamp = snapshot_interval_ns;
        sn.type = EventType::SnapshotTick;
        engine.schedule(sn);
    }

    engine.run_until(duration_ns);
    strategy.finalize(duration_ns);
    telemetry.record_strategy_metric(strategy.snapshot(duration_ns));

    if (!book.verify_invariants()) {
        all_invariants_ok = false;
    }
    if (!all_invariants_ok) {
        throw std::runtime_error("OrderBook invariant violation detected during simulation");
    }

    const auto wall_end = std::chrono::steady_clock::now();
    const double wall_sec = std::chrono::duration<double>(wall_end - wall_start).count();
    const double wall_ms = wall_sec * 1000.0;

    SimulationSummary summary{};
    summary.run_id = make_uuid_v4_from_config(config_.simulation.seed, config_.to_json());
    summary.seed = config_.simulation.seed;
    summary.duration_ns = duration_ns;
    summary.total_events = engine.total_events_processed();
    summary.total_trades = matching.total_trades();
    summary.maker_fills = strategy.fills_count();
    summary.toxic_maker_fills = strategy.toxic_fills_count();
    summary.final_pnl = strategy.total_pnl();
    summary.realized_pnl = strategy.realized_pnl();
    summary.unrealized_pnl = strategy.unrealized_pnl();
    summary.final_inventory = strategy.inventory();
    summary.max_inventory = strategy.max_abs_inventory();
    summary.spread_capture = strategy.spread_capture();
    summary.adverse_selection_cost = strategy.adverse_selection_cost();
    summary.net_markout = strategy.net_markout();
    summary.fill_rate = strategy.fill_rate();
    summary.wall_time_ms = wall_ms;
    summary.throughput_eps = (wall_sec > 0.0) ? (static_cast<double>(summary.total_events) / wall_sec) : 0.0;
    summary.invariants_verified = all_invariants_ok;

    if (export_telemetry) {
        telemetry.export_all(config_.telemetry.output_dir, summary, config_);
    }
    return summary;
}

}  // namespace hft_sim
