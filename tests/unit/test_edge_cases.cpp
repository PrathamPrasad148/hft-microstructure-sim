#include "hft_sim/core/config.hpp"
#include "hft_sim/core/simulator.hpp"
#include "hft_sim/matching/matching_engine.hpp"
#include "hft_sim/orderbook/order_book.hpp"
#include "hft_sim/strategies/market_maker.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("Red-team edge-case assertion failed: " + msg);
    }
}

void test_zero_and_one_ns_duration() {
    namespace fs = std::filesystem;
    const fs::path out_dir = fs::temp_directory_path() / "hft_redteam_zero_dur";
    fs::remove_all(out_dir);

    for (double dur : {0.0, 1e-9}) {
        hft_sim::SimulationConfig cfg;
        cfg.simulation.duration_seconds = dur;
        cfg.telemetry.output_dir = out_dir.string();
        hft_sim::Simulator sim(cfg);
        const auto s = sim.run(true);
        check(s.invariants_verified, "invariants verified at extreme short duration");
        check(std::isfinite(s.final_pnl) && std::isfinite(s.adverse_selection_cost) &&
                  std::isfinite(s.spread_capture) && std::isfinite(s.net_markout),
              "metrics finite at extreme short duration");
        check(fs::exists(out_dir / "run_summary.json"), "summary exported at extreme short duration");
    }
    fs::remove_all(out_dir);
}

void test_empty_and_one_sided_book() {
    // 1. Empty initial book + zero Hawkes intensity (must not infinite-loop!)
    {
        hft_sim::SimulationConfig cfg;
        cfg.simulation.duration_seconds = 0.2;
        cfg.order_book.initial_levels = 0;
        cfg.order_book.initial_qty_per_level = 0;
        cfg.hawkes.mu = {0.0, 0.0, 0.0, 0.0};
        cfg.toxic_flow.enabled = false;
        hft_sim::Simulator sim(cfg);
        const auto s = sim.run(false);
        check(s.invariants_verified && std::isfinite(s.final_pnl), "empty book zero-flow simulation terminates cleanly");
    }

    // 2. Market orders hitting empty & one-sided OrderBook + MarketMakerStrategy
    {
        hft_sim::SimulationConfig cfg;
        hft_sim::OrderBook book;
        hft_sim::MatchingEngine engine(book);
        hft_sim::MarketMakerStrategy mm(cfg, book, engine);

        const auto snap_empty = book.get_l2_snapshot(0, 5, cfg.simulation.tick_size);
        check(snap_empty.best_bid == hft_sim::kInvalidPrice && snap_empty.best_ask == hft_sim::kInvalidPrice,
              "empty book BBO invalid sentinel");
        check(std::isfinite(snap_empty.mid_price) && std::isfinite(snap_empty.microprice) &&
                  std::isfinite(snap_empty.imbalance),
              "empty book snapshot has zero NaNs");

        const auto mkt_empty = engine.submit_market_order({1, 2, hft_sim::Side::Buy, 0, 50, 50, 10, false});
        check(mkt_empty.accepted && mkt_empty.filled_qty == 0 && !mkt_empty.resting_on_book,
              "market order on empty book fills 0 cleanly");
        mm.on_tick(10);  // Must not crash or quote on empty book.
        check(mm.current_bid_ticks() == hft_sim::kInvalidPrice && mm.current_ask_ticks() == hft_sim::kInvalidPrice,
              "maker abstains on empty book");

        // One-sided book: only Bids resting at 10000
        check(engine.submit_limit_order({2, 2, hft_sim::Side::Buy, 10000, 100, 100, 20, false}).resting_on_book,
              "single bid rests");
        const auto mkt_no_asks = engine.submit_market_order({3, 2, hft_sim::Side::Buy, 0, 50, 50, 30, false});
        check(mkt_no_asks.filled_qty == 0, "buy market on bid-only book fills 0");
        const auto snap_one_sided = book.get_l2_snapshot(40, 5, cfg.simulation.tick_size);
        check(std::isfinite(snap_one_sided.mid_price) && std::isfinite(snap_one_sided.microprice),
              "one-sided book snapshot finite");
        mm.on_tick(50);
        check(book.verify_invariants(), "invariants hold after one-sided maker tick");
    }
}

void test_extreme_inventory_limits() {
    for (hft_sim::Quantity max_inv : {hft_sim::Quantity{0}, hft_sim::Quantity{1}}) {
        for (hft_sim::Quantity q_size : {hft_sim::Quantity{1}, hft_sim::Quantity{20}}) {
            hft_sim::SimulationConfig cfg;
            cfg.simulation.seed = 999ULL;
            cfg.simulation.duration_seconds = 2.0;
            cfg.strategy.max_inventory = max_inv;
            cfg.strategy.quote_size = q_size;
            hft_sim::Simulator sim(cfg);
            const auto s = sim.run(false);
            check(s.max_inventory <= max_inv,
                  "max_inventory breached for max_inv=" + std::to_string(max_inv) +
                      ", q_size=" + std::to_string(q_size));
            check(std::abs(s.final_inventory) <= max_inv, "final_inventory within limit");
        }
    }
}

void test_end_of_horizon_markout_truncation() {
    hft_sim::SimulationConfig cfg;
    cfg.strategy.adverse_selection_horizon_ms = 500;
    hft_sim::OrderBook book;
    hft_sim::MatchingEngine engine(book);
    hft_sim::MarketMakerStrategy mm(cfg, book, engine);

    book.add_resting_order({100, 2, hft_sim::Side::Buy, 9999, 50, 50, 0, false});
    book.add_resting_order({101, 2, hft_sim::Side::Sell, 10001, 50, 50, 0, false});

    // Fills right before and at end_ts (100ms), well within 500ms markout horizon.
    mm.on_trade({1, 99'000'000, 501, 502, hft_sim::kInformedParticipantId, hft_sim::kMakerParticipantId,
                 hft_sim::Side::Sell, 9999, 10, true, false, 10000.0});
    mm.on_trade({2, 100'000'000, 503, 504, hft_sim::kInformedParticipantId, hft_sim::kMakerParticipantId,
                 hft_sim::Side::Buy, 10001, 10, true, false, 10000.0});
    mm.finalize(100'000'000);

    check(std::isfinite(mm.spread_capture()) && std::isfinite(mm.adverse_selection_cost()) &&
              std::isfinite(mm.net_markout()),
          "truncated horizon markouts remain finite");
    check(std::abs(mm.net_markout() - (mm.spread_capture() - mm.adverse_selection_cost())) < 1e-12,
          "markout identity preserved after horizon flush");
}

void test_malformed_configs_throw_cleanly() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "hft_redteam_bad_yaml";
    fs::create_directories(tmp_dir);

    auto expect_throw = [](auto&& fn, const std::string& label) {
        bool threw = false;
        try {
            fn();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "expected exception for " + label);
    };

    expect_throw([]() { (void)hft_sim::SimulationConfig::load_from_yaml("nonexistent_config_file_xyz.yaml"); },
                 "missing YAML file");

    const auto write_and_load = [&](const std::string& name, const std::string& content) {
        const fs::path p = tmp_dir / name;
        std::ofstream ofs(p);
        ofs << content;
        ofs.close();
        (void)hft_sim::SimulationConfig::load_from_yaml(p.string());
    };

    expect_throw([&]() { write_and_load("bad_tick.yaml", "simulation:\n  tick_size: 0.0\n"); }, "zero tick_size");
    expect_throw([&]() { write_and_load("neg_dur.yaml", "simulation:\n  duration_seconds: -1.0\n"); }, "negative duration");
    expect_throw([&]() { write_and_load("overflow_dur.yaml", "simulation:\n  duration_seconds: 1e15\n"); }, "overflowing duration");
    expect_throw([&]() { write_and_load("nan_dur.yaml", "simulation:\n  duration_seconds: NaN\n"); }, "NaN duration");
    expect_throw([&]() { write_and_load("inf_tick.yaml", "simulation:\n  tick_size: inf\n"); }, "Inf tick_size");
    expect_throw([&]() { write_and_load("i32_overflow.yaml", "order_book:\n  initial_levels: 4294967297\n"); }, "32-bit int overflow");
    expect_throw([&]() { write_and_load("neg_qty.yaml", "order_book:\n  initial_qty_per_level: -10\n"); }, "negative qty");
    expect_throw([&]() { write_and_load("empty_out.yaml", "telemetry:\n  output_dir: \"\"\n"); }, "empty output_dir");
    expect_throw([&]() { write_and_load("bad_seed.yaml", "simulation:\n  seed: 42abc\n"); }, "trailing chars in seed");
    expect_throw([&]() { write_and_load("bad_mu.yaml", "hawkes:\n  mu: [10.0, 20.0]\n"); }, "wrong mu length");
    expect_throw([&]() { write_and_load("huge_mu.yaml", "hawkes:\n  mu: [1000000.0, 10.0, 10.0, 10.0]\n"); }, "excessive mu intensity");
    expect_throw([&]() {
        write_and_load("supercrit.yaml",
                       "hawkes:\n  alpha: [[200,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]]\n  beta: [[100,100,100,100],[100,100,100,100],[100,100,100,100],[100,100,100,100]]\n");
    }, "supercritical Hawkes spectral radius >= 1");
    expect_throw([&]() { write_and_load("huge_mult.yaml", "toxic_flow:\n  toxic_intensity_multiplier: 10000.0\n"); }, "excessive toxic multiplier");
    expect_throw([&]() { write_and_load("no_colon.yaml", "simulation:\n  invalid_line_without_colon\n"); }, "missing colon");

    {
        std::string huge_yaml = "simulation:\n";
        for (int k = 0; k < 10'050; ++k) {
            huge_yaml += "  seed: 42\n";
        }
        expect_throw([&]() { write_and_load("huge.yaml", huge_yaml); }, "oversized YAML (>10000 lines)");
    }

    fs::remove_all(tmp_dir);
}

}  // namespace

int main() {
    try {
        test_zero_and_one_ns_duration();
        test_empty_and_one_sided_book();
        test_extreme_inventory_limits();
        test_end_of_horizon_markout_truncation();
        test_malformed_configs_throw_cleanly();
        std::cout << "[PASS] test_edge_cases\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] test_edge_cases: " << ex.what() << "\n";
        return 1;
    }
}
