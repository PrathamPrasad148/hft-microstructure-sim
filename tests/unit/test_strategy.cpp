#include "hft_sim/core/config.hpp"
#include "hft_sim/matching/matching_engine.hpp"
#include "hft_sim/orderbook/order_book.hpp"
#include "hft_sim/strategies/market_maker.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("Assertion failed: " + msg);
    }
}

hft_sim::SimulationConfig make_test_config() {
    hft_sim::SimulationConfig cfg;
    cfg.simulation.tick_size = 0.01;
    cfg.simulation.initial_mid_price = 100.00;
    cfg.strategy.enabled = true;
    cfg.strategy.gamma = 0.1;
    cfg.strategy.kappa = 1.5;
    cfg.strategy.sigma_ticks = 2.0;
    cfg.strategy.horizon_seconds = 1.0;
    cfg.strategy.max_inventory = 40;
    cfg.strategy.quote_size = 20;
    cfg.strategy.min_spread_ticks = 1;
    cfg.strategy.max_spread_ticks = 10;
    cfg.strategy.adverse_selection_horizon_ms = 100;
    return cfg;
}

void seed_book_around(hft_sim::OrderBook& book, hft_sim::PriceTicks bid, hft_sim::PriceTicks ask) {
    book.clear();
    book.add_resting_order({9001, hft_sim::kBackgroundParticipantId, hft_sim::Side::Buy, bid, 100, 100, 0, false});
    book.add_resting_order({9002, hft_sim::kBackgroundParticipantId, hft_sim::Side::Sell, ask, 100, 100, 0, false});
}

void test_reservation_price_and_inventory_limits() {
    auto cfg = make_test_config();
    hft_sim::OrderBook book;
    hft_sim::MatchingEngine matching(book);
    hft_sim::MarketMakerStrategy mm(cfg, book, matching);
    matching.set_trade_callback([&](const hft_sim::Trade& t) { mm.on_trade(t); });

    seed_book_around(book, 9996, 10004);

    // At 0 inventory, reservation price == mid (10000).
    check(std::abs(mm.compute_reservation_price_ticks(10000.0) - 10000.0) < 1e-9, "zero-inv reservation == mid");
    mm.on_tick(1'000'000);
    const auto bid_0 = mm.current_bid_ticks();
    const auto ask_0 = mm.current_ask_ticks();
    check(bid_0 != hft_sim::kInvalidPrice && ask_0 != hft_sim::kInvalidPrice && bid_0 < ask_0, "quotes valid at 0 inv");

    // Buy 20 via aggressive sell hitting maker's resting bid -> inventory = +20.
    matching.submit_market_order({8001, hft_sim::kBackgroundParticipantId, hft_sim::Side::Sell, 0, 20, 20, 2'000'000, false});
    check(mm.inventory() == 20, "inventory increased to +20");
    check(mm.compute_reservation_price_ticks(10000.0) < 10000.0, "positive inventory lowers reservation price");

    // Hit maker's bid once more after refresh to reach max_inventory (40).
    mm.on_tick(3'000'000);
    matching.submit_market_order({8002, hft_sim::kBackgroundParticipantId, hft_sim::Side::Sell, 0, 20, 20, 4'000'000, false});
    check(mm.inventory() == 40, "inventory reached max +40");

    mm.on_tick(5'000'000);
    check(mm.current_bid_ticks() == hft_sim::kInvalidPrice, "bid quote disabled at max positive inventory");
    check(mm.current_ask_ticks() != hft_sim::kInvalidPrice, "ask quote remains active at max positive inventory");
}

void test_pnl_accounting_and_adverse_selection() {
    auto cfg = make_test_config();
    cfg.strategy.max_inventory = 1000;
    hft_sim::OrderBook book;
    hft_sim::MatchingEngine matching(book);
    hft_sim::MarketMakerStrategy mm(cfg, book, matching);

    seed_book_around(book, 9999, 10001);  // Mid = 100.00

    auto assert_identity = [&]() {
        const double mid = book.mid_price_ticks() * cfg.simulation.tick_size;
        const double total_from_components = mm.realized_pnl() + mm.unrealized_pnl();
        const double total_from_cash = mm.cash() + static_cast<double>(mm.inventory()) * mid;
        check(std::abs(total_from_components - total_from_cash) < 1e-8,
              "PnL identity realized + unrealized == cash + inventory * mid");
    };

    // Maker buys 20 @ 99.99
    mm.on_trade({1, 10'000'000, 7001, 1, hft_sim::kInformedParticipantId, hft_sim::kMakerParticipantId,
                 hft_sim::Side::Sell, 9999, 20, true, false});
    check(mm.inventory() == 20 && std::abs(mm.realized_pnl()) < 1e-9, "buy 20 @ 99.99");
    assert_identity();

    // Maker buys 20 @ 100.01 (avg entry = 100.00)
    mm.on_trade({2, 20'000'000, 7002, 2, hft_sim::kBackgroundParticipantId, hft_sim::kMakerParticipantId,
                 hft_sim::Side::Sell, 10001, 20, false, false});
    check(mm.inventory() == 40, "inventory == 40");
    assert_identity();

    // Mid moves to 100.05 (bid 10004, ask 10006)
    seed_book_around(book, 10004, 10006);
    assert_identity();

    // Maker sells 60 @ 100.06 -> closes 40 long at +0.06/share (= +2.40) and opens 20 short @ 100.06
    mm.on_trade({3, 30'000'000, 7003, 3, hft_sim::kBackgroundParticipantId, hft_sim::kMakerParticipantId,
                 hft_sim::Side::Buy, 10006, 60, false, false});
    check(mm.inventory() == -20, "flipped to -20 short");
    check(std::abs(mm.realized_pnl() - 2.40) < 1e-8, "realized PnL == 2.40");
    assert_identity();

    // Mid drops to 99.90 (bid 9989, ask 9991) -> short has unrealized gain, and earlier toxic buy suffered adverse selection!
    seed_book_around(book, 9989, 9991);
    assert_identity();

    // Close remaining short 20 @ 99.90 -> realized gain = 20 * (100.06 - 99.90) = +3.20 -> total realized = 5.60
    mm.on_trade({4, 40'000'000, 7004, 4, hft_sim::kBackgroundParticipantId, hft_sim::kMakerParticipantId,
                 hft_sim::Side::Sell, 9990, 20, false, false});
    check(mm.inventory() == 0 && std::abs(mm.realized_pnl() - 5.60) < 1e-8, "flat with realized PnL 5.60");
    check(std::abs(mm.unrealized_pnl()) < 1e-9, "zero unrealized when flat");
    assert_identity();

    // Test clean isolated spread capture + adverse selection calculation:
    hft_sim::MarketMakerStrategy mm_as(cfg, book, matching);
    seed_book_around(book, 9998, 10002);  // Mid = 100.00
    // Maker buys 10 @ 99.98 (pre-trade mid = 100.00 -> spread_capture = +0.02 * 10 = +0.20)
    mm_as.on_trade({10, 0, 7010, 10, hft_sim::kInformedParticipantId, hft_sim::kMakerParticipantId,
                    hft_sim::Side::Sell, 9998, 10, true, false, 10000.0});
    // At t = 150ms (> 100ms horizon), mid dropped to 99.95
    seed_book_around(book, 9994, 9996);
    mm_as.finalize(150'000'000);
    // Spread capture = (100.00 - 99.98) * 10 = +0.20
    // Adverse selection cost = (100.00 - 99.95) * 10 = +0.50
    // Net markout = 0.20 - 0.50 = -0.30
    check(std::abs(mm_as.spread_capture() - 0.20) < 1e-8, "spread capture == 0.20");
    check(std::abs(mm_as.adverse_selection_cost() - 0.50) < 1e-8, "adverse selection cost == 0.50");
    check(std::abs(mm_as.net_markout() - (mm_as.spread_capture() - mm_as.adverse_selection_cost())) < 1e-12,
          "net_markout == spread_capture - adverse_selection_cost");
    check(std::abs(mm_as.net_markout() - (-0.30)) < 1e-8, "net_markout == -0.30");
    check(mm_as.toxic_fills_count() == 1 && mm_as.toxic_filled_volume() == 10, "toxic fill stats tracked");
}

}  // namespace

int main() {
    try {
        test_reservation_price_and_inventory_limits();
        test_pnl_accounting_and_adverse_selection();
        std::cout << "[PASS] test_strategy\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] test_strategy: " << ex.what() << "\n";
        return 1;
    }
}
