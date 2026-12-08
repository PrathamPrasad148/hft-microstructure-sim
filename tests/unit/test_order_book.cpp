#include "hft_sim/core/prng.hpp"
#include "hft_sim/matching/matching_engine.hpp"
#include "hft_sim/orderbook/order_book.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("Assertion failed: " + msg);
    }
}

void test_price_time_priority_and_queue_positions() {
    hft_sim::OrderBook book;
    hft_sim::MatchingEngine engine(book);

    // Three bids at 10000 and one deeper bid at 9999.
    check(engine.submit_limit_order({1, 2, hft_sim::Side::Buy, 10000, 100, 100, 10, false}).resting_on_book, "bid 1 rests");
    check(engine.submit_limit_order({2, 2, hft_sim::Side::Buy, 10000, 50, 50, 20, false}).resting_on_book, "bid 2 rests");
    check(engine.submit_limit_order({3, 2, hft_sim::Side::Buy, 10000, 75, 75, 30, false}).resting_on_book, "bid 3 rests");
    check(engine.submit_limit_order({4, 2, hft_sim::Side::Buy, 9999, 200, 200, 40, false}).resting_on_book, "bid 4 rests");

    const auto qp3 = book.get_queue_position(3);
    check(qp3.found && qp3.orders_ahead == 2 && qp3.volume_ahead == 150, "order 3 initial queue pos");

    // Crossing sell limit of 120 @ 10000 fills order 1 completely (100) and order 2 partially (20).
    const auto rpt = engine.submit_limit_order({10, 2, hft_sim::Side::Sell, 10000, 120, 120, 50, false});
    check(rpt.filled_qty == 120 && rpt.remaining_qty == 0 && !rpt.resting_on_book, "sell limit fully filled");
    check(rpt.trades.size() == 2, "two fills produced");
    check(rpt.trades[0].resting_order_id == 1 && rpt.trades[0].quantity == 100 && rpt.trades[0].price == 10000, "first fill FIFO");
    check(rpt.trades[1].resting_order_id == 2 && rpt.trades[1].quantity == 20 && rpt.trades[1].price == 10000, "second fill FIFO");
    check(!book.has_order(1), "order 1 removed");

    const auto qp2_after = book.get_queue_position(2);
    check(qp2_after.found && qp2_after.orders_ahead == 0 && qp2_after.volume_ahead == 0 && qp2_after.remaining_qty == 30,
          "order 2 now front of queue with 30 remaining");

    // Add order 5 behind order 3.
    check(engine.submit_limit_order({5, 2, hft_sim::Side::Buy, 10000, 40, 40, 60, false}).resting_on_book, "bid 5 rests");
    auto qp5 = book.get_queue_position(5);
    check(qp5.orders_ahead == 2 && qp5.volume_ahead == 105, "order 5 behind orders 2 and 3");

    // Modify order 3 downward (75 -> 40) at same price: MUST preserve queue priority!
    const auto mod_down = engine.modify_order(3, 10000, 40, 70);
    check(mod_down.accepted && mod_down.resting_on_book, "modify down accepted");
    const auto qp3_mod = book.get_queue_position(3);
    check(qp3_mod.orders_ahead == 1 && qp3_mod.volume_ahead == 30 && qp3_mod.remaining_qty == 40,
          "modify down preserves FIFO priority");
    qp5 = book.get_queue_position(5);
    check(qp5.orders_ahead == 2 && qp5.volume_ahead == 70, "order 5 volume ahead drops after order 3 resize");

    // Modify order 3 upward (40 -> 80) at same price: MUST lose priority and move behind order 5!
    const auto mod_up = engine.modify_order(3, 10000, 80, 80);
    check(mod_up.accepted && mod_up.resting_on_book, "modify up accepted");
    const auto qp3_up = book.get_queue_position(3);
    check(qp3_up.orders_ahead == 2 && qp3_up.volume_ahead == 70, "modify up loses FIFO priority");

    // Cancel order 2: order 5 moves to front!
    check(engine.cancel_order(2), "cancel order 2");
    qp5 = book.get_queue_position(5);
    check(qp5.orders_ahead == 0 && qp5.volume_ahead == 0, "order 5 becomes front after cancel");
    check(book.verify_invariants(), "invariants hold after FIFO tests");
}

void test_l2_snapshot_and_market_sweep() {
    hft_sim::OrderBook book;
    hft_sim::MatchingEngine engine(book);

    engine.submit_limit_order({1, 2, hft_sim::Side::Buy, 9998, 100, 100, 1, false});
    engine.submit_limit_order({2, 2, hft_sim::Side::Buy, 9999, 60, 60, 2, false});
    engine.submit_limit_order({3, 2, hft_sim::Side::Sell, 10001, 40, 40, 3, false});
    engine.submit_limit_order({4, 2, hft_sim::Side::Sell, 10002, 80, 80, 4, false});

    const auto snap = book.get_l2_snapshot(100, 5, 0.01);
    check(snap.best_bid == 9999 && snap.best_ask == 10001, "BBO matches");
    check(std::abs(snap.mid_price - 100.00) < 1e-9, "mid price 100.00");
    check(std::abs(snap.spread_ticks - 2.0) < 1e-9, "spread 2 ticks");
    check(snap.bids.size() == 2 && snap.asks.size() == 2, "L2 depth count");
    check(std::abs(snap.imbalance - ((60.0 - 40.0) / 100.0)) < 1e-9, "imbalance matches");

    // Market buy for 90 sweeps all 40 @ 10001 and 50 @ 10002.
    const auto mkt = engine.submit_market_order({5, 2, hft_sim::Side::Buy, 0, 90, 90, 10, false});
    check(mkt.filled_qty == 90 && mkt.trades.size() == 2, "market order sweeps 2 levels");
    check(book.best_ask() == 10002 && book.best_ask_qty() == 30, "remaining ask qty is 30 @ 10002");
    check(book.verify_invariants(), "invariants hold after market sweep");
}

void test_invariant_rejection_and_stress() {
    hft_sim::OrderBook book;
    hft_sim::MatchingEngine engine(book);
    hft_sim::DeterministicRng rng(12345ULL);

    check(!book.add_resting_order({0, 2, hft_sim::Side::Buy, 100, 10, 10, 0, false}), "reject invalid order id");
    check(!book.add_resting_order({1, 2, hft_sim::Side::Buy, 100, 0, 0, 0, false}), "reject zero qty");
    check(book.add_resting_order({1, 2, hft_sim::Side::Sell, 100, 10, 10, 0, false}), "sell @ 100 rests");
    check(!book.add_resting_order({2, 2, hft_sim::Side::Buy, 100, 10, 10, 0, false}), "reject crossing resting buy");
    check(!book.add_resting_order({1, 2, hft_sim::Side::Sell, 101, 10, 10, 0, false}), "reject duplicate order id");

    std::vector<hft_sim::OrderId> active_ids;
    hft_sim::OrderId next_id = 100;
    for (int i = 0; i < 2000; ++i) {
        const double u = rng.uniform01();
        if (u < 0.55 || active_ids.empty()) {
            const auto side = rng.bernoulli(0.5) ? hft_sim::Side::Buy : hft_sim::Side::Sell;
            const auto price = rng.uniform_int(9990, 10010);
            const auto qty = rng.uniform_int(10, 100);
            const auto rpt = engine.submit_limit_order({next_id, 2, side, price, qty, qty, i, false});
            if (rpt.resting_on_book) {
                active_ids.push_back(next_id);
            }
            ++next_id;
        } else if (u < 0.75) {
            const size_t idx = static_cast<size_t>(rng.uniform_int(0, static_cast<int64_t>(active_ids.size() - 1)));
            engine.cancel_order(active_ids[idx]);
            active_ids[idx] = active_ids.back();
            active_ids.pop_back();
        } else if (u < 0.90) {
            const size_t idx = static_cast<size_t>(rng.uniform_int(0, static_cast<int64_t>(active_ids.size() - 1)));
            const auto new_p = rng.uniform_int(9990, 10010);
            const auto new_q = rng.uniform_int(10, 100);
            const auto rpt = engine.modify_order(active_ids[idx], new_p, new_q, i);
            if (!rpt.resting_on_book) {
                active_ids[idx] = active_ids.back();
                active_ids.pop_back();
            }
        } else {
            const auto side = rng.bernoulli(0.5) ? hft_sim::Side::Buy : hft_sim::Side::Sell;
            const auto qty = rng.uniform_int(10, 80);
            engine.submit_market_order({next_id++, 2, side, 0, qty, qty, i, false});
        }
        if (i % 50 == 0) {
            check(book.verify_invariants(), "invariants hold during random stress loop");
        }
    }
    check(book.verify_invariants(), "invariants hold at end of random stress loop");
}

}  // namespace

int main() {
    try {
        test_price_time_priority_and_queue_positions();
        test_l2_snapshot_and_market_sweep();
        test_invariant_rejection_and_stress();
        std::cout << "[PASS] test_order_book\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] test_order_book: " << ex.what() << "\n";
        return 1;
    }
}
