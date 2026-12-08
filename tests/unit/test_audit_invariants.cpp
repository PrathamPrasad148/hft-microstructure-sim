#include "hft_sim/core/prng.hpp"
#include "hft_sim/matching/matching_engine.hpp"
#include "hft_sim/orderbook/order_book.hpp"

#include <cstddef>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("Audit invariant failed: " + msg);
    }
}

struct OrderLedger {
    hft_sim::Quantity submitted{0};
    hft_sim::Quantity filled{0};
    hft_sim::Quantity canceled{0};
};

}  // namespace

int main() {
    try {
        constexpr int kNumEvents = 120'000;
        hft_sim::OrderBook book;
        hft_sim::MatchingEngine engine(book);
        hft_sim::DeterministicRng rng(20261208ULL);

        std::unordered_map<hft_sim::OrderId, OrderLedger> ledger;
        ledger.reserve(150'000);

        // Track resting sequence order at each (side, price) to verify strict FIFO matching.
        struct PriceKey {
            hft_sim::Side side;
            hft_sim::PriceTicks price;
            bool operator<(const PriceKey& o) const noexcept {
                if (side != o.side) return side < o.side;
                return price < o.price;
            }
        };
        std::map<PriceKey, std::vector<hft_sim::OrderId>> expected_fifo_queues;
        std::vector<hft_sim::OrderId> active_ids;
        active_ids.reserve(4096);

        uint64_t fifo_checks = 0;
        uint64_t cancel_queue_checks = 0;
        uint64_t limit_count = 0;
        uint64_t market_count = 0;
        uint64_t cancel_count = 0;
        uint64_t modify_count = 0;

        auto remove_from_active = [&](hft_sim::OrderId oid) {
            for (size_t i = 0; i < active_ids.size(); ++i) {
                if (active_ids[i] == oid) {
                    active_ids[i] = active_ids.back();
                    active_ids.pop_back();
                    break;
                }
            }
        };

        auto remove_from_fifo = [&](hft_sim::Side side, hft_sim::PriceTicks price, hft_sim::OrderId oid) {
            auto it = expected_fifo_queues.find({side, price});
            if (it == expected_fifo_queues.end()) return;
            auto& q = it->second;
            for (size_t i = 0; i < q.size(); ++i) {
                if (q[i] == oid) {
                    q.erase(q.begin() + static_cast<std::ptrdiff_t>(i));
                    break;
                }
            }
            if (q.empty()) {
                expected_fifo_queues.erase(it);
            }
        };

        engine.set_trade_callback([&](const hft_sim::Trade& t) {
            // Verify strict FIFO: resting order must be at index 0 of expected_fifo_queues[{resting_side, price}].
            const auto resting_side = hft_sim::opposite_side(t.aggressor_side);
            auto q_it = expected_fifo_queues.find({resting_side, t.price});
            check(q_it != expected_fifo_queues.end() && !q_it->second.empty(), "FIFO queue exists for traded level");
            check(q_it->second.front() == t.resting_order_id,
                  "FIFO violation: traded resting order is not the oldest at price level");
            ++fifo_checks;

            ledger[t.resting_order_id].filled += t.quantity;
            if (!book.has_order(t.resting_order_id)) {
                q_it->second.erase(q_it->second.begin());
                if (q_it->second.empty()) {
                    expected_fifo_queues.erase(q_it);
                }
                remove_from_active(t.resting_order_id);
            }
        });

        auto check_order_conservation = [&](hft_sim::OrderId oid) {
            const auto& l = ledger.at(oid);
            const auto opt = book.get_order(oid);
            const hft_sim::Quantity resting = opt.has_value() ? opt->remaining_qty : 0;
            check(l.submitted == l.filled + l.canceled + resting,
                  "Volume conservation violated for order " + std::to_string(oid));
        };

        hft_sim::OrderId next_id = 1;
        for (int step = 0; step < kNumEvents; ++step) {
            const double u = rng.uniform01();
            hft_sim::OrderId touched_id = hft_sim::kInvalidOrderId;

            if (u < 0.50 || active_ids.empty()) {
                // LimitOrder
                ++limit_count;
                const auto side = rng.bernoulli(0.5) ? hft_sim::Side::Buy : hft_sim::Side::Sell;
                const auto price = rng.uniform_int(9992, 10008);
                const auto qty = rng.uniform_int(1, 50);
                const hft_sim::OrderId oid = next_id++;
                touched_id = oid;

                ledger[oid].submitted += qty;
                const auto rpt = engine.submit_limit_order({oid, 2, side, price, qty, qty, step, false});
                check(rpt.accepted, "limit order accepted");
                ledger[oid].filled += rpt.filled_qty;
                if (rpt.resting_on_book) {
                    active_ids.push_back(oid);
                    expected_fifo_queues[{side, price}].push_back(oid);
                }
            } else if (u < 0.70) {
                // MarketOrder
                ++market_count;
                const auto side = rng.bernoulli(0.5) ? hft_sim::Side::Buy : hft_sim::Side::Sell;
                const auto qty = rng.uniform_int(1, 60);
                const hft_sim::OrderId oid = next_id++;
                touched_id = oid;

                ledger[oid].submitted += qty;
                const auto rpt = engine.submit_market_order({oid, 2, side, 0, qty, qty, step, false});
                check(rpt.accepted, "market order accepted");
                ledger[oid].filled += rpt.filled_qty;
                ledger[oid].canceled += rpt.remaining_qty;  // Unfilled IOC remainder
            } else if (u < 0.85) {
                // CancelOrder + FIFO queue reduction check
                ++cancel_count;
                const size_t idx = static_cast<size_t>(rng.uniform_int(0, static_cast<int64_t>(active_ids.size() - 1)));
                const hft_sim::OrderId oid = active_ids[idx];
                touched_id = oid;

                const auto ord_opt = book.get_order(oid);
                check(ord_opt.has_value(), "active_ids element exists in book");
                const auto side = ord_opt->side;
                const auto price = ord_opt->price;
                const auto qty = ord_opt->remaining_qty;

                // Pick an order strictly behind `oid` at the same level (if any) to verify queue shift.
                hft_sim::OrderId behind_id = hft_sim::kInvalidOrderId;
                hft_sim::QueuePosition behind_before{};
                const auto& fifo_vec = expected_fifo_queues.at({side, price});
                for (size_t i = 0; i + 1 < fifo_vec.size(); ++i) {
                    if (fifo_vec[i] == oid) {
                        behind_id = fifo_vec[i + 1];
                        behind_before = book.get_queue_position(behind_id);
                        break;
                    }
                }

                check(engine.cancel_order(oid), "cancel existing order succeeds");
                ledger[oid].canceled += qty;
                remove_from_active(oid);
                remove_from_fifo(side, price, oid);

                if (behind_id != hft_sim::kInvalidOrderId) {
                    const auto behind_after = book.get_queue_position(behind_id);
                    check(behind_after.found &&
                              behind_after.orders_ahead + 1 == behind_before.orders_ahead &&
                              behind_after.volume_ahead + qty == behind_before.volume_ahead,
                          "canceling order ahead reduces queue position by exact order count and volume");
                    ++cancel_queue_checks;
                }
            } else {
                // ModifyOrder (mix of size reduction, size increase, and price changes)
                ++modify_count;
                const size_t idx = static_cast<size_t>(rng.uniform_int(0, static_cast<int64_t>(active_ids.size() - 1)));
                const hft_sim::OrderId oid = active_ids[idx];
                touched_id = oid;

                const auto ord_opt = book.get_order(oid);
                check(ord_opt.has_value(), "active_ids element exists for modify");
                const auto old_side = ord_opt->side;
                const auto old_price = ord_opt->price;
                const auto old_qty = ord_opt->remaining_qty;

                const auto new_price = rng.bernoulli(0.4) ? old_price : rng.uniform_int(9992, 10008);
                const auto new_qty = rng.uniform_int(1, 50);

                const bool preserves_priority = (new_price == old_price && new_qty <= old_qty);
                const auto qp_before = preserves_priority ? book.get_queue_position(oid) : hft_sim::QueuePosition{};

                const auto rpt = engine.modify_order(oid, new_price, new_qty, step);
                check(rpt.accepted, "modify accepted");

                if (preserves_priority) {
                    ledger[oid].canceled += (old_qty - new_qty);
                    const auto qp_after = book.get_queue_position(oid);
                    check(qp_after.found && qp_after.orders_ahead == qp_before.orders_ahead &&
                              qp_after.volume_ahead == qp_before.volume_ahead,
                          "downward modify at same price preserves exact FIFO queue position");
                } else {
                    ledger[oid].canceled += old_qty;
                    ledger[oid].submitted += new_qty;
                    ledger[oid].filled += rpt.filled_qty;
                    remove_from_fifo(old_side, old_price, oid);
                    if (rpt.resting_on_book) {
                        expected_fifo_queues[{old_side, new_price}].push_back(oid);
                    } else {
                        remove_from_active(oid);
                    }
                }
            }

            // Assert invariants after EVERY SINGLE event.
            if (!book.bids_empty() && !book.asks_empty()) {
                check(book.best_bid() < book.best_ask(), "crossed book detected");
            }
            check(book.verify_invariants(), "OrderBook::verify_invariants() failed");
            check_order_conservation(touched_id);
        }

        // Final full-ledger conservation audit across every single generated order ID.
        for (const auto& [oid, _] : ledger) {
            check_order_conservation(oid);
        }

        std::cout << "[PASS] test_audit_invariants (" << kNumEvents << " events)\n"
                  << "  Breakdown            : limit=" << limit_count
                  << ", market=" << market_count
                  << ", cancel=" << cancel_count
                  << ", modify=" << modify_count << "\n"
                  << "  Total Trades         : " << engine.total_trades() << "\n"
                  << "  FIFO Fill Checks     : " << fifo_checks << " (0 violations)\n"
                  << "  Cancel Queue Checks  : " << cancel_queue_checks << " (0 violations)\n"
                  << "  Orders Audited       : " << ledger.size() << " (exact volume conservation)\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] test_audit_invariants: " << ex.what() << "\n";
        return 1;
    }
}
