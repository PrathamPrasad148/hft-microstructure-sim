#include "hft_sim/matching/matching_engine.hpp"

#include <utility>

namespace hft_sim {

void MatchingEngine::set_trade_callback(TradeCallback cb) {
    on_trade_ = std::move(cb);
}

void MatchingEngine::set_order_removed_callback(OrderRemovedCallback cb) {
    on_order_removed_ = std::move(cb);
}

void MatchingEngine::execute_against_book(Order& incoming, ExecutionReport& report, bool check_cross) {
    const Side resting_side = opposite_side(incoming.side);
    while (incoming.remaining_qty > 0 && (!check_cross || book_.would_cross(incoming.side, incoming.price))) {
        const double pre_mid_ticks = book_.mid_price_ticks();
        Order resting_out{};
        const Quantity traded = book_.match_front_order(resting_side, incoming.remaining_qty, resting_out);
        if (traded <= 0) {
            break;
        }

        incoming.remaining_qty -= traded;
        report.filled_qty += traded;

        Trade trade{};
        trade.trade_id = next_trade_id_++;
        trade.timestamp = incoming.entry_ts;
        trade.aggressor_order_id = incoming.order_id;
        trade.resting_order_id = resting_out.order_id;
        trade.aggressor_participant = incoming.participant_id;
        trade.resting_participant = resting_out.participant_id;
        trade.aggressor_side = incoming.side;
        trade.price = resting_out.price;
        trade.quantity = traded;
        trade.aggressor_is_toxic = incoming.is_toxic;
        trade.resting_is_toxic = resting_out.is_toxic;
        trade.pre_trade_mid_ticks = pre_mid_ticks;

        ++total_trades_;
        total_volume_ += traded;
        report.trades.push_back(trade);

        if (on_trade_) {
            on_trade_(trade);
        }
        if (resting_out.remaining_qty == 0 && on_order_removed_) {
            on_order_removed_(resting_out.order_id, resting_out.participant_id);
        }
    }
}

ExecutionReport MatchingEngine::submit_limit_order(Order order) {
    ExecutionReport report{};
    if (order.order_id == kInvalidOrderId || order.remaining_qty <= 0 ||
        book_.has_order(order.order_id)) {
        return report;
    }

    report.accepted = true;
    report.order_id = order.order_id;
    execute_against_book(order, report, true);

    if (order.remaining_qty > 0) {
        report.resting_on_book = book_.add_resting_order(order);
    }
    report.remaining_qty = order.remaining_qty;
    return report;
}

ExecutionReport MatchingEngine::submit_market_order(Order order) {
    ExecutionReport report{};
    if (order.order_id == kInvalidOrderId || order.remaining_qty <= 0) {
        return report;
    }

    report.accepted = true;
    report.order_id = order.order_id;
    execute_against_book(order, report, false);

    report.remaining_qty = order.remaining_qty;
    report.resting_on_book = false;
    return report;
}

bool MatchingEngine::cancel_order(OrderId order_id) {
    Order cancelled{};
    if (!book_.cancel_order(order_id, &cancelled)) {
        return false;
    }
    if (on_order_removed_) {
        on_order_removed_(cancelled.order_id, cancelled.participant_id);
    }
    return true;
}

ExecutionReport MatchingEngine::modify_order(
    OrderId order_id, PriceTicks new_price, Quantity new_quantity, TimestampNs ts) {
    ExecutionReport report{};
    const auto existing_opt = book_.get_order(order_id);
    if (!existing_opt.has_value()) {
        return report;
    }

    if (new_quantity <= 0) {
        report.accepted = cancel_order(order_id);
        report.order_id = order_id;
        return report;
    }

    const Order& existing = *existing_opt;
    // Standard price-time priority: reducing size at the same price preserves FIFO rank.
    if (new_price == existing.price && new_quantity <= existing.remaining_qty) {
        report.accepted = book_.reduce_order_quantity(order_id, new_quantity);
        report.order_id = order_id;
        report.resting_on_book = report.accepted;
        report.remaining_qty = new_quantity;
        return report;
    }

    // Price change or size increase forfeits queue priority (cancel & replace).
    if (!cancel_order(order_id)) {
        return report;
    }

    Order replacement{};
    replacement.order_id = order_id;
    replacement.participant_id = existing.participant_id;
    replacement.side = existing.side;
    replacement.price = new_price;
    replacement.initial_qty = new_quantity;
    replacement.remaining_qty = new_quantity;
    replacement.entry_ts = ts;
    replacement.is_toxic = existing.is_toxic;

    return submit_limit_order(replacement);
}

}  // namespace hft_sim