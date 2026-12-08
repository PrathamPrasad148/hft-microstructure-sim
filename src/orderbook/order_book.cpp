#include "hft_sim/orderbook/order_book.hpp"

#include <algorithm>

namespace hft_sim {

bool OrderBook::add_resting_order(const Order& order) {
    if (order.order_id == kInvalidOrderId || order.remaining_qty <= 0 ||
        order.initial_qty < order.remaining_qty) {
        return false;
    }
    if (order_index_.find(order.order_id) != order_index_.end()) {
        return false;
    }
    if (would_cross(order.side, order.price)) {
        return false;
    }

    if (order.side == Side::Buy) {
        auto& level = bids_[order.price];
        level.orders.push_back(order);
        level.total_volume += order.remaining_qty;
        auto it = std::prev(level.orders.end());
        order_index_.emplace(order.order_id, OrderLocation{Side::Buy, order.price, it});
    } else {
        auto& level = asks_[order.price];
        level.orders.push_back(order);
        level.total_volume += order.remaining_qty;
        auto it = std::prev(level.orders.end());
        order_index_.emplace(order.order_id, OrderLocation{Side::Sell, order.price, it});
    }
    return true;
}

bool OrderBook::cancel_order(OrderId order_id, Order* cancelled_out) {
    const auto idx_it = order_index_.find(order_id);
    if (idx_it == order_index_.end()) {
        return false;
    }
    const OrderLocation loc = idx_it->second;
    if (cancelled_out != nullptr) {
        *cancelled_out = *loc.iter;
    }

    if (loc.side == Side::Buy) {
        auto lvl_it = bids_.find(loc.price);
        lvl_it->second.total_volume -= loc.iter->remaining_qty;
        lvl_it->second.orders.erase(loc.iter);
        if (lvl_it->second.orders.empty()) {
            bids_.erase(lvl_it);
        }
    } else {
        auto lvl_it = asks_.find(loc.price);
        lvl_it->second.total_volume -= loc.iter->remaining_qty;
        lvl_it->second.orders.erase(loc.iter);
        if (lvl_it->second.orders.empty()) {
            asks_.erase(lvl_it);
        }
    }

    order_index_.erase(idx_it);
    return true;
}

bool OrderBook::reduce_order_quantity(OrderId order_id, Quantity new_qty) {
    if (new_qty <= 0) {
        return false;
    }
    const auto idx_it = order_index_.find(order_id);
    if (idx_it == order_index_.end()) {
        return false;
    }
    const OrderLocation& loc = idx_it->second;
    if (new_qty > loc.iter->remaining_qty) {
        return false;
    }
    const Quantity delta = loc.iter->remaining_qty - new_qty;
    loc.iter->remaining_qty = new_qty;
    if (loc.side == Side::Buy) {
        bids_.at(loc.price).total_volume -= delta;
    } else {
        asks_.at(loc.price).total_volume -= delta;
    }
    return true;
}

Quantity OrderBook::match_front_order(Side resting_side, Quantity requested_qty, Order& resting_order_out) {
    if (requested_qty <= 0) {
        return 0;
    }

    auto process_side = [&](auto& side_map) -> Quantity {
        if (side_map.empty()) {
            return 0;
        }
        auto lvl_it = side_map.begin();
        auto& level = lvl_it->second;
        auto front_it = level.orders.begin();
        const Quantity traded = std::min(requested_qty, front_it->remaining_qty);

        front_it->remaining_qty -= traded;
        level.total_volume -= traded;
        resting_order_out = *front_it;

        if (front_it->remaining_qty == 0) {
            order_index_.erase(front_it->order_id);
            level.orders.erase(front_it);
            if (level.orders.empty()) {
                side_map.erase(lvl_it);
            }
        }
        return traded;
    };

    return (resting_side == Side::Buy) ? process_side(bids_) : process_side(asks_);
}

bool OrderBook::has_order(OrderId order_id) const noexcept {
    return order_index_.find(order_id) != order_index_.end();
}

std::optional<Order> OrderBook::get_order(OrderId order_id) const {
    const auto it = order_index_.find(order_id);
    if (it == order_index_.end()) {
        return std::nullopt;
    }
    return *it->second.iter;
}

QueuePosition OrderBook::get_queue_position(OrderId order_id) const {
    QueuePosition pos{};
    const auto idx_it = order_index_.find(order_id);
    if (idx_it == order_index_.end()) {
        return pos;
    }

    const OrderLocation& loc = idx_it->second;
    const auto& level = (loc.side == Side::Buy) ? bids_.at(loc.price) : asks_.at(loc.price);

    pos.found = true;
    pos.order_id = order_id;
    pos.side = loc.side;
    pos.price = loc.price;
    pos.remaining_qty = loc.iter->remaining_qty;

    for (auto it = level.orders.begin(); it != loc.iter; ++it) {
        ++pos.orders_ahead;
        pos.volume_ahead += it->remaining_qty;
    }
    return pos;
}

PriceTicks OrderBook::best_bid() const noexcept {
    return bids_.empty() ? kInvalidPrice : bids_.begin()->first;
}

PriceTicks OrderBook::best_ask() const noexcept {
    return asks_.empty() ? kInvalidPrice : asks_.begin()->first;
}

Quantity OrderBook::best_bid_qty() const noexcept {
    return bids_.empty() ? 0 : bids_.begin()->second.total_volume;
}

Quantity OrderBook::best_ask_qty() const noexcept {
    return asks_.empty() ? 0 : asks_.begin()->second.total_volume;
}

double OrderBook::mid_price_ticks() const noexcept {
    if (bids_.empty() && asks_.empty()) {
        return 0.0;
    }
    if (bids_.empty()) {
        return static_cast<double>(asks_.begin()->first);
    }
    if (asks_.empty()) {
        return static_cast<double>(bids_.begin()->first);
    }
    return 0.5 * (static_cast<double>(bids_.begin()->first) + static_cast<double>(asks_.begin()->first));
}

double OrderBook::spread_ticks() const noexcept {
    if (bids_.empty() || asks_.empty()) {
        return 0.0;
    }
    return static_cast<double>(asks_.begin()->first - bids_.begin()->first);
}

bool OrderBook::would_cross(Side incoming_side, PriceTicks price) const noexcept {
    if (incoming_side == Side::Buy) {
        return !asks_.empty() && price >= asks_.begin()->first;
    }
    return !bids_.empty() && price <= bids_.begin()->first;
}

L2Snapshot OrderBook::get_l2_snapshot(TimestampNs timestamp, int depth, double tick_size) const {
    L2Snapshot snap{};
    snap.timestamp = timestamp;
    snap.best_bid = best_bid();
    snap.best_ask = best_ask();

    if (depth > 0) {
        snap.bids.reserve(static_cast<size_t>(depth));
        int count = 0;
        for (const auto& [price, level] : bids_) {
            if (count >= depth) break;
            snap.bids.push_back(L2Level{price, level.total_volume, static_cast<uint32_t>(level.orders.size())});
            ++count;
        }

        snap.asks.reserve(static_cast<size_t>(depth));
        count = 0;
        for (const auto& [price, level] : asks_) {
            if (count >= depth) break;
            snap.asks.push_back(L2Level{price, level.total_volume, static_cast<uint32_t>(level.orders.size())});
            ++count;
        }
    }

    if (snap.best_bid != kInvalidPrice && snap.best_ask != kInvalidPrice) {
        const double bid_p = ticks_to_price(snap.best_bid, tick_size);
        const double ask_p = ticks_to_price(snap.best_ask, tick_size);
        snap.mid_price = 0.5 * (bid_p + ask_p);
        snap.spread_ticks = static_cast<double>(snap.best_ask - snap.best_bid);

        const double qb = static_cast<double>(best_bid_qty());
        const double qa = static_cast<double>(best_ask_qty());
        if (qb + qa > 0.0) {
            snap.microprice = (bid_p * qa + ask_p * qb) / (qb + qa);
            snap.imbalance = (qb - qa) / (qb + qa);
        } else {
            snap.microprice = snap.mid_price;
            snap.imbalance = 0.0;
        }
    } else if (snap.best_bid != kInvalidPrice) {
        snap.mid_price = ticks_to_price(snap.best_bid, tick_size);
        snap.microprice = snap.mid_price;
    } else if (snap.best_ask != kInvalidPrice) {
        snap.mid_price = ticks_to_price(snap.best_ask, tick_size);
        snap.microprice = snap.mid_price;
    }

    return snap;
}

bool OrderBook::verify_invariants() const {
    if (!bids_.empty() && !asks_.empty()) {
        if (bids_.begin()->first >= asks_.begin()->first) {
            return false;
        }
    }

    size_t counted_orders = 0;

    auto verify_side = [&](const auto& side_map, Side expected_side) -> bool {
        for (const auto& [price, level] : side_map) {
            if (level.orders.empty() || level.total_volume <= 0) {
                return false;
            }
            Quantity sum_qty = 0;
            for (auto it = level.orders.begin(); it != level.orders.end(); ++it) {
                if (it->order_id == kInvalidOrderId || it->remaining_qty <= 0 ||
                    it->initial_qty < it->remaining_qty || it->side != expected_side ||
                    it->price != price) {
                    return false;
                }
                const auto idx_it = order_index_.find(it->order_id);
                if (idx_it == order_index_.end()) {
                    return false;
                }
                if (idx_it->second.side != expected_side || idx_it->second.price != price ||
                    idx_it->second.iter != it) {
                    return false;
                }
                sum_qty += it->remaining_qty;
                ++counted_orders;
            }
            if (sum_qty != level.total_volume) {
                return false;
            }
        }
        return true;
    };

    if (!verify_side(bids_, Side::Buy)) {
        return false;
    }
    if (!verify_side(asks_, Side::Sell)) {
        return false;
    }
    return counted_orders == order_index_.size();
}

void OrderBook::clear() {
    bids_.clear();
    asks_.clear();
    order_index_.clear();
}

}  // namespace hft_sim
