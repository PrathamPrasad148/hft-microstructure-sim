#pragma once

#include "hft_sim/orderbook/order.hpp"

#include <cstddef>
#include <functional>
#include <list>
#include <map>
#include <optional>
#include <unordered_map>

namespace hft_sim {

/// Full L3 limit order book with price-time priority and exact FIFO queue tracking.
class OrderBook {
public:
    struct PriceLevel {
        std::list<Order> orders;
        Quantity total_volume{0};
    };

    OrderBook() = default;

    /// Adds a non-crossing limit order to the back of its price level queue.
    /// Returns false if order_id is invalid/duplicate, qty <= 0, or price crosses opposite BBO.
    bool add_resting_order(const Order& order);

    /// Cancels an existing resting order in O(1) amortized time.
    bool cancel_order(OrderId order_id, Order* cancelled_out = nullptr);

    /// Reduces an existing resting order's quantity in-place while preserving FIFO priority.
    /// Fails if new_qty <= 0 or new_qty > current remaining_qty.
    bool reduce_order_quantity(OrderId order_id, Quantity new_qty);

    /// Executes up to `requested_qty` against the best resting order on `resting_side`.
    /// Returns the executed quantity (> 0) and populates `resting_order_out` (with pre-fill metadata
    /// and updated remaining_qty after fill). Returns 0 if `resting_side` is empty.
    Quantity match_front_order(Side resting_side, Quantity requested_qty, Order& resting_order_out);

    [[nodiscard]] bool has_order(OrderId order_id) const noexcept;
    [[nodiscard]] std::optional<Order> get_order(OrderId order_id) const;
    [[nodiscard]] QueuePosition get_queue_position(OrderId order_id) const;

    [[nodiscard]] bool bids_empty() const noexcept { return bids_.empty(); }
    [[nodiscard]] bool asks_empty() const noexcept { return asks_.empty(); }

    [[nodiscard]] PriceTicks best_bid() const noexcept;
    [[nodiscard]] PriceTicks best_ask() const noexcept;
    [[nodiscard]] Quantity best_bid_qty() const noexcept;
    [[nodiscard]] Quantity best_ask_qty() const noexcept;
    [[nodiscard]] double mid_price_ticks() const noexcept;
    [[nodiscard]] double spread_ticks() const noexcept;

    [[nodiscard]] bool would_cross(Side incoming_side, PriceTicks price) const noexcept;

    [[nodiscard]] size_t total_orders() const noexcept { return order_index_.size(); }
    [[nodiscard]] size_t bid_level_count() const noexcept { return bids_.size(); }
    [[nodiscard]] size_t ask_level_count() const noexcept { return asks_.size(); }

    [[nodiscard]] L2Snapshot get_l2_snapshot(TimestampNs timestamp, int depth, double tick_size) const;

    /// Checks strict L3 invariants: uncrossed BBO, positive quantities, accurate volumes, no orphan IDs.
    [[nodiscard]] bool verify_invariants() const;

    void clear();

private:
    struct OrderLocation {
        Side side{Side::Buy};
        PriceTicks price{0};
        std::list<Order>::iterator iter;
    };

    std::map<PriceTicks, PriceLevel, std::greater<PriceTicks>> bids_;
    std::map<PriceTicks, PriceLevel, std::less<PriceTicks>> asks_;
    std::unordered_map<OrderId, OrderLocation> order_index_;
};

}  // namespace hft_sim
