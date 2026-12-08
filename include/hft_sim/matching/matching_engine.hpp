#pragma once

#include "hft_sim/matching/trade.hpp"
#include "hft_sim/orderbook/order_book.hpp"

#include <cstdint>
#include <functional>
#include <vector>

namespace hft_sim {

struct ExecutionReport {
    bool accepted{false};
    bool resting_on_book{false};
    OrderId order_id{kInvalidOrderId};
    Quantity filled_qty{0};
    Quantity remaining_qty{0};
    std::vector<Trade> trades;
};

/// Price-time priority matching engine operating on an L3 OrderBook.
class MatchingEngine {
public:
    using TradeCallback = std::function<void(const Trade&)>;
    using OrderRemovedCallback = std::function<void(OrderId, ParticipantId)>;

    explicit MatchingEngine(OrderBook& book) noexcept : book_(book) {}

    void set_trade_callback(TradeCallback cb);
    void set_order_removed_callback(OrderRemovedCallback cb);

    ExecutionReport submit_limit_order(Order order);
    ExecutionReport submit_market_order(Order order);
    bool cancel_order(OrderId order_id);
    ExecutionReport modify_order(OrderId order_id, PriceTicks new_price, Quantity new_quantity, TimestampNs ts);

    [[nodiscard]] uint64_t total_trades() const noexcept { return total_trades_; }
    [[nodiscard]] Quantity total_volume() const noexcept { return total_volume_; }

private:
    void execute_against_book(Order& incoming, ExecutionReport& report, bool check_cross);

    OrderBook& book_;
    TradeCallback on_trade_;
    OrderRemovedCallback on_order_removed_;
    TradeId next_trade_id_{1};
    uint64_t total_trades_{0};
    Quantity total_volume_{0};
};

}  // namespace hft_sim
