#pragma once

#include "hft_sim/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hft_sim {

struct Order {
    OrderId order_id{kInvalidOrderId};
    ParticipantId participant_id{kBackgroundParticipantId};
    Side side{Side::Buy};
    PriceTicks price{0};
    Quantity initial_qty{0};
    Quantity remaining_qty{0};
    TimestampNs entry_ts{0};
    bool is_toxic{false};
};

struct QueuePosition {
    bool found{false};
    OrderId order_id{kInvalidOrderId};
    Side side{Side::Buy};
    PriceTicks price{0};
    Quantity remaining_qty{0};
    size_t orders_ahead{0};
    Quantity volume_ahead{0};
};

struct L2Level {
    PriceTicks price{0};
    Quantity total_qty{0};
    uint32_t order_count{0};
};

struct L2Snapshot {
    TimestampNs timestamp{0};
    PriceTicks best_bid{kInvalidPrice};
    PriceTicks best_ask{kInvalidPrice};
    double mid_price{0.0};
    double spread_ticks{0.0};
    double microprice{0.0};
    double imbalance{0.0};
    std::vector<L2Level> bids;
    std::vector<L2Level> asks;
};

}  // namespace hft_sim
