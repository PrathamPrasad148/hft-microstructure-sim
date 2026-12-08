#pragma once

#include "hft_sim/core/types.hpp"

namespace hft_sim {

struct Trade {
    TradeId trade_id{kInvalidTradeId};
    TimestampNs timestamp{0};
    OrderId aggressor_order_id{kInvalidOrderId};
    OrderId resting_order_id{kInvalidOrderId};
    ParticipantId aggressor_participant{kBackgroundParticipantId};
    ParticipantId resting_participant{kBackgroundParticipantId};
    Side aggressor_side{Side::Buy};
    PriceTicks price{0};
    Quantity quantity{0};
    bool aggressor_is_toxic{false};
    bool resting_is_toxic{false};
    double pre_trade_mid_ticks{0.0};
};

}  // namespace hft_sim
