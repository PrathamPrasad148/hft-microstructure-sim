#pragma once

#include "hft_sim/core/types.hpp"

#include <cstdint>

namespace hft_sim {

enum class EventType : uint8_t {
    LimitOrder = 0,
    CancelOrder = 1,
    ModifyOrder = 2,
    MarketOrder = 3,
    StrategyTick = 4,
    SnapshotTick = 5,
    FlowArrival = 6,
    RegimeSwitch = 7,
    Count = 8
};

struct Event {
    TimestampNs timestamp{0};
    uint64_t sequence{0};
    EventType type{EventType::LimitOrder};
    OrderId order_id{kInvalidOrderId};
    ParticipantId participant_id{kBackgroundParticipantId};
    Side side{Side::Buy};
    PriceTicks price{0};
    Quantity quantity{0};
    PriceTicks new_price{0};
    Quantity new_quantity{0};
    FlowRegime regime{FlowRegime::Normal};
    bool is_toxic{false};
};

struct EventGreater {
    [[nodiscard]] constexpr bool operator()(const Event& lhs, const Event& rhs) const noexcept {
        if (lhs.timestamp != rhs.timestamp) {
            return lhs.timestamp > rhs.timestamp;
        }
        return lhs.sequence > rhs.sequence;
    }
};

}  // namespace hft_sim
