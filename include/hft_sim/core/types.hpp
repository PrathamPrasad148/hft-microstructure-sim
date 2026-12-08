#pragma once

#include <cstdint>
#include <limits>
#include <cmath>
#include <string_view>

namespace hft_sim {

using TimestampNs = int64_t;
using PriceTicks = int64_t;
using Quantity = int64_t;
using OrderId = uint64_t;
using TradeId = uint64_t;
using ParticipantId = uint32_t;

inline constexpr TimestampNs kNsPerMicrosecond = 1'000LL;
inline constexpr TimestampNs kNsPerMillisecond = 1'000'000LL;
inline constexpr TimestampNs kNsPerSecond = 1'000'000'000LL;

inline constexpr PriceTicks kInvalidPrice = std::numeric_limits<PriceTicks>::min();
inline constexpr OrderId kInvalidOrderId = 0ULL;
inline constexpr TradeId kInvalidTradeId = 0ULL;

inline constexpr ParticipantId kMakerParticipantId = 1U;
inline constexpr ParticipantId kBackgroundParticipantId = 2U;
inline constexpr ParticipantId kInformedParticipantId = 3U;

enum class Side : uint8_t {
    Buy = 0,
    Sell = 1
};

[[nodiscard]] constexpr Side opposite_side(Side s) noexcept {
    return (s == Side::Buy) ? Side::Sell : Side::Buy;
}

[[nodiscard]] constexpr std::string_view side_to_string(Side s) noexcept {
    return (s == Side::Buy) ? "BUY" : "SELL";
}

enum class OrderType : uint8_t {
    Limit = 0,
    Market = 1
};

enum class FlowRegime : uint8_t {
    Normal = 0,
    ToxicBuy = 1,
    ToxicSell = 2
};

[[nodiscard]] constexpr std::string_view regime_to_string(FlowRegime r) noexcept {
    switch (r) {
        case FlowRegime::Normal:
            return "NORMAL";
        case FlowRegime::ToxicBuy:
            return "TOXIC_BUY";
        case FlowRegime::ToxicSell:
            return "TOXIC_SELL";
    }
    return "UNKNOWN";
}

[[nodiscard]] inline double ticks_to_price(PriceTicks ticks, double tick_size) noexcept {
    return static_cast<double>(ticks) * tick_size;
}

[[nodiscard]] inline PriceTicks price_to_ticks(double price, double tick_size) noexcept {
    return static_cast<PriceTicks>(std::llround(price / tick_size));
}

}  // namespace hft_sim
