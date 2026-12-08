#include "hft_sim/stochastic/order_flow_generator.hpp"

#include <algorithm>
#include <cmath>

namespace hft_sim {
namespace {

HawkesProcess build_hawkes_from_config(const HawkesParams& params) {
    std::vector<double> mu(params.mu.begin(), params.mu.end());
    std::vector<double> alpha;
    std::vector<double> beta;
    alpha.reserve(16);
    beta.reserve(16);
    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            alpha.push_back(params.alpha[i][j]);
            beta.push_back(params.beta[i][j]);
        }
    }
    return HawkesProcess(4, std::move(mu), std::move(alpha), std::move(beta));
}

}  // namespace

OrderFlowGenerator::OrderFlowGenerator(const SimulationConfig& config,
                                       DeterministicRng& rng,
                                       EventEngine& engine,
                                       OrderBook& book)
    : config_(config),
      rng_(rng),
      engine_(engine),
      book_(book),
      hawkes_(build_hawkes_from_config(config.hawkes)),
      fundamental_ticks_(price_to_ticks(config.simulation.initial_mid_price, config.simulation.tick_size)),
      end_time_ns_(static_cast<TimestampNs>(config.simulation.duration_seconds * static_cast<double>(kNsPerSecond))) {
}

void OrderFlowGenerator::set_arrival_callback(ArrivalCallback cb) {
    on_arrival_ = std::move(cb);
}

void OrderFlowGenerator::initialize() {
    // Seed symmetric initial L3 depth across `initial_levels` around fundamental_ticks_.
    const int levels = config_.order_book.initial_levels;
    const Quantity qty_per_level = config_.order_book.initial_qty_per_level;
    const int orders_per_level = 3;
    const Quantity base_qty = std::max<Quantity>(config_.simulation.lot_size, qty_per_level / orders_per_level);

    if (levels > 0 && qty_per_level > 0) {
        for (int lvl = 1; lvl <= levels; ++lvl) {
            const PriceTicks bid_p = fundamental_ticks_ - lvl;
            const PriceTicks ask_p = fundamental_ticks_ + lvl;

            for (int k = 0; k < orders_per_level; ++k) {
                const OrderId bid_id = next_background_order_id();
                Order bid{bid_id, kBackgroundParticipantId, Side::Buy, bid_p, base_qty, base_qty, 0, false};
                if (book_.add_resting_order(bid)) {
                    bg_order_pos_[bid_id] = active_bg_orders_.size();
                    active_bg_orders_.push_back(bid_id);
                }

                const OrderId ask_id = next_background_order_id();
                Order ask{ask_id, kBackgroundParticipantId, Side::Sell, ask_p, base_qty, base_qty, 0, false};
                if (book_.add_resting_order(ask)) {
                    bg_order_pos_[ask_id] = active_bg_orders_.size();
                    active_bg_orders_.push_back(ask_id);
                }
            }
        }
    }

    schedule_next_hawkes_arrival();
    schedule_next_maintenance(0);
    if (config_.toxic_flow.enabled) {
        schedule_next_regime_switch(0);
    }
}

OrderId OrderFlowGenerator::next_background_order_id() noexcept {
    return (static_cast<uint64_t>(kBackgroundParticipantId) << 48U) | next_bg_seq_++;
}

OrderId OrderFlowGenerator::next_informed_order_id() noexcept {
    return (static_cast<uint64_t>(kInformedParticipantId) << 48U) | next_inf_seq_++;
}

Quantity OrderFlowGenerator::sample_order_size() {
    const double raw = rng_.normal(config_.hawkes.order_size_mean, config_.hawkes.order_size_std);
    const Quantity lot = std::max<Quantity>(1, config_.simulation.lot_size);
    const double rounded = std::max(static_cast<double>(lot), std::round(raw / static_cast<double>(lot)) * static_cast<double>(lot));
    return static_cast<Quantity>(rounded);
}

PriceTicks OrderFlowGenerator::sample_limit_price(Side side, bool is_toxic) {
    const PriceTicks bb = book_.best_bid();
    const PriceTicks ba = book_.best_ask();

    if (is_toxic) {
        // Informed toxic limit orders target the shifted fundamental price, often crossing stale quotes.
        const PriceTicks offset = rng_.uniform_int(0, 1);
        return (side == Side::Buy) ? (fundamental_ticks_ + offset) : (fundamental_ticks_ - offset);
    }

    // Standard liquidity-providing limit orders replenish around BBO, anchored toward fundamental
    // if one side empties or the spread widens abnormally.
    const double mean_offset = std::max(0.5, config_.hawkes.limit_offset_mean_ticks);
    const PriceTicks dist = static_cast<PriceTicks>(std::floor(rng_.exponential(1.0 / mean_offset)));
    if (side == Side::Buy) {
        PriceTicks anchor = (bb != kInvalidPrice) ? bb : fundamental_ticks_ - 1;
        if (bb == kInvalidPrice || (ba != kInvalidPrice && (ba - bb) > 6)) {
            anchor = std::max<PriceTicks>(1, fundamental_ticks_ - 1);
        } else if (ba != kInvalidPrice && (ba - anchor) >= 2 && rng_.bernoulli(0.20)) {
            return anchor + 1;
        }
        return std::max<PriceTicks>(1, anchor - dist);
    }
    PriceTicks anchor = (ba != kInvalidPrice) ? ba : fundamental_ticks_ + 1;
    if (ba == kInvalidPrice || (bb != kInvalidPrice && (ba - bb) > 6)) {
        anchor = fundamental_ticks_ + 1;
    } else if (bb != kInvalidPrice && (anchor - bb) >= 2 && rng_.bernoulli(0.20)) {
        return anchor - 1;
    }
    return anchor + dist;
}

void OrderFlowGenerator::schedule_next_hawkes_arrival() {
    if (hawkes_.total_intensity() <= 0.0) {
        return;
    }
    const HawkesEvent hev = hawkes_.next_event(rng_);
    const TimestampNs ts = static_cast<TimestampNs>(std::llround(hev.time_sec * static_cast<double>(kNsPerSecond)));
    if (ts > end_time_ns_) {
        return;
    }

    Event ev{};
    ev.timestamp = ts;
    ev.type = EventType::FlowArrival;
    // Encode Hawkes dimension inside quantity temporarily? Better: use side & order_id/new_quantity or store clean mapping:
    // Dim 0: BuyLimit, Dim 1: SellLimit, Dim 2: BuyMarket, Dim 3: SellMarket.
    ev.side = (hev.dimension == 0 || hev.dimension == 2) ? Side::Buy : Side::Sell;
    ev.new_quantity = static_cast<Quantity>(hev.dimension);
    engine_.schedule(ev);
}

void OrderFlowGenerator::schedule_next_maintenance(TimestampNs from_ts) {
    const double active_count = static_cast<double>(std::max<size_t>(1, active_bg_orders_.size()));
    const double total_rate = active_count * (config_.hawkes.cancel_rate_per_order + config_.hawkes.modify_rate_per_order);
    if (total_rate <= 0.0) {
        return;
    }

    const double dt_sec = rng_.exponential(total_rate);
    const TimestampNs next_ts = from_ts + std::max<TimestampNs>(1, static_cast<TimestampNs>(std::llround(dt_sec * static_cast<double>(kNsPerSecond))));
    if (next_ts > end_time_ns_) {
        return;
    }

    const double cancel_prob = config_.hawkes.cancel_rate_per_order /
                               (config_.hawkes.cancel_rate_per_order + config_.hawkes.modify_rate_per_order);

    Event ev{};
    ev.timestamp = next_ts;
    ev.type = rng_.bernoulli(cancel_prob) ? EventType::CancelOrder : EventType::ModifyOrder;
    ev.participant_id = kBackgroundParticipantId;

    if (!active_bg_orders_.empty()) {
        const size_t idx = static_cast<size_t>(rng_.uniform_int(0, static_cast<int64_t>(active_bg_orders_.size() - 1)));
        ev.order_id = active_bg_orders_[idx];
        if (ev.type == EventType::ModifyOrder) {
            const auto existing = book_.get_order(ev.order_id);
            if (existing.has_value()) {
                const PriceTicks shift = rng_.uniform_int(-1, 1);
                ev.new_price = std::max<PriceTicks>(1, existing->price + shift);
                ev.new_quantity = sample_order_size();
            }
        }
    }
    engine_.schedule(ev);
}

void OrderFlowGenerator::schedule_next_regime_switch(TimestampNs from_ts) {
    const double mean_ms = (regime_ == FlowRegime::Normal)
                               ? config_.toxic_flow.mean_normal_duration_ms
                               : config_.toxic_flow.mean_toxic_duration_ms;
    if (mean_ms <= 0.0) {
        return;
    }
    const double rate_per_sec = 1000.0 / mean_ms;
    const double dt_sec = rng_.exponential(rate_per_sec);
    const TimestampNs next_ts = from_ts + std::max<TimestampNs>(1, static_cast<TimestampNs>(std::llround(dt_sec * static_cast<double>(kNsPerSecond))));
    if (next_ts > end_time_ns_) {
        return;
    }

    Event ev{};
    ev.timestamp = next_ts;
    ev.type = EventType::RegimeSwitch;
    if (regime_ == FlowRegime::Normal) {
        ev.regime = rng_.bernoulli(config_.toxic_flow.toxic_buy_prob) ? FlowRegime::ToxicBuy : FlowRegime::ToxicSell;
    } else {
        ev.regime = FlowRegime::Normal;
    }
    engine_.schedule(ev);
}

void OrderFlowGenerator::update_regime_multipliers() {
    const double mult = config_.toxic_flow.toxic_intensity_multiplier;
    if (regime_ == FlowRegime::ToxicBuy) {
        // Elevated buy market & buy limit intensity, slightly suppressed sell limit liquidity.
        hawkes_.set_baseline_multipliers({1.5, 0.7, mult, 0.5});
    } else if (regime_ == FlowRegime::ToxicSell) {
        hawkes_.set_baseline_multipliers({0.7, 1.5, 0.5, mult});
    } else {
        hawkes_.set_baseline_multipliers({1.0, 1.0, 1.0, 1.0});
    }
}

void OrderFlowGenerator::on_flow_arrival(const Event& ev) {
    const size_t dim = static_cast<size_t>(ev.new_quantity);
    const bool is_market = (dim == 2 || dim == 3);
    const Side side = (dim == 0 || dim == 2) ? Side::Buy : Side::Sell;

    const bool is_toxic_order =
        (regime_ == FlowRegime::ToxicBuy && side == Side::Buy) ||
        (regime_ == FlowRegime::ToxicSell && side == Side::Sell);

    Event order_ev{};
    order_ev.timestamp = ev.timestamp;
    order_ev.type = is_market ? EventType::MarketOrder : EventType::LimitOrder;
    order_ev.participant_id = is_toxic_order ? kInformedParticipantId : kBackgroundParticipantId;
    order_ev.order_id = is_toxic_order ? next_informed_order_id() : next_background_order_id();
    order_ev.side = side;
    order_ev.quantity = sample_order_size();
    order_ev.price = is_market ? 0 : sample_limit_price(side, is_toxic_order);
    order_ev.is_toxic = is_toxic_order;

    ++total_orders_generated_;
    if (is_toxic_order) {
        ++toxic_orders_generated_;
    }
    if (on_arrival_) {
        on_arrival_(ev.timestamp,
                    dim,
                    is_market ? OrderType::Market : OrderType::Limit,
                    side,
                    order_ev.price,
                    order_ev.quantity,
                    is_toxic_order);
    }

    engine_.schedule(order_ev);
    schedule_next_hawkes_arrival();
}

void OrderFlowGenerator::on_regime_switch(const Event& ev) {
    regime_ = ev.regime;
    if (regime_ == FlowRegime::ToxicBuy) {
        fundamental_ticks_ += config_.toxic_flow.toxic_price_jump_ticks;
    } else if (regime_ == FlowRegime::ToxicSell) {
        fundamental_ticks_ = std::max<PriceTicks>(10, fundamental_ticks_ - config_.toxic_flow.toxic_price_jump_ticks);
    }
    update_regime_multipliers();
    schedule_next_regime_switch(ev.timestamp);
}

void OrderFlowGenerator::on_order_rested(OrderId order_id, ParticipantId participant_id) {
    if (participant_id != kBackgroundParticipantId || order_id == kInvalidOrderId) {
        return;
    }
    if (bg_order_pos_.find(order_id) != bg_order_pos_.end()) {
        return;
    }
    bg_order_pos_[order_id] = active_bg_orders_.size();
    active_bg_orders_.push_back(order_id);
}

void OrderFlowGenerator::on_order_removed(OrderId order_id, ParticipantId participant_id) {
    if (participant_id != kBackgroundParticipantId) {
        return;
    }
    const auto it = bg_order_pos_.find(order_id);
    if (it == bg_order_pos_.end()) {
        return;
    }
    const size_t idx = it->second;
    const size_t last_idx = active_bg_orders_.size() - 1;
    if (idx != last_idx) {
        const OrderId swapped_id = active_bg_orders_[last_idx];
        active_bg_orders_[idx] = swapped_id;
        bg_order_pos_[swapped_id] = idx;
    }
    active_bg_orders_.pop_back();
    bg_order_pos_.erase(it);
}

}  // namespace hft_sim
