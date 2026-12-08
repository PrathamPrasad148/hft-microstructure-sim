#include "hft_sim/strategies/market_maker.hpp"

#include <algorithm>
#include <cmath>

namespace hft_sim {

MarketMakerStrategy::MarketMakerStrategy(const SimulationConfig& config,
                                         OrderBook& book,
                                         MatchingEngine& matching)
    : config_(config),
      book_(book),
      matching_(matching),
      sigma_ticks_(std::max(0.1, config.strategy.sigma_ticks)),
      last_reservation_price_(config.simulation.initial_mid_price) {
}

OrderId MarketMakerStrategy::next_maker_order_id() noexcept {
    return (static_cast<uint64_t>(kMakerParticipantId) << 48U) | next_seq_++;
}

double MarketMakerStrategy::current_mid_price() const noexcept {
    const double mid_ticks = book_.mid_price_ticks();
    if (mid_ticks <= 0.0) {
        return config_.simulation.initial_mid_price;
    }
    return mid_ticks * config_.simulation.tick_size;
}

void MarketMakerStrategy::update_volatility(double mid_ticks, TimestampNs ts) noexcept {
    if (!has_last_mid_) {
        last_mid_ticks_ = mid_ticks;
        last_vol_ts_ = ts;
        has_last_mid_ = true;
        return;
    }
    const double dt_sec = static_cast<double>(ts - last_vol_ts_) / static_cast<double>(kNsPerSecond);
    // Sample volatility over >= 100ms bars to avoid 5ms bid-ask bounce inflation.
    if (dt_sec < 0.1) {
        return;
    }
    const double diff = mid_ticks - last_mid_ticks_;
    last_mid_ticks_ = mid_ticks;
    last_vol_ts_ = ts;
    const double alpha = std::clamp(config_.strategy.vol_ewma_alpha, 0.001, 1.0);
    const double inst_var_per_sec = (diff * diff) / dt_sec;
    const double var = (1.0 - alpha) * (sigma_ticks_ * sigma_ticks_) + alpha * inst_var_per_sec;
    sigma_ticks_ = std::clamp(std::sqrt(var), 0.25, 6.0);
}

double MarketMakerStrategy::compute_reservation_price_ticks(double mid_ticks) const noexcept {
    if (!config_.strategy.inventory_skew_enabled) {
        return mid_ticks;
    }
    const double lot_norm = static_cast<double>(std::max<Quantity>(1, config_.strategy.quote_size));
    const double q_lots = static_cast<double>(inventory_) / lot_norm;
    const double gamma = config_.strategy.gamma;
    const double tau = config_.strategy.horizon_seconds;
    const double raw_skew = q_lots * gamma * (sigma_ticks_ * sigma_ticks_) * tau;
    const double max_skew = std::max(1.0, 0.5 * static_cast<double>(config_.strategy.max_spread_ticks));
    const double clamped_skew = std::clamp(raw_skew, -max_skew, max_skew);
    return mid_ticks - clamped_skew;
}

double MarketMakerStrategy::compute_optimal_spread_ticks() const noexcept {
    const double gamma = std::max(1e-6, config_.strategy.gamma);
    const double kappa = std::max(1e-6, config_.strategy.kappa);
    const double tau = config_.strategy.horizon_seconds;
    const double raw = gamma * (sigma_ticks_ * sigma_ticks_) * tau + (2.0 / gamma) * std::log(1.0 + gamma / kappa);
    return std::clamp(raw,
                      static_cast<double>(config_.strategy.min_spread_ticks),
                      static_cast<double>(config_.strategy.max_spread_ticks));
}

void MarketMakerStrategy::update_quote_side(
    Side side, bool should_quote, PriceTicks target_ticks, Quantity target_qty, TimestampNs ts) {
    OrderId& active_id = (side == Side::Buy) ? active_bid_id_ : active_ask_id_;
    PriceTicks& quoted_ticks = (side == Side::Buy) ? quoted_bid_ticks_ : quoted_ask_ticks_;

    const bool currently_resting = (active_id != kInvalidOrderId) && book_.has_order(active_id);
    if (!currently_resting) {
        active_id = kInvalidOrderId;
        quoted_ticks = kInvalidPrice;
    }

    if (!should_quote || target_qty <= 0) {
        if (currently_resting) {
            if (matching_.cancel_order(active_id)) {
                ++quotes_cancelled_;
            }
            active_id = kInvalidOrderId;
            quoted_ticks = kInvalidPrice;
        }
        return;
    }

    if (currently_resting && quoted_ticks == target_ticks) {
        const auto existing = book_.get_order(active_id);
        if (existing.has_value() && existing->remaining_qty == target_qty) {
            return;  // Preserve FIFO queue position.
        }
    }

    if (currently_resting) {
        if (matching_.cancel_order(active_id)) {
            ++quotes_cancelled_;
        }
        active_id = kInvalidOrderId;
        quoted_ticks = kInvalidPrice;
    }

    const OrderId new_id = next_maker_order_id();
    Order quote{};
    quote.order_id = new_id;
    quote.participant_id = kMakerParticipantId;
    quote.side = side;
    quote.price = target_ticks;
    quote.initial_qty = target_qty;
    quote.remaining_qty = target_qty;
    quote.entry_ts = ts;
    quote.is_toxic = false;

    ++quotes_submitted_;
    quoted_volume_ += target_qty;

    const ExecutionReport rpt = matching_.submit_limit_order(quote);
    if (rpt.resting_on_book) {
        active_id = new_id;
        quoted_ticks = target_ticks;
    } else {
        active_id = kInvalidOrderId;
        quoted_ticks = kInvalidPrice;
    }
}

void MarketMakerStrategy::on_tick(TimestampNs ts) {
    evaluate_adverse_selection(ts, false);

    if (!config_.strategy.enabled) {
        return;
    }

    const double mid_ticks = book_.mid_price_ticks();
    if (mid_ticks <= 0.0) {
        return;
    }

    update_volatility(mid_ticks, ts);
    const double r_ticks = compute_reservation_price_ticks(mid_ticks);
    last_reservation_price_ = r_ticks * config_.simulation.tick_size;

    const double spread = compute_optimal_spread_ticks();
    PriceTicks target_bid = static_cast<PriceTicks>(std::floor(r_ticks - 0.5 * spread));
    PriceTicks target_ask = static_cast<PriceTicks>(std::ceil(r_ticks + 0.5 * spread));
    if (target_bid >= target_ask) {
        target_ask = target_bid + 1;
    }

    // Keep passive quotes strictly non-crossing relative to current opposite BBO.
    const PriceTicks ba = book_.best_ask();
    const PriceTicks bb = book_.best_bid();
    if (ba != kInvalidPrice && target_bid >= ba) {
        target_bid = ba - 1;
    }
    if (bb != kInvalidPrice && target_ask <= bb) {
        target_ask = bb + 1;
    }
    target_bid = std::max<PriceTicks>(1, target_bid);
    if (target_bid >= target_ask) {
        target_ask = target_bid + 1;
    }

    const Quantity q_size = config_.strategy.quote_size;
    const Quantity max_inv = config_.strategy.max_inventory;
    const bool quote_bid = (inventory_ + q_size <= max_inv);
    const bool quote_ask = (inventory_ - q_size >= -max_inv);

    update_quote_side(Side::Buy, quote_bid, target_bid, q_size, ts);
    update_quote_side(Side::Sell, quote_ask, target_ask, q_size, ts);
}

void MarketMakerStrategy::apply_fill(Side side, double fill_price, Quantity qty) {
    if (qty <= 0) {
        return;
    }

    if (side == Side::Buy) {
        cash_ -= static_cast<double>(qty) * fill_price;
        if (inventory_ >= 0) {
            const double total_cost = static_cast<double>(inventory_) * avg_entry_price_ +
                                      static_cast<double>(qty) * fill_price;
            inventory_ += qty;
            avg_entry_price_ = total_cost / static_cast<double>(inventory_);
        } else {
            const Quantity short_abs = -inventory_;
            const Quantity closed = std::min(qty, short_abs);
            realized_pnl_ += static_cast<double>(closed) * (avg_entry_price_ - fill_price);
            inventory_ += qty;
            if (inventory_ > 0) {
                avg_entry_price_ = fill_price;
            } else if (inventory_ == 0) {
                avg_entry_price_ = 0.0;
            }
        }
    } else {
        cash_ += static_cast<double>(qty) * fill_price;
        if (inventory_ <= 0) {
            const double total_proceeds = static_cast<double>(-inventory_) * avg_entry_price_ +
                                          static_cast<double>(qty) * fill_price;
            inventory_ -= qty;
            avg_entry_price_ = total_proceeds / static_cast<double>(-inventory_);
        } else {
            const Quantity closed = std::min(qty, inventory_);
            realized_pnl_ += static_cast<double>(closed) * (fill_price - avg_entry_price_);
            inventory_ -= qty;
            if (inventory_ < 0) {
                avg_entry_price_ = fill_price;
            } else if (inventory_ == 0) {
                avg_entry_price_ = 0.0;
            }
        }
    }

    max_abs_inventory_ = std::max(max_abs_inventory_, std::abs(inventory_));
}

void MarketMakerStrategy::on_trade(const Trade& trade) {
    const bool is_resting_maker = (trade.resting_participant == kMakerParticipantId);
    const bool is_aggressor_maker = (trade.aggressor_participant == kMakerParticipantId);
    if (!is_resting_maker && !is_aggressor_maker) {
        return;
    }

    const Side maker_side = is_aggressor_maker ? trade.aggressor_side : opposite_side(trade.aggressor_side);
    const double fill_price = ticks_to_price(trade.price, config_.simulation.tick_size);
    const double fill_mid = (trade.pre_trade_mid_ticks > 0.0)
                                ? (trade.pre_trade_mid_ticks * config_.simulation.tick_size)
                                : current_mid_price();
    const double side_sign = (maker_side == Side::Buy) ? 1.0 : -1.0;

    // Positive spread_capture means maker bought below mid or sold above mid at fill time.
    spread_capture_ += side_sign * (fill_mid - fill_price) * static_cast<double>(trade.quantity);

    apply_fill(maker_side, fill_price, trade.quantity);

    ++fills_count_;
    filled_volume_ += trade.quantity;
    const bool counterparty_toxic = is_aggressor_maker ? trade.resting_is_toxic : trade.aggressor_is_toxic;
    if (counterparty_toxic) {
        ++toxic_fills_count_;
        toxic_filled_volume_ += trade.quantity;
    }

    if (is_resting_maker) {
        if (trade.resting_order_id == active_bid_id_ && !book_.has_order(active_bid_id_)) {
            active_bid_id_ = kInvalidOrderId;
            quoted_bid_ticks_ = kInvalidPrice;
        }
        if (trade.resting_order_id == active_ask_id_ && !book_.has_order(active_ask_id_)) {
            active_ask_id_ = kInvalidOrderId;
            quoted_ask_ticks_ = kInvalidPrice;
        }
    }

    const TimestampNs horizon_ns = config_.strategy.adverse_selection_horizon_ms * kNsPerMillisecond;
    pending_adverse_evals_.push_back(PendingAdverseEval{
        trade.timestamp + horizon_ns,
        maker_side,
        fill_mid,
        trade.quantity
    });
}

void MarketMakerStrategy::evaluate_adverse_selection(TimestampNs current_ts, bool force_flush) {
    const double mid = current_mid_price();
    while (!pending_adverse_evals_.empty()) {
        const auto& item = pending_adverse_evals_.front();
        if (!force_flush && item.eval_ts > current_ts) {
            break;
        }
        const double side_sign = (item.maker_side == Side::Buy) ? 1.0 : -1.0;
        // Positive adverse_selection_cost means post-fill mid moved against the maker's inventory.
        adverse_selection_cost_ += side_sign * (item.fill_mid_price - mid) * static_cast<double>(item.quantity);
        pending_adverse_evals_.pop_front();
    }
}

void MarketMakerStrategy::finalize(TimestampNs end_ts) {
    evaluate_adverse_selection(end_ts, true);
}

double MarketMakerStrategy::unrealized_pnl() const noexcept {
    if (inventory_ == 0) {
        return 0.0;
    }
    const double mid = current_mid_price();
    if (inventory_ > 0) {
        return static_cast<double>(inventory_) * (mid - avg_entry_price_);
    }
    return static_cast<double>(-inventory_) * (avg_entry_price_ - mid);
}

double MarketMakerStrategy::fill_rate() const noexcept {
    if (quoted_volume_ <= 0) {
        return 0.0;
    }
    return static_cast<double>(filled_volume_) / static_cast<double>(quoted_volume_);
}

StrategyStateSnapshot MarketMakerStrategy::snapshot(TimestampNs ts) const noexcept {
    StrategyStateSnapshot s{};
    s.timestamp = ts;
    s.inventory = inventory_;
    s.cash = cash_;
    s.realized_pnl = realized_pnl_;
    s.unrealized_pnl = unrealized_pnl();
    s.total_pnl = s.realized_pnl + s.unrealized_pnl;
    s.reservation_price = last_reservation_price_;
    s.quoted_bid = (quoted_bid_ticks_ == kInvalidPrice) ? 0.0 : ticks_to_price(quoted_bid_ticks_, config_.simulation.tick_size);
    s.quoted_ask = (quoted_ask_ticks_ == kInvalidPrice) ? 0.0 : ticks_to_price(quoted_ask_ticks_, config_.simulation.tick_size);
    s.spread_capture = spread_capture_;
    s.adverse_selection_cost = adverse_selection_cost_;
    s.net_markout = net_markout();
    s.fill_rate = fill_rate();
    return s;
}

}  // namespace hft_sim
