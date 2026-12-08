#include "hft_sim/core/event_engine.hpp"

#include <stdexcept>
#include <utility>

namespace hft_sim {

void EventEngine::register_handler(EventType type, EventHandler handler) {
    const auto idx = static_cast<size_t>(type);
    if (idx >= handlers_.size()) {
        throw std::out_of_range("Invalid EventType index");
    }
    handlers_[idx] = std::move(handler);
}

void EventEngine::schedule(Event ev) {
    if (ev.timestamp < current_time_) {
        throw std::invalid_argument("Cannot schedule event in the past");
    }
    if (ev.sequence == 0) {
        ev.sequence = next_sequence_++;
    } else if (ev.sequence >= next_sequence_) {
        next_sequence_ = ev.sequence + 1;
    }
    queue_.push(ev);
}

bool EventEngine::step() {
    if (queue_.empty()) {
        return false;
    }
    const Event ev = queue_.top();
    queue_.pop();

    current_time_ = ev.timestamp;
    ++total_events_processed_;
    const auto idx = static_cast<size_t>(ev.type);
    if (idx < events_by_type_.size()) {
        ++events_by_type_[idx];
        if (handlers_[idx]) {
            handlers_[idx](ev);
        }
    }
    return true;
}

void EventEngine::run_until(TimestampNs end_time) {
    while (!queue_.empty() && queue_.top().timestamp <= end_time) {
        step();
    }
}

void EventEngine::run_all() {
    while (step()) {
    }
}

void EventEngine::reset() {
    while (!queue_.empty()) {
        queue_.pop();
    }
    events_by_type_.fill(0);
    current_time_ = 0;
    next_sequence_ = 1;
    total_events_processed_ = 0;
}

}  // namespace hft_sim
