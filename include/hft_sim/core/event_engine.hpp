#pragma once

#include "hft_sim/core/events.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <queue>
#include <vector>

namespace hft_sim {

/// Deterministic discrete-event simulation engine backed by a min-heap.
class EventEngine {
public:
    using EventHandler = std::function<void(const Event&)>;

    EventEngine() = default;

    void register_handler(EventType type, EventHandler handler);

    /// Schedules an event. Assigns a deterministic monotonic sequence if sequence == 0.
    void schedule(Event ev);

    /// Executes the next event in the queue. Returns false if the queue is empty.
    bool step();

    /// Runs events while the next event timestamp is <= end_time.
    void run_until(TimestampNs end_time);

    /// Runs until the event queue is empty.
    void run_all();

    void reset();

    [[nodiscard]] TimestampNs current_time() const noexcept { return current_time_; }
    [[nodiscard]] size_t pending_events() const noexcept { return queue_.size(); }
    [[nodiscard]] uint64_t total_events_processed() const noexcept { return total_events_processed_; }
    [[nodiscard]] uint64_t event_count(EventType type) const noexcept {
        return events_by_type_[static_cast<size_t>(type)];
    }

private:
    std::priority_queue<Event, std::vector<Event>, EventGreater> queue_;
    std::array<EventHandler, static_cast<size_t>(EventType::Count)> handlers_{};
    std::array<uint64_t, static_cast<size_t>(EventType::Count)> events_by_type_{};
    TimestampNs current_time_{0};
    uint64_t next_sequence_{1};
    uint64_t total_events_processed_{0};
};

}  // namespace hft_sim
