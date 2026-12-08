#include "hft_sim/core/config.hpp"
#include "hft_sim/core/prng.hpp"
#include "hft_sim/core/simulator.hpp"
#include "hft_sim/matching/matching_engine.hpp"
#include "hft_sim/orderbook/order_book.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    // 1. OrderBook + MatchingEngine microbenchmark
    {
        constexpr int kNumOps = 200'000;
        hft_sim::OrderBook book;
        hft_sim::MatchingEngine engine(book);
        hft_sim::DeterministicRng rng(42ULL);

        // Pre-seed depth
        for (int lvl = 1; lvl <= 20; ++lvl) {
            book.add_resting_order({static_cast<hft_sim::OrderId>(lvl), 2, hft_sim::Side::Buy, 10000 - lvl, 500, 500, 0, false});
            book.add_resting_order({static_cast<hft_sim::OrderId>(100 + lvl), 2, hft_sim::Side::Sell, 10000 + lvl, 500, 500, 0, false});
        }

        std::vector<hft_sim::OrderId> active_ids;
        active_ids.reserve(4096);
        hft_sim::OrderId next_id = 1000;

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kNumOps; ++i) {
            const double u = rng.uniform01();
            if (u < 0.60 || active_ids.empty()) {
                const auto side = rng.bernoulli(0.5) ? hft_sim::Side::Buy : hft_sim::Side::Sell;
                const auto price = rng.uniform_int(9995, 10005);
                const auto qty = rng.uniform_int(10, 50);
                const auto rpt = engine.submit_limit_order({next_id, 2, side, price, qty, qty, i, false});
                if (rpt.resting_on_book) {
                    active_ids.push_back(next_id);
                }
                ++next_id;
            } else if (u < 0.85) {
                const size_t idx = static_cast<size_t>(rng.uniform_int(0, static_cast<int64_t>(active_ids.size() - 1)));
                engine.cancel_order(active_ids[idx]);
                active_ids[idx] = active_ids.back();
                active_ids.pop_back();
            } else {
                const auto side = rng.bernoulli(0.5) ? hft_sim::Side::Buy : hft_sim::Side::Sell;
                const auto qty = rng.uniform_int(10, 30);
                engine.submit_market_order({next_id++, 2, side, 0, qty, qty, i, false});
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ns_total = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        const double sec = ns_total / 1e9;
        const double ops_per_sec = static_cast<double>(kNumOps) / sec;
        const double ns_per_op = ns_total / static_cast<double>(kNumOps);

        std::cout << std::fixed << std::setprecision(1);
        std::cout << "[Benchmark 1] OrderBook + MatchingEngine (" << kNumOps << " ops)\n"
                  << "  Throughput : " << ops_per_sec << " orders/sec\n"
                  << "  Latency    : " << ns_per_op << " ns/order\n"
                  << "  Trades     : " << engine.total_trades() << "\n";
    }

    // 2. Full EventEngine + Hawkes + Toxic Flow + Avellaneda-Stoikov benchmark
    {
        hft_sim::SimulationConfig cfg;
        cfg.simulation.duration_seconds = 10.0;
        hft_sim::Simulator sim(cfg);
        const auto summary = sim.run(false);

        const double ns_per_event = (summary.wall_time_ms * 1e6) / static_cast<double>(summary.total_events);
        std::cout << std::fixed << std::setprecision(1);
        std::cout << "[Benchmark 2] Full Microstructure Simulator (10s sim time, " << summary.total_events << " events)\n"
                  << "  Throughput : " << summary.throughput_eps << " events/sec\n"
                  << "  Latency    : " << ns_per_event << " ns/event\n"
                  << "  Trades     : " << summary.total_trades << "\n";
    }
    return 0;
}
