#include "hft_sim/core/config.hpp"
#include "hft_sim/core/simulator.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#ifndef HFT_SOURCE_DIR
#define HFT_SOURCE_DIR "."
#endif

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("Assertion failed: " + msg);
    }
}

}  // namespace

int main() {
    try {
        namespace fs = std::filesystem;
        const fs::path src_dir(HFT_SOURCE_DIR);
        const fs::path config_path = src_dir / "configs" / "sim_config.yaml";
        const fs::path test_out_dir = fs::temp_directory_path() / "hft_sim_integration_test_out";
        fs::remove_all(test_out_dir);

        auto cfg = hft_sim::SimulationConfig::load_from_yaml(config_path.string());
        cfg.simulation.duration_seconds = 3.0;  // Fast deterministic integration window
        cfg.telemetry.output_dir = test_out_dir.string();

        hft_sim::Simulator sim1(cfg);
        const auto s1 = sim1.run(true);

        hft_sim::Simulator sim2(cfg);
        const auto s2 = sim2.run(false);

        check(s1.invariants_verified && s2.invariants_verified, "book invariants verified");
        check(s1.total_events > 1000, "sufficient events generated");
        check(s1.total_trades > 50, "sufficient trades executed");
        check(s1.maker_fills > 0, "market maker received fills");
        check(std::isfinite(s1.final_pnl) && std::isfinite(s1.adverse_selection_cost), "metrics are finite");
        check(s1.max_inventory <= cfg.strategy.max_inventory, "inventory stayed within max limit");

        // Bit-for-bit determinism across runs with identical seed.
        check(s1.total_events == s2.total_events, "deterministic total_events");
        check(s1.total_trades == s2.total_trades, "deterministic total_trades");
        check(s1.maker_fills == s2.maker_fills, "deterministic maker_fills");
        check(s1.final_pnl == s2.final_pnl, "deterministic final_pnl");
        check(s1.adverse_selection_cost == s2.adverse_selection_cost, "deterministic adverse_selection_cost");

        // Verify exported telemetry artifacts exist and are non-empty.
        for (const auto* fname : {"run_summary.json", "trades.csv", "l2_snapshots.csv", "strategy_metrics.csv"}) {
            const fs::path p = test_out_dir / fname;
            check(fs::exists(p) && fs::file_size(p) > 0, std::string("exported file non-empty: ") + fname);
        }

        fs::remove_all(test_out_dir);
        std::cout << "[PASS] test_full_simulation (events=" << s1.total_events
                  << ", trades=" << s1.total_trades
                  << ", maker_fills=" << s1.maker_fills << ")\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] test_full_simulation: " << ex.what() << "\n";
        return 1;
    }
}
