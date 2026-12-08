#include "hft_sim/core/config.hpp"
#include "hft_sim/core/simulator.hpp"

#include <cmath>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [--config <path>] [--output <dir>] [--seed <u64>] [--duration <sec>]\n";
}

uint64_t parse_cli_u64(const std::string& val) {
    if (val.empty() || val.front() == '-') {
        throw std::invalid_argument("Invalid unsigned integer CLI argument: " + val);
    }
    size_t pos = 0;
    const unsigned long long out = std::stoull(val, &pos, 10);
    if (pos != val.size()) {
        throw std::invalid_argument("Invalid trailing characters in CLI argument: " + val);
    }
    return static_cast<uint64_t>(out);
}

double parse_cli_f64(const std::string& val) {
    if (val.empty()) {
        throw std::invalid_argument("Empty numeric CLI argument");
    }
    size_t pos = 0;
    const double out = std::stod(val, &pos);
    if (pos != val.size() || !std::isfinite(out)) {
        throw std::invalid_argument("Invalid floating-point CLI argument: " + val);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string config_path = "configs/sim_config.yaml";
        std::string output_override;
        bool has_seed_override = false;
        uint64_t seed_override = 0;
        bool has_duration_override = false;
        double duration_override = 0.0;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                print_usage(argv[0]);
                return 0;
            } else if (arg == "--config" && i + 1 < argc) {
                config_path = argv[++i];
                if (config_path.empty()) {
                    throw std::invalid_argument("--config path cannot be empty");
                }
            } else if (arg == "--output" && i + 1 < argc) {
                output_override = argv[++i];
                if (output_override.empty()) {
                    throw std::invalid_argument("--output directory cannot be empty");
                }
            } else if (arg == "--seed" && i + 1 < argc) {
                seed_override = parse_cli_u64(argv[++i]);
                has_seed_override = true;
            } else if (arg == "--duration" && i + 1 < argc) {
                duration_override = parse_cli_f64(argv[++i]);
                has_duration_override = true;
            } else {
                std::cerr << "Unknown or incomplete argument: " << arg << "\n";
                print_usage(argv[0]);
                return 1;
            }
        }

        hft_sim::SimulationConfig config = hft_sim::SimulationConfig::load_from_yaml(config_path);
        if (!output_override.empty()) {
            config.telemetry.output_dir = output_override;
        }
        if (has_seed_override) {
            config.simulation.seed = seed_override;
        }
        if (has_duration_override) {
            config.simulation.duration_seconds = duration_override;
        }

        hft_sim::Simulator simulator(config);
        const hft_sim::SimulationSummary summary = simulator.run(true);

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "=== HFT Market Microstructure Simulation Complete ===\n"
                  << "Run ID                 : " << summary.run_id << "\n"
                  << "Seed                   : " << summary.seed << "\n"
                  << "Simulated Duration (s) : " << (static_cast<double>(summary.duration_ns) / 1e9) << "\n"
                  << "Total Events           : " << summary.total_events << "\n"
                  << "Total Trades           : " << summary.total_trades << "\n"
                  << "Maker Fills            : " << summary.maker_fills << " (toxic: " << summary.toxic_maker_fills << ")\n"
                  << "Fill Rate              : " << (summary.fill_rate * 100.0) << "%\n"
                  << "Final PnL ($)          : " << summary.final_pnl
                  << " (realized: " << summary.realized_pnl
                  << ", unrealized: " << summary.unrealized_pnl << ")\n"
                  << "Final / Max Inventory  : " << summary.final_inventory << " / " << summary.max_inventory << "\n"
                  << "Spread Capture ($)     : " << summary.spread_capture << "\n"
                  << "Adverse Selection Cost : " << summary.adverse_selection_cost << "\n"
                  << "Net Markout ($)        : " << summary.net_markout << "\n"
                  << "Wall Time (ms)         : " << std::setprecision(2) << summary.wall_time_ms << "\n"
                  << "Throughput (events/s)  : " << std::setprecision(0) << summary.throughput_eps << "\n"
                  << "Book Invariants        : " << (summary.invariants_verified ? "VERIFIED" : "FAILED") << "\n"
                  << "Telemetry Output Dir   : " << config.telemetry.output_dir << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Simulation error: " << ex.what() << "\n";
        return 1;
    }
}
