#pragma once

#include "hft_sim/core/config.hpp"
#include "hft_sim/telemetry/telemetry_exporter.hpp"

namespace hft_sim {

/// Orchestrates a complete deterministic market microstructure simulation run.
class Simulator {
public:
    explicit Simulator(SimulationConfig config);

    /// Runs the simulation and optionally exports telemetry to `config_.telemetry.output_dir`.
    SimulationSummary run(bool export_telemetry = true);

    [[nodiscard]] const SimulationConfig& config() const noexcept { return config_; }

private:
    SimulationConfig config_;
};

}  // namespace hft_sim
