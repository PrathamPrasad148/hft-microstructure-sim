#pragma once

#include "hft_sim/core/prng.hpp"

#include <cstddef>
#include <vector>

namespace hft_sim {

struct HawkesEvent {
    double time_sec{0.0};
    size_t dimension{0};
};

/// Multivariate (and univariate when dim == 1) Hawkes process with exponential kernels,
/// simulated exactly via Ogata's modified thinning algorithm in O(D^2) per step.
class HawkesProcess {
public:
    HawkesProcess(size_t dimensions,
                  std::vector<double> mu,
                  std::vector<double> alpha_flat,
                  std::vector<double> beta_flat);

    /// Convenience factory for a 1D univariate Hawkes process.
    [[nodiscard]] static HawkesProcess make_univariate(double mu, double alpha, double beta);

    /// Sets per-dimension baseline multipliers (default 1.0) for regime switching.
    void set_baseline_multipliers(const std::vector<double>& multipliers);

    /// Generates the next event strictly after `current_time_sec_` using Ogata's thinning.
    HawkesEvent next_event(DeterministicRng& rng);

    /// Advances internal excitation state to `target_time_sec` without adding a jump.
    void advance_to(double target_time_sec);

    /// Computes instantaneous intensity of dimension `dim` at `current_time_sec_`.
    [[nodiscard]] double intensity(size_t dim) const;

    /// Computes total intensity across all dimensions at `current_time_sec_`.
    [[nodiscard]] double total_intensity() const;

    /// Spectral radius estimate of the branching matrix B_ij = alpha_ij / beta_ij via power iteration.
    [[nodiscard]] double branching_spectral_radius() const;

    [[nodiscard]] size_t dimensions() const noexcept { return dim_; }
    [[nodiscard]] double current_time() const noexcept { return current_time_sec_; }

    void reset();

private:
    void decay_by(double dt);

    size_t dim_;
    std::vector<double> mu_;
    std::vector<double> multipliers_;
    std::vector<double> alpha_;  // Row-major dim_ x dim_
    std::vector<double> beta_;   // Row-major dim_ x dim_
    std::vector<double> r_;      // Recursive excitation state dim_ x dim_
    std::vector<double> scratch_lambdas_;
    double current_time_sec_{0.0};
};

}  // namespace hft_sim
