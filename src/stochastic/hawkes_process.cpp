#include "hft_sim/stochastic/hawkes_process.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace hft_sim {

HawkesProcess::HawkesProcess(size_t dimensions,
                             std::vector<double> mu,
                             std::vector<double> alpha_flat,
                             std::vector<double> beta_flat)
    : dim_(dimensions),
      mu_(std::move(mu)),
      multipliers_(dimensions, 1.0),
      alpha_(std::move(alpha_flat)),
      beta_(std::move(beta_flat)),
      r_(dimensions * dimensions, 0.0),
      scratch_lambdas_(dimensions, 0.0) {
    if (dim_ == 0) {
        throw std::invalid_argument("HawkesProcess requires at least 1 dimension");
    }
    if (mu_.size() != dim_) {
        throw std::invalid_argument("mu size must match dimensions");
    }
    if (alpha_.size() != dim_ * dim_ || beta_.size() != dim_ * dim_) {
        throw std::invalid_argument("alpha and beta matrices must have size dim * dim");
    }
    for (size_t i = 0; i < dim_; ++i) {
        if (mu_[i] < 0.0) {
            throw std::invalid_argument("Baseline intensity mu must be non-negative");
        }
        for (size_t j = 0; j < dim_; ++j) {
            const double a = alpha_[i * dim_ + j];
            const double b = beta_[i * dim_ + j];
            if (a < 0.0 || b <= 0.0) {
                throw std::invalid_argument("Require alpha >= 0 and beta > 0");
            }
        }
    }
}

HawkesProcess HawkesProcess::make_univariate(double mu, double alpha, double beta) {
    return HawkesProcess(1, {mu}, {alpha}, {beta});
}

void HawkesProcess::set_baseline_multipliers(const std::vector<double>& multipliers) {
    if (multipliers.size() != dim_) {
        throw std::invalid_argument("Baseline multiplier vector size mismatch");
    }
    for (double m : multipliers) {
        if (m < 0.0) {
            throw std::invalid_argument("Baseline multiplier must be non-negative");
        }
    }
    multipliers_ = multipliers;
}

void HawkesProcess::decay_by(double dt) {
    if (dt <= 0.0) {
        return;
    }
    for (size_t idx = 0; idx < dim_ * dim_; ++idx) {
        if (r_[idx] > 0.0) {
            r_[idx] *= std::exp(-beta_[idx] * dt);
        }
    }
    current_time_sec_ += dt;
}

void HawkesProcess::advance_to(double target_time_sec) {
    if (target_time_sec > current_time_sec_) {
        decay_by(target_time_sec - current_time_sec_);
    }
}

double HawkesProcess::intensity(size_t dim) const {
    if (dim >= dim_) {
        throw std::out_of_range("Dimension out of range");
    }
    double sum = mu_[dim] * multipliers_[dim];
    const size_t row_offset = dim * dim_;
    for (size_t j = 0; j < dim_; ++j) {
        sum += r_[row_offset + j];
    }
    return sum;
}

double HawkesProcess::total_intensity() const {
    double total = 0.0;
    for (size_t i = 0; i < dim_; ++i) {
        total += intensity(i);
    }
    return total;
}

HawkesEvent HawkesProcess::next_event(DeterministicRng& rng) {
    while (true) {
        // Because alpha >= 0 and beta > 0, intensity is non-increasing between events,
        // so the current total intensity is an exact upper bound until the next jump.
        const double upper_bound = total_intensity();
        if (upper_bound <= 0.0) {
            return HawkesEvent{current_time_sec_, 0};
        }

        const double dt = rng.exponential(upper_bound);
        decay_by(dt);

        double actual_total = 0.0;
        for (size_t i = 0; i < dim_; ++i) {
            scratch_lambdas_[i] = intensity(i);
            actual_total += scratch_lambdas_[i];
        }

        const double u = rng.uniform01() * upper_bound;
        if (u <= actual_total) {
            double cumulative = 0.0;
            size_t chosen = dim_ - 1;
            for (size_t i = 0; i < dim_; ++i) {
                cumulative += scratch_lambdas_[i];
                if (u <= cumulative) {
                    chosen = i;
                    break;
                }
            }

            // Apply cross- and self-excitation from dimension `chosen`.
            for (size_t i = 0; i < dim_; ++i) {
                r_[i * dim_ + chosen] += alpha_[i * dim_ + chosen];
            }
            return HawkesEvent{current_time_sec_, chosen};
        }
    }
}

double HawkesProcess::branching_spectral_radius() const {
    std::vector<double> v(dim_, 1.0 / std::sqrt(static_cast<double>(dim_)));
    std::vector<double> next_v(dim_, 0.0);
    double eigen_est = 0.0;

    for (int iter = 0; iter < 100; ++iter) {
        std::fill(next_v.begin(), next_v.end(), 0.0);
        for (size_t i = 0; i < dim_; ++i) {
            for (size_t j = 0; j < dim_; ++j) {
                const double b_ij = alpha_[i * dim_ + j] / beta_[i * dim_ + j];
                next_v[i] += b_ij * v[j];
            }
        }
        double norm = 0.0;
        for (double val : next_v) {
            norm += val * val;
        }
        norm = std::sqrt(norm);
        if (norm <= 1e-15) {
            return 0.0;
        }
        eigen_est = norm;
        for (size_t i = 0; i < dim_; ++i) {
            v[i] = next_v[i] / norm;
        }
    }
    return eigen_est;
}

void HawkesProcess::reset() {
    std::fill(r_.begin(), r_.end(), 0.0);
    std::fill(multipliers_.begin(), multipliers_.end(), 1.0);
    current_time_sec_ = 0.0;
}

}  // namespace hft_sim
