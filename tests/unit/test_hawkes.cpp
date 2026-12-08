#include "hft_sim/core/prng.hpp"
#include "hft_sim/stochastic/hawkes_process.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("Assertion failed: " + msg);
    }
}

double compute_fano_factor(const std::vector<int>& counts) {
    double sum = 0.0;
    for (int c : counts) sum += static_cast<double>(c);
    const double mean = sum / static_cast<double>(counts.size());
    double sq_diff = 0.0;
    for (int c : counts) {
        const double d = static_cast<double>(c) - mean;
        sq_diff += d * d;
    }
    const double var = sq_diff / static_cast<double>(counts.size() - 1);
    return var / mean;
}

void test_determinism_and_spectral_radius() {
    auto h1 = hft_sim::HawkesProcess::make_univariate(10.0, 25.0, 50.0);
    auto h2 = hft_sim::HawkesProcess::make_univariate(10.0, 25.0, 50.0);
    hft_sim::DeterministicRng r1(777ULL);
    hft_sim::DeterministicRng r2(777ULL);

    check(std::abs(h1.branching_spectral_radius() - 0.5) < 1e-6, "univariate branching ratio == 0.5");

    for (int i = 0; i < 200; ++i) {
        const auto e1 = h1.next_event(r1);
        const auto e2 = h2.next_event(r2);
        check(e1.time_sec == e2.time_sec && e1.dimension == e2.dimension, "identical seed gives identical Hawkes path");
    }
}

void test_intensity_clustering_vs_poisson() {
    const double horizon = 200.0;
    const double bin_width = 0.5;
    const size_t num_bins = static_cast<size_t>(horizon / bin_width);

    // Poisson baseline (alpha = 0, mu = 20)
    auto poisson = hft_sim::HawkesProcess::make_univariate(20.0, 0.0, 50.0);
    hft_sim::DeterministicRng rng_p(101ULL);
    std::vector<int> poisson_bins(num_bins, 0);
    while (true) {
        const auto ev = poisson.next_event(rng_p);
        if (ev.time_sec >= horizon) break;
        ++poisson_bins[static_cast<size_t>(ev.time_sec / bin_width)];
    }
    const double fano_poisson = compute_fano_factor(poisson_bins);
    check(fano_poisson > 0.7 && fano_poisson < 1.35, "Poisson Fano factor near 1.0");

    // Self-exciting Hawkes (mu = 10, alpha = 30, beta = 50 -> branching ratio 0.6, theoretical mean rate = 25)
    auto hawkes = hft_sim::HawkesProcess::make_univariate(10.0, 30.0, 50.0);
    hft_sim::DeterministicRng rng_h(101ULL);
    std::vector<int> hawkes_bins(num_bins, 0);
    int total_h = 0;
    while (true) {
        const auto ev = hawkes.next_event(rng_h);
        if (ev.time_sec >= horizon) break;
        ++hawkes_bins[static_cast<size_t>(ev.time_sec / bin_width)];
        ++total_h;
    }
    const double emp_rate = static_cast<double>(total_h) / horizon;
    const double fano_hawkes = compute_fano_factor(hawkes_bins);
    check(emp_rate > 21.0 && emp_rate < 29.0, "Hawkes empirical rate matches theoretical stationary rate ~25");
    check(fano_hawkes > 1.8, "Hawkes exhibits strong overdispersion (clustering)");
}

void test_multivariate_cross_excitation() {
    // 2D Hawkes where dim 0 excites dim 1 strongly (alpha_10 = 40, beta = 50), mu = [10, 5]
    // Theoretical stationary rate for dim 1 is mu_1 + (alpha_10 / beta_10) * E[lambda_0] = 5 + 0.8 * 10 = 13.
    hft_sim::HawkesProcess mv(
        2,
        {10.0, 5.0},
        {0.0, 0.0, 40.0, 0.0},
        {50.0, 50.0, 50.0, 50.0}
    );
    check(mv.branching_spectral_radius() < 0.1, "nilpotent cross-excitation spectral radius near 0");

    hft_sim::DeterministicRng rng(999ULL);
    const double horizon = 200.0;
    int count0 = 0;
    int count1 = 0;
    while (true) {
        const auto ev = mv.next_event(rng);
        if (ev.time_sec >= horizon) break;
        if (ev.dimension == 0) ++count0;
        else ++count1;
    }
    const double rate0 = static_cast<double>(count0) / horizon;
    const double rate1 = static_cast<double>(count1) / horizon;
    check(rate0 > 8.5 && rate0 < 11.5, "dim 0 rate near baseline 10.0");
    check(rate1 > 11.0 && rate1 < 15.0, "dim 1 rate lifted by cross-excitation toward ~13.0");
}

}  // namespace

int main() {
    try {
        test_determinism_and_spectral_radius();
        test_intensity_clustering_vs_poisson();
        test_multivariate_cross_excitation();
        std::cout << "[PASS] test_hawkes\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] test_hawkes: " << ex.what() << "\n";
        return 1;
    }
}
