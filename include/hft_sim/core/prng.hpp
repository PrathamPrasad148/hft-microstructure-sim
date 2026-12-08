#pragma once

#include <array>
#include <cmath>
#include <cstdint>

namespace hft_sim {

/// Deterministic fast PRNG using SplitMix64 seeding + Xoshiro256++.
class DeterministicRng {
public:
    explicit DeterministicRng(uint64_t seed = 42ULL) noexcept {
        reseed(seed);
    }

    void reseed(uint64_t seed) noexcept {
        uint64_t z = seed;
        for (auto& s : state_) {
            z += 0x9E3779B97F4A7C15ULL;
            uint64_t res = z;
            res = (res ^ (res >> 30U)) * 0xBF58476D1CE4E5B9ULL;
            res = (res ^ (res >> 27U)) * 0x94D049BB133111EBULL;
            s = res ^ (res >> 31U);
        }
        has_spare_normal_ = false;
        spare_normal_ = 0.0;
    }

    [[nodiscard]] uint64_t next_u64() noexcept {
        const uint64_t result = rotl(state_[0] + state_[3], 23) + state_[0];
        const uint64_t t = state_[1] << 17U;

        state_[2] ^= state_[0];
        state_[3] ^= state_[1];
        state_[1] ^= state_[2];
        state_[0] ^= state_[3];

        state_[2] ^= t;
        state_[3] = rotl(state_[3], 45);
        return result;
    }

    /// Returns a double strictly inside (0.0, 1.0).
    [[nodiscard]] double uniform01() noexcept {
        // Use 53 bits of precision shifted by +0.5 so log(uniform01()) never hits -inf.
        constexpr double kScale = 1.0 / 9007199254740992.0;  // 2^-53
        const uint64_t upper53 = next_u64() >> 11U;
        return (static_cast<double>(upper53) + 0.5) * kScale;
    }

    [[nodiscard]] double uniform_range(double low, double high) noexcept {
        return low + (high - low) * uniform01();
    }

    [[nodiscard]] int64_t uniform_int(int64_t low_inclusive, int64_t high_inclusive) noexcept {
        if (high_inclusive <= low_inclusive) {
            return low_inclusive;
        }
        const uint64_t span = static_cast<uint64_t>(high_inclusive - low_inclusive) + 1ULL;
        const uint64_t r = next_u64() % span;
        return low_inclusive + static_cast<int64_t>(r);
    }

    [[nodiscard]] bool bernoulli(double p) noexcept {
        if (p <= 0.0) {
            return false;
        }
        if (p >= 1.0) {
            return true;
        }
        return uniform01() < p;
    }

    [[nodiscard]] double exponential(double rate) noexcept {
        return -std::log(uniform01()) / rate;
    }

    [[nodiscard]] double normal(double mean = 0.0, double stddev = 1.0) noexcept {
        if (has_spare_normal_) {
            has_spare_normal_ = false;
            return mean + stddev * spare_normal_;
        }
        const double u1 = uniform01();
        const double u2 = uniform01();
        const double mag = std::sqrt(-2.0 * std::log(u1));
        constexpr double kTwoPi = 6.28318530717958647692;
        const double z0 = mag * std::cos(kTwoPi * u2);
        const double z1 = mag * std::sin(kTwoPi * u2);
        spare_normal_ = z1;
        has_spare_normal_ = true;
        return mean + stddev * z0;
    }

private:
    [[nodiscard]] static constexpr uint64_t rotl(uint64_t x, int k) noexcept {
        return (x << static_cast<unsigned>(k)) | (x >> static_cast<unsigned>(64 - k));
    }

    std::array<uint64_t, 4> state_{};
    bool has_spare_normal_{false};
    double spare_normal_{0.0};
};

}  // namespace hft_sim
