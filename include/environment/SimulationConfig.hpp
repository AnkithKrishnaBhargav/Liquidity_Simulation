#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace lob {

struct SimulationConfig {
    size_t numMarketMakers{5};
    size_t numMomentumTraders{20};
    size_t numLiquidityTraders{15};
    size_t numNoiseTraders{100};
    size_t numInstitutionalTraders{2};

    uint64_t marketDuration{500};      // Total simulation ticks
    double volatilityThreshold{0.05};  // Volatility alarm threshold
    double initialPrice{10000.0};      // Base price in cents ($100.00)
    uint32_t randomSeed{42};           // Master random seed for simulation reproducibility

    [[nodiscard]] size_t totalAgents() const noexcept {
        return numMarketMakers + numMomentumTraders + numLiquidityTraders + numNoiseTraders + numInstitutionalTraders;
    }
};

} // namespace lob
