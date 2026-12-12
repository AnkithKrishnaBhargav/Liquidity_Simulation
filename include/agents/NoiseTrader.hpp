#pragma once

#include "TradingAgent.hpp"
#include <random>

namespace lob {

class NoiseTrader : public TradingAgent {
public:
    NoiseTrader(AgentId id, uint32_t seed = 42, double activityProb = 0.5,
                double initialCapital = 500000.0)
        : TradingAgent(id, AgentType::NOISE_TRADER, initialCapital),
          activityProb_(activityProb), rng_(seed + static_cast<uint32_t>(id)) {}

    void step(MarketEnvironment& env) override;

private:
    double activityProb_{0.5};
    std::mt19937 rng_;
};

} // namespace lob
