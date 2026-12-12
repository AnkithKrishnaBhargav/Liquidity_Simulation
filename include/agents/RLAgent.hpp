#pragma once

#include "TradingAgent.hpp"

namespace lob {

class RLAgent : public TradingAgent {
public:
    RLAgent(AgentId id, double initialCapital = 1000000.0)
        : TradingAgent(id, AgentType::RL_AGENT, initialCapital) {}

    // SRS Class 5 Attributes & Methods
    [[nodiscard]] double getRewardScore() const noexcept { return rewardScore_; }
    void setRewardScore(double reward) noexcept { rewardScore_ = reward; }

    [[nodiscard]] double getExplorationRate() const noexcept { return explorationRate_; }
    void setExplorationRate(double rate) noexcept { explorationRate_ = rate; }

    void trainModel() noexcept {}
    void updatePolicy() noexcept {}

    // Step method: in hybrid mode, actions are commanded externally via Gymnasium step()
    void step(MarketEnvironment& /*env*/) override {}

    // Method to execute an action commanded by the RL policy
    void executeAction(MarketEnvironment& env, int32_t actionType, double priceOffset, uint32_t quantity);

private:
    double rewardScore_{0.0};
    double explorationRate_{1.0};
};

} // namespace lob
