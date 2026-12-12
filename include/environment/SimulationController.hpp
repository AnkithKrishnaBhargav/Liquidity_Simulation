#pragma once

#include "SimulationConfig.hpp"
#include "MarketEnvironment.hpp"
#include "agents/TradingAgent.hpp"
#include "agents/MarketMaker.hpp"
#include "agents/MomentumTrader.hpp"
#include "agents/LiquidityTrader.hpp"
#include "agents/NoiseTrader.hpp"
#include "agents/InstitutionalTrader.hpp"
#include "agents/RLAgent.hpp"
#include <vector>
#include <memory>

namespace lob {

enum class SimulationState : uint8_t {
    UNINITIALIZED = 0,
    INITIALIZED = 1,
    RUNNING = 2,
    PAUSED = 3,
    STOPPED = 4
};

class SimulationController {
public:
    SimulationController() = default;
    ~SimulationController() = default;

    // SRS Class 1 Attributes & Methods
    [[nodiscard]] uint64_t getCurrentStep() const noexcept { return currentStep_; }
    [[nodiscard]] SimulationState getSimulationState() const noexcept { return state_; }

    void initializeSimulation(const SimulationConfig& config);
    void startSimulation();
    void stopSimulation() noexcept { state_ = SimulationState::STOPPED; }
    void updateEnvironment();
    void step();

    void run(uint64_t steps);

    // RL Agent Registration
    AgentId addRLAgent(double initialCapital = 1000000.0);
    TradingAgent* getAgent(AgentId agentId) noexcept;
    RLAgent* getRLAgent(AgentId agentId) noexcept;
    void dispatchTrade(const Trade& tr);
    void setSeed(uint32_t seed);

    // Shock injection
    void injectShock(ShockType type) {
        if (type == ShockType::LIQUIDITY_FREEZE || type == ShockType::MARKET_PANIC) {
            double intensity = environment_.getMarketShock().getShockIntensity();
            uint64_t baseFreeze = static_cast<uint64_t>(std::max(5.0, 5.0 * intensity));
            for (auto& agent : agents_) {
                if (agent->getAgentType() == AgentType::MARKET_MAKER) {
                    uint64_t agentFreeze = std::max(2ULL, static_cast<uint64_t>(baseFreeze * (0.6 + 0.1 * (agent->getAgentID() % 5))));
                    static_cast<MarketMaker*>(agent.get())->freeze(agentFreeze);
                }
            }
        }
        environment_.getMarketShock().injectShock(environment_, type, currentStep_);
    }

    [[nodiscard]] MarketEnvironment& getEnvironment() noexcept { return environment_; }
    [[nodiscard]] const MarketEnvironment& getEnvironment() const noexcept { return environment_; }
    [[nodiscard]] const SimulationConfig& getConfig() const noexcept { return config_; }
    [[nodiscard]] const std::vector<std::unique_ptr<TradingAgent>>& getAgents() const noexcept { return agents_; }

private:
    uint64_t currentStep_{0};
    SimulationState state_{SimulationState::UNINITIALIZED};
    SimulationConfig config_;
    MarketEnvironment environment_;

    std::vector<std::unique_ptr<TradingAgent>> agents_;
};

} // namespace lob
