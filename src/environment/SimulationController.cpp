#include "environment/SimulationController.hpp"
#include <algorithm>
#include <random>

namespace lob {

void SimulationController::initializeSimulation(const SimulationConfig& config) {
    config_ = config;
    currentStep_ = 0;
    agents_.clear();
    environment_.reset(config.initialPrice);

    environment_.setTradeListener([this](const Trade& tr) {
        dispatchTrade(tr);
    });

    std::mt19937 masterRng(config.randomSeed);
    AgentId idCounter = 1;

    // 1. Create Market Makers
    for (size_t i = 0; i < config.numMarketMakers; ++i) {
        agents_.push_back(std::make_unique<MarketMaker>(idCounter++));
    }

    // 2. Create Momentum Traders
    for (size_t i = 0; i < config.numMomentumTraders; ++i) {
        agents_.push_back(std::make_unique<MomentumTrader>(idCounter++));
    }

    // 3. Create Liquidity Traders (alternating buy/sell mandates)
    for (size_t i = 0; i < config.numLiquidityTraders; ++i) {
        Side s = (i % 2 == 0) ? Side::BUY : Side::SELL;
        agents_.push_back(std::make_unique<LiquidityTrader>(idCounter++, s));
    }

    // 4. Create Noise Traders with deterministic seeds from masterRng
    for (size_t i = 0; i < config.numNoiseTraders; ++i) {
        agents_.push_back(std::make_unique<NoiseTrader>(idCounter++, static_cast<uint32_t>(masterRng())));
    }

    // 5. Create Institutional Traders
    for (size_t i = 0; i < config.numInstitutionalTraders; ++i) {
        agents_.push_back(std::make_unique<InstitutionalTrader>(idCounter++));
    }

    // Initial warm-up: let Market Makers seed the order book with initial quotes
    for (auto& agent : agents_) {
        if (agent->getAgentType() == AgentType::MARKET_MAKER) {
            agent->step(environment_);
        }
    }
    environment_.updateMarket();

    state_ = SimulationState::INITIALIZED;
}

void SimulationController::startSimulation() {
    if (state_ == SimulationState::INITIALIZED || state_ == SimulationState::PAUSED) {
        state_ = SimulationState::RUNNING;
    }
}

void SimulationController::updateEnvironment() {
    environment_.updateMarket();
}

void SimulationController::step() {
    if (state_ != SimulationState::RUNNING && state_ != SimulationState::INITIALIZED) {
        return;
    }

    // Execute agent actions
    // Market makers quote first to maintain fresh liquidity
    for (auto& agent : agents_) {
        if (agent->getAgentType() == AgentType::MARKET_MAKER) {
            agent->step(environment_);
        }
    }

    // Other trading agents interact with the market
    for (auto& agent : agents_) {
        if (agent->getAgentType() != AgentType::MARKET_MAKER) {
            agent->step(environment_);
        }
    }

    // Advance market clock and recalculate market indicators
    environment_.simulationTick();
    currentStep_++;
}

void SimulationController::run(uint64_t steps) {
    startSimulation();
    for (uint64_t i = 0; i < steps; ++i) {
        if (state_ == SimulationState::STOPPED) break;
        step();
    }
}

AgentId SimulationController::addRLAgent(double initialCapital) {
    AgentId newId = static_cast<AgentId>(agents_.size() + 1001);
    agents_.push_back(std::make_unique<RLAgent>(newId, initialCapital));
    return newId;
}

TradingAgent* SimulationController::getAgent(AgentId agentId) noexcept {
    for (auto& a : agents_) {
        if (a->getAgentID() == agentId) {
            return a.get();
        }
    }
    return nullptr;
}

RLAgent* SimulationController::getRLAgent(AgentId agentId) noexcept {
    TradingAgent* a = getAgent(agentId);
    if (a && a->getAgentType() == AgentType::RL_AGENT) {
        return static_cast<RLAgent*>(a);
    }
    return nullptr;
}

void SimulationController::dispatchTrade(const Trade& tr) {
    TradingAgent* taker = getAgent(tr.takerAgentId);
    if (taker) {
        taker->onTradeExecution(tr, tr.takerSide == Side::BUY);
    }
    TradingAgent* maker = getAgent(tr.makerAgentId);
    if (maker) {
        maker->onTradeExecution(tr, tr.takerSide != Side::BUY);
    }
}

void SimulationController::setSeed(uint32_t seed) {
    config_.randomSeed = seed;
    initializeSimulation(config_);
}

} // namespace lob
