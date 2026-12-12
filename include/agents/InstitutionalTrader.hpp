#pragma once

#include "TradingAgent.hpp"

namespace lob {

class InstitutionalTrader : public TradingAgent {
public:
    InstitutionalTrader(AgentId id, double initialCapital = 20000000.0)
        : TradingAgent(id, AgentType::INSTITUTIONAL_TRADER, initialCapital) {}

    void step(MarketEnvironment& env) override;

    void triggerBlockOrder(Side side, Quantity quantity, bool aggressive = true) noexcept {
        blockSide_ = side;
        blockQuantity_ = quantity;
        blockAggressive_ = aggressive;
        blockPending_ = true;
    }

    [[nodiscard]] bool isBlockPending() const noexcept { return blockPending_; }

private:
    bool blockPending_{false};
    Side blockSide_{Side::SELL};
    Quantity blockQuantity_{0};
    bool blockAggressive_{true};
};

} // namespace lob
