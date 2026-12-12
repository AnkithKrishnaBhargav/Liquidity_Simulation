#pragma once

#include "TradingAgent.hpp"

namespace lob {

class MomentumTrader : public TradingAgent {
public:
    MomentumTrader(AgentId id, double initialCapital = 1000000.0,
                   Quantity tradeSize = 10, int64_t maxInventory = 300)
        : TradingAgent(id, AgentType::MOMENTUM_TRADER, initialCapital),
          tradeSize_(tradeSize), maxInventory_(maxInventory) {}

    void step(MarketEnvironment& env) override;

private:
    Quantity tradeSize_{10};
    int64_t maxInventory_{300};
};

} // namespace lob
