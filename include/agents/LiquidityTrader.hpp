#pragma once

#include "TradingAgent.hpp"

namespace lob {

class LiquidityTrader : public TradingAgent {
public:
    LiquidityTrader(AgentId id, Side targetSide, Quantity totalTargetQty = 200,
                    Quantity trancheSize = 10, double initialCapital = 1000000.0)
        : TradingAgent(id, AgentType::LIQUIDITY_TRADER, initialCapital),
          targetSide_(targetSide), remainingTargetQty_(totalTargetQty),
          trancheSize_(trancheSize) {}

    void step(MarketEnvironment& env) override;

    [[nodiscard]] Quantity getRemainingTargetQty() const noexcept { return remainingTargetQty_; }
    void onTradeExecution(const Trade& trade, bool isBuyer) override;

private:
    Side targetSide_{Side::BUY};
    Quantity remainingTargetQty_{200};
    Quantity trancheSize_{10};
    uint64_t lastPlacedTick_{0};
};

} // namespace lob
