#pragma once

#include "TradingAgent.hpp"
#include <random>

namespace lob {

class MarketMaker : public TradingAgent {
public:
    MarketMaker(AgentId id, double initialCapital = 5000000.0,
                Price baseHalfSpread = 10, Quantity quoteSize = 25, size_t numLevels = 8)
        : TradingAgent(id, AgentType::MARKET_MAKER, initialCapital),
          baseHalfSpread_(baseHalfSpread), quoteSize_(quoteSize), numLevels_(numLevels) {}

    void step(MarketEnvironment& env) override;

    void setInventoryRiskTolerance(double gamma) noexcept { gamma_ = gamma; }
    void freeze(uint64_t ticks) noexcept { frozenTicks_ = ticks; }
    [[nodiscard]] bool isFrozen() const noexcept { return frozenTicks_ > 0; }

private:
    Price baseHalfSpread_{10};   // 10 cents ($0.10) base spread
    Quantity quoteSize_{25};     // Units per level
    size_t numLevels_{8};        // Number of ladder levels quoted
    double gamma_{0.005};        // Inventory risk penalty factor
    uint64_t frozenTicks_{0};    // Cooldown ticks during liquidity freeze
};

} // namespace lob
