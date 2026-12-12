#include "agents/MomentumTrader.hpp"
#include "environment/MarketEnvironment.hpp"

namespace lob {

void MomentumTrader::step(MarketEnvironment& env) {
    auto trend = env.getVolatilityAnalyzer().analyzeTrend();
    double momentum = env.getVolatilityAnalyzer().getTrendMomentum();

    if (trend == MarketTrend::BULLISH && inventory_ < maxInventory_ && momentum > 0.0) {
        // Place aggressive buy order
        Order buyOrder(
            generateOrderId(),
            agentId_,
            Side::BUY,
            OrderType::MARKET,
            0,
            tradeSize_,
            env.getCurrentTick()
        );
        placeOrder(env, buyOrder);
    } else if (trend == MarketTrend::BEARISH && inventory_ > -maxInventory_ && momentum < 0.0) {
        // Place aggressive sell order
        Order sellOrder(
            generateOrderId(),
            agentId_,
            Side::SELL,
            OrderType::MARKET,
            0,
            tradeSize_,
            env.getCurrentTick()
        );
        placeOrder(env, sellOrder);
    }
}

} // namespace lob
