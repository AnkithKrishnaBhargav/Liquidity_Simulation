#include "agents/LiquidityTrader.hpp"
#include "environment/MarketEnvironment.hpp"
#include <algorithm>

namespace lob {

void LiquidityTrader::onTradeExecution(const Trade& trade, bool isBuyer) {
    TradingAgent::onTradeExecution(trade, isBuyer);
    if ((targetSide_ == Side::BUY && isBuyer) || (targetSide_ == Side::SELL && !isBuyer)) {
        if (trade.quantity >= remainingTargetQty_) {
            remainingTargetQty_ = 0;
        } else {
            remainingTargetQty_ -= trade.quantity;
        }
    }
}

void LiquidityTrader::step(MarketEnvironment& env) {
    if (remainingTargetQty_ == 0) return;

    // Check if active resting order exists
    if (!activeOrders_.empty()) {
        // If order hasn't filled after 10 ticks, cancel and re-peg to top of book
        if (env.getCurrentTick() - lastPlacedTick_ > 10) {
            cancelAllActiveOrders(env);
        } else {
            return; // Wait for fill
        }
    }

    Quantity orderQty = std::min(trancheSize_, remainingTargetQty_);

    if (targetSide_ == Side::BUY) {
        auto bb = env.getOrderBook().getBestBid();
        Price pegPrice = bb.has_value() ? *bb : static_cast<Price>(env.getMarketPrice() - 10);
        Order passiveBuy(
            generateOrderId(),
            agentId_,
            Side::BUY,
            OrderType::LIMIT,
            pegPrice,
            orderQty,
            env.getCurrentTick()
        );
        placeOrder(env, passiveBuy);
        lastPlacedTick_ = env.getCurrentTick();
    } else {
        auto ba = env.getOrderBook().getBestAsk();
        Price pegPrice = ba.has_value() ? *ba : static_cast<Price>(env.getMarketPrice() + 10);
        Order passiveSell(
            generateOrderId(),
            agentId_,
            Side::SELL,
            OrderType::LIMIT,
            pegPrice,
            orderQty,
            env.getCurrentTick()
        );
        placeOrder(env, passiveSell);
        lastPlacedTick_ = env.getCurrentTick();
    }
}

} // namespace lob
