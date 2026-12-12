#include "agents/MarketMaker.hpp"
#include "environment/MarketEnvironment.hpp"
#include <algorithm>
#include <cmath>

namespace lob {

void MarketMaker::step(MarketEnvironment& env) {
    // 0. Check freeze state
    if (frozenTicks_ > 0) {
        --frozenTicks_;
        cancelAllActiveOrders(env);
        return; // Withhold liquidity during panic freeze
    }

    // 1. Cancel previous resting quotes to refresh the book
    cancelAllActiveOrders(env);

    // 2. Obtain current reference price
    auto midOpt = env.getOrderBook().getMidPrice();
    Price refPrice = midOpt.has_value() 
        ? static_cast<Price>(*midOpt) 
        : static_cast<Price>(env.getMarketPrice());

    if (refPrice <= 0) refPrice = 10000;

    // 3. Avellaneda-Stoikov inventory skew:
    // When long inventory, skew reservation price downward; when short, skew upward.
    double inventorySkew = static_cast<double>(inventory_) * gamma_ * 10.0;
    Price reservationPrice = refPrice - static_cast<Price>(std::round(inventorySkew));

    // Dynamic spread widening during high volatility
    double vol = env.getVolatilityAnalyzer().getVolatilityScore();
    double spreadMultiplier = 1.0 + std::min(5.0, vol * 0.2);
    Price effectiveHalfSpread = static_cast<Price>(std::round(baseHalfSpread_ * spreadMultiplier));
    if (effectiveHalfSpread < 2) effectiveHalfSpread = 2;

    // Multi-tier ladder offsets spanning from tight quotes to deep crisis absorption
    static const Price LADDER_OFFSETS[] = {0, 15, 40, 100, 250, 500, 800, 1200};

    // 4. Quote symmetric or skewed ladder levels
    for (size_t level = 0; level < numLevels_; ++level) {
        Price stepOffset = (level < 8) ? LADDER_OFFSETS[level] : static_cast<Price>(level * 150);

        // Bid order
        Price bidPrice = reservationPrice - effectiveHalfSpread - stepOffset;
        if (bidPrice > 0) {
            Order bid(generateOrderId(), agentId_, Side::BUY, OrderType::LIMIT,
                      bidPrice, quoteSize_, env.getCurrentTick());
            placeOrder(env, bid);
        }

        // Ask order
        Price askPrice = reservationPrice + effectiveHalfSpread + stepOffset;
        if (askPrice > bidPrice) {
            Order ask(generateOrderId(), agentId_, Side::SELL, OrderType::LIMIT,
                      askPrice, quoteSize_, env.getCurrentTick());
            placeOrder(env, ask);
        }
    }
}

} // namespace lob
