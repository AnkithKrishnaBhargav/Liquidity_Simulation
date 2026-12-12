#include "agents/NoiseTrader.hpp"
#include "environment/MarketEnvironment.hpp"

namespace lob {

void NoiseTrader::step(MarketEnvironment& env) {
    std::uniform_real_distribution<double> uniform01(0.0, 1.0);
    if (uniform01(rng_) > activityProb_) {
        return; // Idle this tick
    }

    // Cancel old orders: maintain bounded active orders and prevent stale order accumulation
    if (!activeOrders_.empty() && (activeOrders_.size() >= 2 || uniform01(rng_) < 0.50)) {
        cancelOrder(env, activeOrders_.front());
    }

    Side side = uniform01(rng_) < 0.5 ? Side::BUY : Side::SELL;
    bool isMarket = uniform01(rng_) < 0.25; // 25% market, 75% limit

    std::uniform_int_distribution<Quantity> qtyDist(1, 15);
    Quantity qty = qtyDist(rng_);

    if (isMarket) {
        Order marketOrder(
            generateOrderId(),
            agentId_,
            side,
            OrderType::MARKET,
            0,
            qty,
            env.getCurrentTick()
        );
        placeOrder(env, marketOrder);
    } else {
        auto midOpt = env.getOrderBook().getMidPrice();
        Price mid = midOpt.has_value() 
            ? static_cast<Price>(*midOpt) 
            : static_cast<Price>(env.getMarketPrice());

        std::uniform_int_distribution<Price> offsetDist(-20, 20);
        Price price = mid + offsetDist(rng_);
        if (price <= 0) price = 10000;

        Order limitOrder(
            generateOrderId(),
            agentId_,
            side,
            OrderType::LIMIT,
            price,
            qty,
            env.getCurrentTick()
        );
        placeOrder(env, limitOrder);
    }
}

} // namespace lob
