#include "agents/RLAgent.hpp"
#include "environment/MarketEnvironment.hpp"

namespace lob {

void RLAgent::executeAction(MarketEnvironment& env, int32_t actionType, double priceOffset, uint32_t quantity) {
    if (quantity == 0 && actionType >= 1 && actionType <= 4) {
        quantity = 10; // Default lot size
    }

    switch (actionType) {
        case 0: // HOLD
            break;

        case 1: { // BUY_MARKET
            Order buyOrder(
                generateOrderId(),
                agentId_,
                Side::BUY,
                OrderType::MARKET,
                0,
                quantity,
                env.getCurrentTick()
            );
            placeOrder(env, buyOrder);
            break;
        }

        case 2: { // SELL_MARKET
            Order sellOrder(
                generateOrderId(),
                agentId_,
                Side::SELL,
                OrderType::MARKET,
                0,
                quantity,
                env.getCurrentTick()
            );
            placeOrder(env, sellOrder);
            break;
        }

        case 3: { // LIMIT_BUY
            Price limitPrice = static_cast<Price>(env.getMarketPrice() + priceOffset);
            if (limitPrice <= 0) limitPrice = 100;
            Order limitBuy(
                generateOrderId(),
                agentId_,
                Side::BUY,
                OrderType::LIMIT,
                limitPrice,
                quantity,
                env.getCurrentTick()
            );
            placeOrder(env, limitBuy);
            break;
        }

        case 4: { // LIMIT_SELL
            Price limitPrice = static_cast<Price>(env.getMarketPrice() + priceOffset);
            if (limitPrice <= 0) limitPrice = 100;
            Order limitSell(
                generateOrderId(),
                agentId_,
                Side::SELL,
                OrderType::LIMIT,
                limitPrice,
                quantity,
                env.getCurrentTick()
            );
            placeOrder(env, limitSell);
            break;
        }

        case 5: { // CANCEL_ALL
            cancelAllActiveOrders(env);
            break;
        }

        default:
            break;
    }
}

} // namespace lob
