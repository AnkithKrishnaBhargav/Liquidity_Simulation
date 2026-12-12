#include "agents/TradingAgent.hpp"
#include "environment/MarketEnvironment.hpp"
#include <algorithm>

namespace lob {

void TradingAgent::onTradeExecution(const Trade& trade, bool isBuyer) {
    double tradeCost = (static_cast<double>(trade.price) / 100.0) * trade.quantity;
    if (isBuyer) {
        inventory_ += trade.quantity;
        capital_ -= tradeCost;
    } else {
        inventory_ -= trade.quantity;
        capital_ += tradeCost;
    }
}

void TradingAgent::placeOrder(MarketEnvironment& env, Order order) {
    auto report = env.processOrder(order);

    // If resting in book, track it for cancellation later
    if (report.restingOrderPlaced) {
        activeOrders_.push_back(order.id);
    }
}

void TradingAgent::cancelOrder(MarketEnvironment& env, OrderId orderId) {
    auto it = std::find(activeOrders_.begin(), activeOrders_.end(), orderId);
    if (it != activeOrders_.end()) {
        activeOrders_.erase(it);
    }

    Order cancelCmd(orderId, agentId_, Side::BUY, OrderType::CANCEL, 0, 0, env.getCurrentTick());
    env.processOrder(cancelCmd);
}

void TradingAgent::cancelAllActiveOrders(MarketEnvironment& env) {
    auto ordersCopy = activeOrders_;
    for (OrderId oid : ordersCopy) {
        cancelOrder(env, oid);
    }
    activeOrders_.clear();
}

} // namespace lob
