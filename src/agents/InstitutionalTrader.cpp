#include "agents/InstitutionalTrader.hpp"
#include "environment/MarketEnvironment.hpp"

namespace lob {

void InstitutionalTrader::step(MarketEnvironment& env) {
    if (!blockPending_ || blockQuantity_ == 0) {
        return; // Passive state
    }

    // Execute large block
    if (blockAggressive_) {
        Order blockOrder(
            generateOrderId(),
            agentId_,
            blockSide_,
            OrderType::MARKET,
            0,
            blockQuantity_,
            env.getCurrentTick()
        );
        placeOrder(env, blockOrder);
    } else {
        auto midOpt = env.getOrderBook().getMidPrice();
        Price mid = midOpt.has_value() 
            ? static_cast<Price>(*midOpt) 
            : static_cast<Price>(env.getMarketPrice());

        Price limitPrice = blockSide_ == Side::BUY ? mid + 10 : mid - 10;
        Order blockOrder(
            generateOrderId(),
            agentId_,
            blockSide_,
            OrderType::LIMIT,
            limitPrice,
            blockQuantity_,
            env.getCurrentTick()
        );
        placeOrder(env, blockOrder);
    }

    blockPending_ = false;
    blockQuantity_ = 0;
}

} // namespace lob
