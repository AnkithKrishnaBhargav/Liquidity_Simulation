#include "analytics/MarketShock.hpp"
#include "environment/MarketEnvironment.hpp"
#include <iostream>
#include <vector>

namespace lob {

void MarketShock::injectShock(MarketEnvironment& env, ShockType type, Timestamp timestamp) {
    std::cout << "\n[MARKET SHOCK] Injecting shock event: " << shockTypeToString(type) 
              << " (Intensity: " << shockIntensity_ << ") at tick " << timestamp << std::endl;

    switch (type) {
        case ShockType::SELL_SHOCK: {
            // Massive aggressive sell order flooding the market
            Quantity shockQty = static_cast<Quantity>(1500 * shockIntensity_);
            Order sellOrder(
                shockOrderIdCounter_++,
                999999, // Institutional distress seller
                Side::SELL,
                OrderType::MARKET,
                0,
                shockQty,
                timestamp
            );
            env.processOrder(sellOrder);
            break;
        }

        case ShockType::LIQUIDITY_FREEZE: {
            // Market makers withdraw bids and asks, evaporating depth
            auto& book = env.getOrderBook();
            std::vector<OrderId> bidsToCancel;
            std::vector<OrderId> asksToCancel;

            // Collect active bid orders
            for (const auto& [price, level] : book.getBids()) {
                for (const auto& ord : level.orders) {
                    bidsToCancel.push_back(ord.id);
                }
            }

            // Collect active ask orders
            for (const auto& [price, level] : book.getAsks()) {
                for (const auto& ord : level.orders) {
                    asksToCancel.push_back(ord.id);
                }
            }

            // Cancel 80% of resting bids and 80% of resting asks symmetrically
            size_t numBidsToCancel = static_cast<size_t>(bidsToCancel.size() * 0.80);
            for (size_t i = 0; i < numBidsToCancel; ++i) {
                book.removeOrder(bidsToCancel[i]);
            }
            size_t numAsksToCancel = static_cast<size_t>(asksToCancel.size() * 0.80);
            for (size_t i = 0; i < numAsksToCancel; ++i) {
                book.removeOrder(asksToCancel[i]);
            }
            break;
        }

        case ShockType::VOLATILITY_SPIKE: {
            amplifyVolatility(env, 2.5 * shockIntensity_, timestamp);
            break;
        }

        case ShockType::MARKET_PANIC: {
            // Dual impact: Liquidity Freeze followed immediately by Institutional Dump
            injectShock(env, ShockType::LIQUIDITY_FREEZE, timestamp);
            Quantity panicSellQty = static_cast<Quantity>(2000 * shockIntensity_);
            Order panicOrder(
                shockOrderIdCounter_++,
                999998,
                Side::SELL,
                OrderType::MARKET,
                0,
                panicSellQty,
                timestamp
            );
            env.processOrder(panicOrder);
            break;
        }
    }

    env.updateMarket();
}

void MarketShock::amplifyVolatility(MarketEnvironment& env, double factor, Timestamp timestamp) {
    // Place alternating aggressive buy and sell market orders to sweep book and amplify volatility
    for (int i = 0; i < 4; ++i) {
        Quantity volQty = static_cast<Quantity>(150 * factor);

        Order buySwing(
            shockOrderIdCounter_++,
            999990,
            Side::BUY,
            OrderType::MARKET,
            0,
            volQty,
            timestamp
        );
        env.processOrder(buySwing);

        Order sellSwing(
            shockOrderIdCounter_++,
            999991,
            Side::SELL,
            OrderType::MARKET,
            0,
            volQty,
            timestamp
        );
        env.processOrder(sellSwing);
    }
}

} // namespace lob
