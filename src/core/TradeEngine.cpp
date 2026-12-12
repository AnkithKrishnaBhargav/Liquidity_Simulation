#include "core/TradeEngine.hpp"
#include <algorithm>

namespace lob {

bool TradeEngine::validateTrade(const Order& order) const noexcept {
    if (order.id == 0 || order.originalQty == 0) {
        return false;
    }
    if (order.type == OrderType::LIMIT && order.price <= 0) {
        return false;
    }
    return true;
}

Trade TradeEngine::executeTrade(Order& incoming, Order& resting, Price matchPrice, Quantity matchQty,
                                Timestamp timestamp, double slippage) {
    incoming.remainingQty -= matchQty;
    resting.remainingQty -= matchQty;

    if (incoming.remainingQty == 0) {
        incoming.status = OrderStatus::FILLED;
    } else {
        incoming.status = OrderStatus::PARTIALLY_FILLED;
    }

    if (resting.remainingQty == 0) {
        resting.status = OrderStatus::FILLED;
    } else {
        resting.status = OrderStatus::PARTIALLY_FILLED;
    }

    Trade trade(
        nextTradeId_++,
        resting.id,
        incoming.id,
        resting.agentId,
        incoming.agentId,
        incoming.side,
        matchPrice,
        matchQty,
        timestamp,
        slippage
    );

    transactionCount_++;
    totalVolumeTraded_ += matchQty;
    lastTradedPrice_ = matchPrice;

    return trade;
}

bool TradeEngine::cancelOrder(OrderBook& book, OrderId orderId) {
    return book.removeOrder(orderId);
}

ExecutionReport TradeEngine::processOrder(OrderBook& book, Order order, Timestamp currentTimestamp) {
    ExecutionReport report;
    report.order = order;

    if (!validateTrade(order)) {
        report.success = false;
        report.order.status = OrderStatus::REJECTED;
        report.rejectionReason = "Validation failed: invalid price or quantity";
        return report;
    }

    if (order.type == OrderType::CANCEL) {
        bool cancelled = cancelOrder(book, order.id);
        report.success = cancelled;
        report.order.status = cancelled ? OrderStatus::CANCELLED : OrderStatus::REJECTED;
        if (!cancelled) {
            report.rejectionReason = "Order not found in book to cancel";
        }
        return report;
    }

    if (order.side == Side::BUY) {
        auto initialBestAsk = book.getBestAsk();
        auto& asks = book.getAsks();

        while (!asks.empty() && report.order.remainingQty > 0) {
            auto askLevelIt = asks.begin();
            Price levelPrice = askLevelIt->first;

            // If incoming is limit order and price is lower than best ask, stop matching
            if (report.order.type == OrderType::LIMIT && report.order.price < levelPrice) {
                break;
            }

            auto& ordersAtLevel = askLevelIt->second.orders;
            while (!ordersAtLevel.empty() && report.order.remainingQty > 0) {
                Order& resting = ordersAtLevel.front();
                Quantity matchQty = std::min(report.order.remainingQty, resting.remainingQty);
                double slip = initialBestAsk.has_value() 
                    ? static_cast<double>(levelPrice - *initialBestAsk) : 0.0;

                Trade trade = executeTrade(report.order, resting, levelPrice, matchQty, currentTimestamp, slip);
                report.trades.push_back(trade);
                askLevelIt->second.reduceVolume(matchQty);

                if (resting.remainingQty == 0) {
                    book.recordDirectRemoval(resting.id);
                    ordersAtLevel.pop_front();
                }
            }

            if (askLevelIt->second.empty()) {
                asks.erase(askLevelIt);
            }
        }

        // If it's a Limit order and has unfilled quantity remaining, rest in the book
        if (report.order.type == OrderType::LIMIT && report.order.remainingQty > 0) {
            book.addOrder(report.order);
            report.restingOrderPlaced = true;
        } else if (report.order.type == OrderType::MARKET && report.order.remainingQty > 0) {
            // Market orders do not rest in the book
            report.order.status = report.order.remainingQty == report.order.originalQty 
                ? OrderStatus::REJECTED : OrderStatus::PARTIALLY_FILLED;
        }
    } else { // Side::SELL
        auto initialBestBid = book.getBestBid();
        auto& bids = book.getBids();

        while (!bids.empty() && report.order.remainingQty > 0) {
            auto bidLevelIt = bids.begin();
            Price levelPrice = bidLevelIt->first;

            // If incoming is limit order and price is higher than best bid, stop matching
            if (report.order.type == OrderType::LIMIT && report.order.price > levelPrice) {
                break;
            }

            auto& ordersAtLevel = bidLevelIt->second.orders;
            while (!ordersAtLevel.empty() && report.order.remainingQty > 0) {
                Order& resting = ordersAtLevel.front();
                Quantity matchQty = std::min(report.order.remainingQty, resting.remainingQty);
                double slip = initialBestBid.has_value() 
                    ? static_cast<double>(*initialBestBid - levelPrice) : 0.0;

                Trade trade = executeTrade(report.order, resting, levelPrice, matchQty, currentTimestamp, slip);
                report.trades.push_back(trade);
                bidLevelIt->second.reduceVolume(matchQty);

                if (resting.remainingQty == 0) {
                    book.recordDirectRemoval(resting.id);
                    ordersAtLevel.pop_front();
                }
            }

            if (bidLevelIt->second.empty()) {
                bids.erase(bidLevelIt);
            }
        }

        // If it's a Limit order and has unfilled quantity remaining, rest in the book
        if (report.order.type == OrderType::LIMIT && report.order.remainingQty > 0) {
            book.addOrder(report.order);
            report.restingOrderPlaced = true;
        } else if (report.order.type == OrderType::MARKET && report.order.remainingQty > 0) {
            report.order.status = report.order.remainingQty == report.order.originalQty 
                ? OrderStatus::REJECTED : OrderStatus::PARTIALLY_FILLED;
        }
    }

    report.totalFilledQty = report.order.originalQty - report.order.remainingQty;
    if (report.totalFilledQty > 0) {
        double totalCost = 0.0;
        double totalSlip = 0.0;
        for (const auto& tr : report.trades) {
            totalCost += static_cast<double>(tr.price) * tr.quantity;
            totalSlip += tr.slippage * tr.quantity;
        }
        report.averageExecutionPrice = totalCost / static_cast<double>(report.totalFilledQty);
        report.slippage = totalSlip / static_cast<double>(report.totalFilledQty);
    }

    return report;
}

} // namespace lob
