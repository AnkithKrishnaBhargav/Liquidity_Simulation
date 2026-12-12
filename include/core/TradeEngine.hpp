#pragma once

#include "Order.hpp"
#include "Trade.hpp"
#include "OrderBook.hpp"
#include <vector>
#include <cstdint>
#include <string>

namespace lob {

struct ExecutionReport {
    Order order;
    std::vector<Trade> trades;
    Quantity totalFilledQty{0};
    double averageExecutionPrice{0.0};
    double slippage{0.0};
    bool restingOrderPlaced{false};
    bool success{true};
    std::string rejectionReason;
};

class TradeEngine {
public:
    TradeEngine() = default;
    ~TradeEngine() = default;

    // SRS Class 9 Attributes & Methods
    [[nodiscard]] uint64_t getTransactionCount() const noexcept { return transactionCount_; }
    [[nodiscard]] uint64_t getTotalVolumeTraded() const noexcept { return totalVolumeTraded_; }
    [[nodiscard]] Price getLastTradedPrice() const noexcept { return lastTradedPrice_; }

    [[nodiscard]] bool validateTrade(const Order& order) const noexcept;
    
    // Core order processing and matching loop
    ExecutionReport processOrder(OrderBook& book, Order order, Timestamp currentTimestamp);

    // Cancel an active order
    bool cancelOrder(OrderBook& book, OrderId orderId);

    void reset() noexcept {
        transactionCount_ = 0;
        totalVolumeTraded_ = 0;
        lastTradedPrice_ = 0;
        nextTradeId_ = 1;
    }

private:
    Trade executeTrade(Order& incoming, Order& resting, Price matchPrice, Quantity matchQty,
                       Timestamp timestamp, double slippage);

    uint64_t transactionCount_{0};
    uint64_t totalVolumeTraded_{0};
    Price lastTradedPrice_{0};
    TradeId nextTradeId_{1};
};

} // namespace lob
