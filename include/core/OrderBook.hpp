#pragma once

#include "Order.hpp"
#include "PriceLevel.hpp"
#include <map>
#include <unordered_map>
#include <vector>
#include <optional>
#include <functional>

namespace lob {

struct OrderLocation {
    Side side;
    Price price;
    std::list<Order>::iterator it;
};

class OrderBook {
public:
    OrderBook() = default;
    ~OrderBook() = default;

    // Disallow copy to avoid expensive deep copies during simulation, allow move
    OrderBook(const OrderBook&) = delete;
    OrderBook& operator=(const OrderBook&) = delete;
    OrderBook(OrderBook&&) noexcept = default;
    OrderBook& operator=(OrderBook&&) noexcept = default;

    // Core operations defined in SRS
    bool addOrder(const Order& order);
    bool removeOrder(OrderId orderId);
    
    // Top of book queries
    [[nodiscard]] std::optional<Price> getBestBid() const noexcept;
    [[nodiscard]] std::optional<Price> getBestAsk() const noexcept;
    [[nodiscard]] std::optional<double> getMidPrice() const noexcept;
    [[nodiscard]] std::optional<Price> getSpread() const noexcept;

    // Market depth & statistics
    [[nodiscard]] std::vector<LevelInfo> getBidDepth(size_t maxLevels = 5) const;
    [[nodiscard]] std::vector<LevelInfo> getAskDepth(size_t maxLevels = 5) const;
    [[nodiscard]] uint64_t getTotalBidVolume() const noexcept;
    [[nodiscard]] uint64_t getTotalAskVolume() const noexcept;
    [[nodiscard]] double getOrderImbalance(size_t maxLevels = 5) const noexcept;

    // Inspection
    [[nodiscard]] bool hasOrder(OrderId orderId) const noexcept;
    [[nodiscard]] const Order* getOrder(OrderId orderId) const noexcept;
    [[nodiscard]] size_t totalOrders() const noexcept { return orderLookup_.size(); }
    void clear() noexcept;

    // Internal direct access for TradeEngine matching
    auto& getBids() { return bids_; }
    auto& getAsks() { return asks_; }
    const auto& getBids() const { return bids_; }
    const auto& getAsks() const { return asks_; }

    void recordDirectRemoval(OrderId orderId) {
        orderLookup_.erase(orderId);
    }

    void updateOrderLocation(OrderId orderId, Side side, Price price, std::list<Order>::iterator it) {
        orderLookup_[orderId] = OrderLocation{side, price, it};
    }

private:
    // Bid Book: sorted in descending order (highest bid first)
    std::map<Price, PriceLevel, std::greater<Price>> bids_;

    // Ask Book: sorted in ascending order (lowest ask first)
    std::map<Price, PriceLevel, std::less<Price>> asks_;

    // Order lookup index for O(1) cancellations
    std::unordered_map<OrderId, OrderLocation> orderLookup_;
};

} // namespace lob
