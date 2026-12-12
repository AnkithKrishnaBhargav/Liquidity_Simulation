#include "core/OrderBook.hpp"
#include <algorithm>

namespace lob {

bool OrderBook::addOrder(const Order& order) {
    if (order.remainingQty == 0) {
        return false;
    }

    if (orderLookup_.find(order.id) != orderLookup_.end()) {
        return false; // Order with this ID already exists
    }

    if (order.side == Side::BUY) {
        auto [it, inserted] = bids_.try_emplace(order.price, PriceLevel(order.price));
        auto orderIt = it->second.addOrder(order);
        orderLookup_[order.id] = OrderLocation{Side::BUY, order.price, orderIt};
    } else {
        auto [it, inserted] = asks_.try_emplace(order.price, PriceLevel(order.price));
        auto orderIt = it->second.addOrder(order);
        orderLookup_[order.id] = OrderLocation{Side::SELL, order.price, orderIt};
    }

    return true;
}

bool OrderBook::removeOrder(OrderId orderId) {
    auto it = orderLookup_.find(orderId);
    if (it == orderLookup_.end()) {
        return false; // Order not found
    }

    const auto& loc = it->second;
    if (loc.side == Side::BUY) {
        auto levelIt = bids_.find(loc.price);
        if (levelIt != bids_.end()) {
            levelIt->second.removeOrder(loc.it);
            if (levelIt->second.empty()) {
                bids_.erase(levelIt);
            }
        }
    } else {
        auto levelIt = asks_.find(loc.price);
        if (levelIt != asks_.end()) {
            levelIt->second.removeOrder(loc.it);
            if (levelIt->second.empty()) {
                asks_.erase(levelIt);
            }
        }
    }

    orderLookup_.erase(it);
    return true;
}

std::optional<Price> OrderBook::getBestBid() const noexcept {
    if (bids_.empty()) return std::nullopt;
    return bids_.begin()->first;
}

std::optional<Price> OrderBook::getBestAsk() const noexcept {
    if (asks_.empty()) return std::nullopt;
    return asks_.begin()->first;
}

std::optional<double> OrderBook::getMidPrice() const noexcept {
    auto bb = getBestBid();
    auto ba = getBestAsk();
    if (bb.has_value() && ba.has_value()) {
        return static_cast<double>(*bb + *ba) / 2.0;
    }
    return std::nullopt;
}

std::optional<Price> OrderBook::getSpread() const noexcept {
    auto bb = getBestBid();
    auto ba = getBestAsk();
    if (bb.has_value() && ba.has_value()) {
        return *ba - *bb;
    }
    return std::nullopt;
}

std::vector<LevelInfo> OrderBook::getBidDepth(size_t maxLevels) const {
    std::vector<LevelInfo> depth;
    depth.reserve(std::min(maxLevels, bids_.size()));

    size_t count = 0;
    for (const auto& [price, level] : bids_) {
        if (count++ >= maxLevels) break;
        depth.push_back(LevelInfo{price, level.totalVolume, static_cast<uint32_t>(level.orderCount())});
    }
    return depth;
}

std::vector<LevelInfo> OrderBook::getAskDepth(size_t maxLevels) const {
    std::vector<LevelInfo> depth;
    depth.reserve(std::min(maxLevels, asks_.size()));

    size_t count = 0;
    for (const auto& [price, level] : asks_) {
        if (count++ >= maxLevels) break;
        depth.push_back(LevelInfo{price, level.totalVolume, static_cast<uint32_t>(level.orderCount())});
    }
    return depth;
}

uint64_t OrderBook::getTotalBidVolume() const noexcept {
    uint64_t sum = 0;
    for (const auto& [_, level] : bids_) {
        sum += level.totalVolume;
    }
    return sum;
}

uint64_t OrderBook::getTotalAskVolume() const noexcept {
    uint64_t sum = 0;
    for (const auto& [_, level] : asks_) {
        sum += level.totalVolume;
    }
    return sum;
}

double OrderBook::getOrderImbalance(size_t maxLevels) const noexcept {
    uint64_t bidVol = 0;
    uint64_t askVol = 0;

    size_t bCount = 0;
    for (const auto& [_, level] : bids_) {
        if (bCount++ >= maxLevels) break;
        bidVol += level.totalVolume;
    }

    size_t aCount = 0;
    for (const auto& [_, level] : asks_) {
        if (aCount++ >= maxLevels) break;
        askVol += level.totalVolume;
    }

    uint64_t total = bidVol + askVol;
    if (total == 0) return 0.0;
    return static_cast<double>(static_cast<int64_t>(bidVol) - static_cast<int64_t>(askVol)) / static_cast<double>(total);
}

bool OrderBook::hasOrder(OrderId orderId) const noexcept {
    return orderLookup_.find(orderId) != orderLookup_.end();
}

const Order* OrderBook::getOrder(OrderId orderId) const noexcept {
    auto it = orderLookup_.find(orderId);
    if (it == orderLookup_.end()) return nullptr;
    return &(*it->second.it);
}

void OrderBook::clear() noexcept {
    bids_.clear();
    asks_.clear();
    orderLookup_.clear();
}

} // namespace lob
