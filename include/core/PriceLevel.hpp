#pragma once

#include "Order.hpp"
#include <list>
#include <cstdint>

namespace lob {

struct PriceLevel {
    Price price{0};
    uint64_t totalVolume{0};
    std::list<Order> orders;

    explicit PriceLevel(Price p = 0) : price(p), totalVolume(0) {}

    [[nodiscard]] size_t orderCount() const noexcept {
        return orders.size();
    }

    [[nodiscard]] bool empty() const noexcept {
        return orders.empty();
    }

    std::list<Order>::iterator addOrder(const Order& order) {
        totalVolume += order.remainingQty;
        orders.push_back(order);
        return std::prev(orders.end());
    }

    void removeOrder(std::list<Order>::iterator it) {
        totalVolume -= it->remainingQty;
        orders.erase(it);
    }

    void reduceVolume(uint32_t qty) noexcept {
        if (qty >= totalVolume) {
            totalVolume = 0;
        } else {
            totalVolume -= qty;
        }
    }
};

struct LevelInfo {
    Price price{0};
    uint64_t volume{0};
    uint32_t count{0};
};

} // namespace lob
