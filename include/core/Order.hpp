#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <chrono>

namespace lob {

using OrderId = uint64_t;
using AgentId = uint64_t;
using Price = int64_t;     // Price in fixed-point ticks (e.g. 10000 = $100.00 if scale is 100)
using Quantity = uint32_t; // Number of units/shares
using Timestamp = uint64_t;// Simulation tick or nanoseconds timestamp

enum class Side : uint8_t {
    BUY = 0,
    SELL = 1
};

enum class OrderType : uint8_t {
    LIMIT = 0,
    MARKET = 1,
    CANCEL = 2
};

enum class OrderStatus : uint8_t {
    NEW = 0,
    PARTIALLY_FILLED = 1,
    FILLED = 2,
    CANCELLED = 3,
    REJECTED = 4
};

constexpr std::string_view sideToString(Side side) {
    switch (side) {
        case Side::BUY: return "BUY";
        case Side::SELL: return "SELL";
        default: return "UNKNOWN";
    }
}

constexpr std::string_view orderTypeToString(OrderType type) {
    switch (type) {
        case OrderType::LIMIT: return "LIMIT";
        case OrderType::MARKET: return "MARKET";
        case OrderType::CANCEL: return "CANCEL";
        default: return "UNKNOWN";
    }
}

constexpr std::string_view statusToString(OrderStatus status) {
    switch (status) {
        case OrderStatus::NEW: return "NEW";
        case OrderStatus::PARTIALLY_FILLED: return "PARTIALLY_FILLED";
        case OrderStatus::FILLED: return "FILLED";
        case OrderStatus::CANCELLED: return "CANCELLED";
        case OrderStatus::REJECTED: return "REJECTED";
        default: return "UNKNOWN";
    }
}

struct Order {
    OrderId id{0};
    AgentId agentId{0};
    Side side{Side::BUY};
    OrderType type{OrderType::LIMIT};
    Price price{0};             // Ignored for pure market orders
    Quantity originalQty{0};    // Initial size
    Quantity remainingQty{0};   // Unfilled size
    Timestamp timestamp{0};     // Creation/submission timestamp
    OrderStatus status{OrderStatus::NEW};

    Order() = default;

    Order(OrderId id_, AgentId agentId_, Side side_, OrderType type_, Price price_, Quantity qty_, Timestamp timestamp_ = 0)
        : id(id_), agentId(agentId_), side(side_), type(type_), price(price_),
          originalQty(qty_), remainingQty(qty_), timestamp(timestamp_), status(OrderStatus::NEW) {}

    [[nodiscard]] bool isFilled() const noexcept {
        return remainingQty == 0;
    }

    [[nodiscard]] Quantity filledQty() const noexcept {
        return originalQty - remainingQty;
    }
};

} // namespace lob
