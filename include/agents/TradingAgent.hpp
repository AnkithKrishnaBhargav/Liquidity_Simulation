#pragma once

#include "core/Order.hpp"
#include "core/Trade.hpp"
#include <vector>
#include <string>
#include <memory>

namespace lob {

class MarketEnvironment; // Forward declaration

enum class AgentType : uint8_t {
    MARKET_MAKER = 0,
    MOMENTUM_TRADER = 1,
    LIQUIDITY_TRADER = 2,
    NOISE_TRADER = 3,
    INSTITUTIONAL_TRADER = 4,
    RL_AGENT = 5
};

constexpr std::string_view agentTypeToString(AgentType type) {
    switch (type) {
        case AgentType::MARKET_MAKER: return "MARKET_MAKER";
        case AgentType::MOMENTUM_TRADER: return "MOMENTUM_TRADER";
        case AgentType::LIQUIDITY_TRADER: return "LIQUIDITY_TRADER";
        case AgentType::NOISE_TRADER: return "NOISE_TRADER";
        case AgentType::INSTITUTIONAL_TRADER: return "INSTITUTIONAL_TRADER";
        case AgentType::RL_AGENT: return "RL_AGENT";
        default: return "UNKNOWN";
    }
}

class TradingAgent {
public:
    TradingAgent(AgentId id, AgentType type, double initialCapital = 1000000.0)
        : agentId_(id), type_(type), capital_(initialCapital), initialCapital_(initialCapital), inventory_(0) {}

    virtual ~TradingAgent() = default;

    // SRS Class 4 Methods & Attributes
    [[nodiscard]] AgentId getAgentID() const noexcept { return agentId_; }
    [[nodiscard]] AgentType getAgentType() const noexcept { return type_; }
    [[nodiscard]] double getCapital() const noexcept { return capital_; }
    [[nodiscard]] int64_t getInventory() const noexcept { return inventory_; }
    [[nodiscard]] double getInitialCapital() const noexcept { return initialCapital_; }

    [[nodiscard]] double getPortfolioValue(double currentMidPrice) const noexcept {
        return capital_ + (static_cast<double>(inventory_) * (currentMidPrice / 100.0));
    }

    [[nodiscard]] double getPnL(double currentMidPrice) const noexcept {
        return getPortfolioValue(currentMidPrice) - initialCapital_;
    }

    // Agent decision cycle called on each simulation tick
    virtual void step(MarketEnvironment& env) = 0;

    // Callback when an order fills
    virtual void onTradeExecution(const Trade& trade, bool isBuyer);

    // Helpers to manage orders
    void placeOrder(MarketEnvironment& env, Order order);
    void cancelOrder(MarketEnvironment& env, OrderId orderId);
    void cancelAllActiveOrders(MarketEnvironment& env);

    [[nodiscard]] const std::vector<OrderId>& getActiveOrders() const noexcept { return activeOrders_; }

protected:
    OrderId generateOrderId() noexcept {
        return (agentId_ * 10000000ULL) + (++localOrderSeq_);
    }

    AgentId agentId_{0};
    AgentType type_{AgentType::NOISE_TRADER};
    double capital_{1000000.0};
    double initialCapital_{1000000.0};
    int64_t inventory_{0};
    uint64_t localOrderSeq_{0};

    std::vector<OrderId> activeOrders_;
};

} // namespace lob
