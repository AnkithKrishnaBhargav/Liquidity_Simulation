#pragma once

#include "core/Order.hpp"
#include <string>
#include <cstdint>

namespace lob {

class MarketEnvironment; // Forward declaration

enum class ShockType : uint8_t {
    SELL_SHOCK = 0,
    LIQUIDITY_FREEZE = 1,
    VOLATILITY_SPIKE = 2,
    MARKET_PANIC = 3
};

constexpr std::string_view shockTypeToString(ShockType type) {
    switch (type) {
        case ShockType::SELL_SHOCK: return "SELL_SHOCK";
        case ShockType::LIQUIDITY_FREEZE: return "LIQUIDITY_FREEZE";
        case ShockType::VOLATILITY_SPIKE: return "VOLATILITY_SPIKE";
        case ShockType::MARKET_PANIC: return "MARKET_PANIC";
        default: return "UNKNOWN";
    }
}

class MarketShock {
public:
    explicit MarketShock(double shockIntensity = 1.0)
        : shockIntensity_(shockIntensity) {}

    // SRS Class 13 Methods
    void injectShock(MarketEnvironment& env, ShockType type, Timestamp timestamp);
    void amplifyVolatility(MarketEnvironment& env, double factor, Timestamp timestamp);

    [[nodiscard]] double getShockIntensity() const noexcept { return shockIntensity_; }
    void setShockIntensity(double intensity) noexcept { shockIntensity_ = intensity; }

private:
    double shockIntensity_{1.0};
    uint64_t shockOrderIdCounter_{9000000};
};

} // namespace lob
