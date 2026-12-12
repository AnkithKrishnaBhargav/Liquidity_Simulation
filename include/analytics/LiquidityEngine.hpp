#pragma once

#include "core/OrderBook.hpp"
#include <cstdint>

namespace lob {

struct LiquidityMetrics {
    double bidAskSpread{0.0};
    double relativeSpread{0.0};
    uint64_t top5BidDepth{0};
    uint64_t top5AskDepth{0};
    double orderImbalance{0.0};
    double amihudIlliquidity{0.0};
    double liquidityIndex{1.0}; // [0.0, 1.0] where 0 is complete freeze/collapse
};

class LiquidityEngine {
public:
    LiquidityEngine() = default;
    ~LiquidityEngine() = default;

    // SRS Class 10 Methods
    LiquidityMetrics calculateLiquidity(const OrderBook& book, double priceDelta = 0.0, uint64_t volumeDelta = 0);
    double measureSpread(const OrderBook& book) const noexcept;

    [[nodiscard]] double getLiquidityIndex() const noexcept { return currentMetrics_.liquidityIndex; }
    [[nodiscard]] double getBidAskSpread() const noexcept { return currentMetrics_.bidAskSpread; }
    [[nodiscard]] const LiquidityMetrics& getLatestMetrics() const noexcept { return currentMetrics_; }

private:
    LiquidityMetrics currentMetrics_;
};

} // namespace lob
