#pragma once

#include <vector>
#include <deque>
#include <cstdint>

namespace lob {

enum class MarketTrend : uint8_t {
    BEARISH = 0,
    NEUTRAL = 1,
    BULLISH = 2
};

class VolatilityAnalyzer {
public:
    explicit VolatilityAnalyzer(size_t windowSize = 30)
        : windowSize_(windowSize), volatilityScore_(0.0) {}

    // SRS Class 12 Methods
    double calculateVolatility(double currentPrice);
    MarketTrend analyzeTrend() const noexcept;

    [[nodiscard]] double getVolatilityScore() const noexcept { return volatilityScore_; }
    [[nodiscard]] double getTrendMomentum() const noexcept { return trendMomentum_; }
    [[nodiscard]] double getFastEMA() const noexcept { return fastEma_; }
    [[nodiscard]] double getSlowEMA() const noexcept { return slowEma_; }

    void reset() noexcept;

private:
    size_t windowSize_{30};
    double volatilityScore_{0.0};
    double trendMomentum_{0.0};
    double fastEma_{0.0};
    double slowEma_{0.0};
    bool initialized_{false};

    std::deque<double> priceHistory_;
};

} // namespace lob
