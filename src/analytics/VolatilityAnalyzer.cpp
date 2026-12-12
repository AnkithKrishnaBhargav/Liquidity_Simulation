#include "analytics/VolatilityAnalyzer.hpp"
#include <cmath>
#include <numeric>

namespace lob {

void VolatilityAnalyzer::reset() noexcept {
    priceHistory_.clear();
    volatilityScore_ = 0.0;
    trendMomentum_ = 0.0;
    fastEma_ = 0.0;
    slowEma_ = 0.0;
    initialized_ = false;
}

double VolatilityAnalyzer::calculateVolatility(double currentPrice) {
    if (currentPrice <= 0.0) return volatilityScore_;

    priceHistory_.push_back(currentPrice);
    if (priceHistory_.size() > windowSize_) {
        priceHistory_.pop_front();
    }

    // Update EMA for trend detection
    if (!initialized_) {
        fastEma_ = currentPrice;
        slowEma_ = currentPrice;
        initialized_ = true;
    } else {
        const double alphaFast = 2.0 / (1.0 + 8.0);  // 8-period EMA
        const double alphaSlow = 2.0 / (1.0 + 20.0); // 20-period EMA
        fastEma_ = alphaFast * currentPrice + (1.0 - alphaFast) * fastEma_;
        slowEma_ = alphaSlow * currentPrice + (1.0 - alphaSlow) * slowEma_;
    }

    trendMomentum_ = fastEma_ - slowEma_;

    if (priceHistory_.size() < 3) {
        volatilityScore_ = 0.0;
        return 0.0;
    }

    // Realized volatility of log returns
    std::vector<double> logReturns;
    logReturns.reserve(priceHistory_.size() - 1);
    for (size_t i = 1; i < priceHistory_.size(); ++i) {
        logReturns.push_back(std::log(priceHistory_[i] / priceHistory_[i - 1]));
    }

    double mean = std::accumulate(logReturns.begin(), logReturns.end(), 0.0) / logReturns.size();
    double sqDiffSum = 0.0;
    for (double r : logReturns) {
        sqDiffSum += (r - mean) * (r - mean);
    }

    double variance = sqDiffSum / (logReturns.size() - 1);
    volatilityScore_ = std::sqrt(variance) * 100.0; // Scaled for clarity

    return volatilityScore_;
}

MarketTrend VolatilityAnalyzer::analyzeTrend() const noexcept {
    if (!initialized_) return MarketTrend::NEUTRAL;
    double diffPercent = (fastEma_ - slowEma_) / slowEma_;
    if (diffPercent > 0.002) {
        return MarketTrend::BULLISH;
    } else if (diffPercent < -0.002) {
        return MarketTrend::BEARISH;
    }
    return MarketTrend::NEUTRAL;
}

} // namespace lob
