#include "analytics/FlashCrashDetector.hpp"
#include <iostream>
#include <cmath>
#include <algorithm>

namespace lob {

void FlashCrashDetector::reset() noexcept {
    peakPrice_ = 0.0;
    baselineSpread_ = 0.0;
    crashCount_ = 0;
    crashActive_ = false;
    lastCrashTick_ = 0;
    alerts_.clear();
}

void FlashCrashDetector::sendAlert(const CrashAlert& alert) {
    alerts_.push_back(alert);
    std::cout << "\n>>> [FLASH CRASH DETECTED at tick " << alert.timestamp << "] <<<\n"
              << "    Reason: " << alert.reason << "\n"
              << "    Price: " << alert.currentPrice << " (Peak: " << alert.peakPrice 
              << ", Drawdown: " << (alert.drawdownPercent * 100.0) << "%)\n"
              << "    Spread: " << alert.spread << " | Liquidity Index: " << alert.liquidityIndex << "\n"
              << std::endl;
}

bool FlashCrashDetector::detectCrash(uint64_t currentTimestamp, double currentPrice, const LiquidityMetrics& metrics) {
    if (currentPrice <= 0.0 || currentTimestamp == 0) return false;

    if (peakPrice_ <= 0.0) {
        peakPrice_ = currentPrice;
    } else if (currentPrice > peakPrice_) {
        // Trailing peak price
        peakPrice_ = currentPrice;
    }

    if (baselineSpread_ <= 0.0 && metrics.bidAskSpread < 999990.0) {
        baselineSpread_ = metrics.bidAskSpread;
    } else if (metrics.bidAskSpread < 999990.0) {
        baselineSpread_ = 0.95 * baselineSpread_ + 0.05 * metrics.bidAskSpread;
    }

    if (baselineSpread_ <= 0.0) return false;

    double drawdown = (peakPrice_ - currentPrice) / peakPrice_;
    bool spreadExploded = (baselineSpread_ > 0.0 && metrics.bidAskSpread >= spreadMultiplierThreshold_ * baselineSpread_) || (metrics.bidAskSpread >= 999990.0);
    bool liquidityDrained = (metrics.liquidityIndex < 0.25 || metrics.top5BidDepth == 0);

    // Flash crash criteria: significant price drawdown coupled with liquidity drain, spread blow-out, or book vacuum
    if ((drawdown >= crashThreshold_ && liquidityDrained) || 
        (drawdown >= crashThreshold_ * 1.5) || 
        (spreadExploded && drawdown >= crashThreshold_ * 0.75) ||
        (spreadExploded && liquidityDrained && (drawdown >= 0.01 || metrics.top5BidDepth == 0))) {
        if (!crashActive_) {
            crashActive_ = true;
            crashCount_++;
            lastCrashTick_ = currentTimestamp;

            std::string reason;
            if (drawdown >= crashThreshold_ && liquidityDrained) {
                reason = "Severe drawdown coupled with critical liquidity depletion";
            } else if (spreadExploded) {
                reason = "Sudden spread blow-out and order book vacuum";
            } else {
                reason = "Violent price cascade exceeding threshold";
            }

            CrashAlert alert{
                currentTimestamp,
                drawdown,
                currentPrice,
                peakPrice_,
                metrics.bidAskSpread,
                metrics.liquidityIndex,
                reason
            };
            sendAlert(alert);
            return true;
        }
    } else {
        if (drawdown < crashThreshold_ * 0.5 && metrics.liquidityIndex > 0.5) {
            crashActive_ = false; // Recovered
        }
    }

    return false;
}

} // namespace lob
