#pragma once

#include "analytics/LiquidityEngine.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace lob {

struct CrashAlert {
    uint64_t timestamp{0};
    double drawdownPercent{0.0};
    double currentPrice{0.0};
    double peakPrice{0.0};
    double spread{0.0};
    double liquidityIndex{0.0};
    std::string reason;
};

class FlashCrashDetector {
public:
    explicit FlashCrashDetector(double crashThresholdDrawdown = 0.05, double spreadThresholdMultiplier = 3.0)
        : crashThreshold_(crashThresholdDrawdown),
          spreadMultiplierThreshold_(spreadThresholdMultiplier) {}

    // SRS Class 11 Methods
    bool detectCrash(uint64_t currentTimestamp, double currentPrice, const LiquidityMetrics& metrics);
    void sendAlert(const CrashAlert& alert);

    [[nodiscard]] double getCrashThreshold() const noexcept { return crashThreshold_; }
    [[nodiscard]] bool isCrashActive() const noexcept { return crashActive_; }
    [[nodiscard]] const std::vector<CrashAlert>& getAlerts() const noexcept { return alerts_; }
    [[nodiscard]] uint64_t getCrashCount() const noexcept { return crashCount_; }

    void reset() noexcept;

private:
    double crashThreshold_{0.05};           // 5% drawdown threshold in short window
    double spreadMultiplierThreshold_{3.0}; // 3x spread expansion threshold
    double peakPrice_{0.0};
    double baselineSpread_{0.0};
    uint64_t crashCount_{0};
    bool crashActive_{false};
    uint64_t lastCrashTick_{0};

    std::vector<CrashAlert> alerts_;
};

} // namespace lob
