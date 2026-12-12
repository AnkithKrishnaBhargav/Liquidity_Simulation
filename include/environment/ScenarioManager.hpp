#pragma once

#include "SimulationConfig.hpp"
#include "SimulationController.hpp"
#include "analytics/MarketShock.hpp"
#include <string>
#include <vector>
#include <memory>

namespace lob {

enum class ScenarioType : uint8_t {
    BASELINE = 0,
    SELL_SHOCK = 1,
    LIQUIDITY_FREEZE = 2,
    VOLATILITY_SPIKE = 3,
    MARKET_PANIC = 4
};

constexpr std::string_view scenarioTypeToString(ScenarioType type) {
    switch (type) {
        case ScenarioType::BASELINE: return "BASELINE";
        case ScenarioType::SELL_SHOCK: return "SELL_SHOCK";
        case ScenarioType::LIQUIDITY_FREEZE: return "LIQUIDITY_FREEZE";
        case ScenarioType::VOLATILITY_SPIKE: return "VOLATILITY_SPIKE";
        case ScenarioType::MARKET_PANIC: return "MARKET_PANIC";
        default: return "UNKNOWN";
    }
}

struct ScenarioConfig {
    ScenarioType type{ScenarioType::BASELINE};
    std::string name{"Baseline"};
    uint64_t shockTick{40};
    double shockIntensity{1.5};
    SimulationConfig simConfig;
};

struct ScenarioStepRecord {
    uint64_t tick{0};
    double price{0.0};
    double spread{0.0};
    double liquidityIndex{0.0};
    double orderImbalance{0.0};
    double volatilityScore{0.0};
    uint64_t volume{0};
    uint64_t trades{0};
    bool isCrashActive{false};
};

struct ScenarioResult {
    std::string scenarioName;
    ScenarioType type;
    uint64_t totalSteps{0};
    uint64_t totalTrades{0};
    uint64_t totalVolume{0};
    double initialPrice{0.0};
    double minPrice{0.0};
    double maxPrice{0.0};
    double finalPrice{0.0};
    double maxDrawdownPercent{0.0};
    double avgSpread{0.0};
    double maxSpread{0.0};
    double minLiquidityIndex{1.0};
    double avgLiquidityIndex{0.0};
    uint64_t flashCrashCount{0};
    bool recovered{true};
    uint64_t recoveryTicks{0};

    std::vector<ScenarioStepRecord> stepRecords;
};

class ScenarioManager {
public:
    ScenarioManager() = default;
    ~ScenarioManager() = default;

    // SRS Class 3 Methods
    void loadScenario(const ScenarioConfig& config);
    void switchScenario(ScenarioType type);

    ScenarioResult runScenario(SimulationController& controller);

    [[nodiscard]] const ScenarioConfig& getCurrentConfig() const noexcept { return currentConfig_; }
    [[nodiscard]] const std::vector<ScenarioResult>& getHistory() const noexcept { return resultsHistory_; }

    static ScenarioConfig createDefaultConfig(ScenarioType type, double intensity = 1.5, uint64_t shockTick = 40);

private:
    ScenarioConfig currentConfig_{createDefaultConfig(ScenarioType::BASELINE)};
    std::vector<ScenarioResult> resultsHistory_;
};

} // namespace lob
