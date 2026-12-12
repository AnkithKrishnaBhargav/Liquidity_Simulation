#include "analytics/AnalyticsEngine.hpp"
#include <numeric>
#include <cmath>
#include <algorithm>

namespace lob {

void AnalyticsEngine::performAnalysis(const std::vector<ScenarioResult>& scenarioResults,
                                      const std::vector<ScenarioStepRecord>& stepRecords) {
    results = AnalysisResults{};

    if (scenarioResults.empty() && stepRecords.empty()) {
        return;
    }

    // 1. Process Scenario-level aggregated results
    if (!scenarioResults.empty()) {
        double spreadSum = 0.0;
        double maxDD = 0.0;
        double minLiq = 1.0;
        uint32_t trades = 0;
        uint32_t crashes = 0;

        for (const auto& sr : scenarioResults) {
            spreadSum += sr.avgSpread;
            if (sr.maxDrawdownPercent > maxDD) {
                maxDD = sr.maxDrawdownPercent;
            }
            if (sr.minLiquidityIndex < minLiq) {
                minLiq = sr.minLiquidityIndex;
            }
            trades += static_cast<uint32_t>(sr.totalTrades);
            crashes += static_cast<uint32_t>(sr.flashCrashCount);

            // Compute Scenario Fragility Score in [0, 100]
            double fragility = (sr.maxDrawdownPercent * 2.0) +
                               ((1.0 - sr.minLiquidityIndex) * 50.0) +
                               (sr.flashCrashCount * 25.0);
            results.scenarioRiskRankings[sr.scenarioName] = std::clamp(fragility, 0.0, 100.0);
        }

        results.meanSpread = spreadSum / scenarioResults.size();
        results.maxDrawdownPercent = maxDD;
        results.minLiquidityIndex = minLiq;
        results.totalTrades = trades;
        results.totalCrashAlerts = crashes;
    }

    // 2. Microstructure econometric metrics from StepRecords
    if (stepRecords.size() >= 2) {
        std::vector<double> returns;
        std::vector<double> dollarVolumes;
        std::vector<double> priceChanges;
        std::vector<double> flowImbalances;

        for (size_t i = 1; i < stepRecords.size(); ++i) {
            double prevMid = stepRecords[i - 1].price;
            double currMid = stepRecords[i].price;

            if (prevMid > 1e-4) {
                double ret = (currMid - prevMid) / prevMid;
                returns.push_back(ret);
                priceChanges.push_back(currMid - prevMid);

                double dollarVol = stepRecords[i].volume * currMid;
                dollarVolumes.push_back(std::max(1.0, dollarVol));

                flowImbalances.push_back(stepRecords[i].orderImbalance);
            }
        }

        results.amihudIlliquidity = MetricsCalculator::computeAmihudIlliquidity(returns, dollarVolumes);
        results.kyleLambda = MetricsCalculator::computeKyleLambda(priceChanges, flowImbalances);
    }

    // 3. Compute overall aggregate risk score
    double baseRisk = (results.maxDrawdownPercent * 1.5) +
                      ((1.0 - results.minLiquidityIndex) * 45.0) +
                      (results.totalCrashAlerts * 20.0);
    results.aggregateRiskScore = std::clamp(baseRisk, 0.0, 100.0);

    // 4. Generate structured qualitative insights
    generateInsights();
}

void AnalyticsEngine::generateInsights() {
    results.insights.clear();

    // Insight 1: Flash crash resilience
    if (results.totalCrashAlerts > 0) {
        results.insights.push_back({
            "Flash Crash Alert",
            "Systemic cascade detected: order book depth evaporated under stress leading to rapid price collapse.",
            "CRITICAL"
        });
    } else {
        results.insights.push_back({
            "Crash Containment",
            "Zero flash crash cascades triggered: resting limit quotes and market makers maintained continuity.",
            "INFO"
        });
    }

    // Insight 2: Liquidity cliff detection
    if (results.minLiquidityIndex < 0.30) {
        results.insights.push_back({
            "Liquidity Cliff Warning",
            "Composite liquidity index dropped below critical threshold (0.30), exposing market to high slippage.",
            "WARNING"
        });
    } else {
        results.insights.push_back({
            "Adequate Liquidity Buffer",
            "Composite liquidity index remained above 0.30 across all test regimes.",
            "INFO"
        });
    }

    // Insight 3: Bid-ask spread expansion
    if (results.meanSpread > 0.15) {
        results.insights.push_back({
            "Spread Widening Friction",
            "Average bid-ask spread exceeded $0.15, indicating heightened market maker inventory risk aversion.",
            "WARNING"
        });
    }

    // Insight 4: Most fragile scenario identification
    std::string highestRiskScenario = "None";
    double highestScore = -1.0;
    for (const auto& [name, score] : results.scenarioRiskRankings) {
        if (score > highestScore) {
            highestScore = score;
            highestRiskScenario = name;
        }
    }

    if (highestScore > 0.0) {
        results.insights.push_back({
            "Peak Vulnerability Regime",
            "Highest systemic fragility observed under scenario: " + highestRiskScenario +
            " (Risk Index: " + std::to_string(static_cast<int>(highestScore)) + "/100).",
            highestScore > 50.0 ? "CRITICAL" : "INFO"
        });
    }
}

} // namespace lob
