#pragma once

#include "environment/ScenarioManager.hpp"
#include "analytics/MetricsCalculator.hpp"
#include <string>
#include <vector>
#include <map>

namespace lob {

struct MarketInsight {
    std::string title;
    std::string description;
    std::string severity; // "INFO", "WARNING", "CRITICAL"
};

struct AnalysisResults {
    double aggregateRiskScore{0.0};
    double meanSpread{0.0};
    double maxDrawdownPercent{0.0};
    double minLiquidityIndex{1.0};
    uint32_t totalTrades{0};
    uint32_t totalCrashAlerts{0};
    double amihudIlliquidity{0.0};
    double kyleLambda{0.0};
    std::vector<MarketInsight> insights;
    std::map<std::string, double> scenarioRiskRankings;
};

class AnalyticsEngine {
public:
    AnalysisResults results;

    AnalyticsEngine() = default;

    // Ingests scenario outcomes and step telemetry to compute comprehensive analytics
    void performAnalysis(const std::vector<ScenarioResult>& scenarioResults,
                         const std::vector<ScenarioStepRecord>& stepRecords);

    // Evaluates patterns and derives qualitative market microstructure insights
    void generateInsights();

    const AnalysisResults& getResults() const { return results; }
};

} // namespace lob
