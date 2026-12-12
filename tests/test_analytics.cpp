#include "analytics/MetricsCalculator.hpp"
#include "analytics/AnalyticsEngine.hpp"
#include "analytics/ReportGenerator.hpp"
#include <iostream>
#include <cassert>
#include <filesystem>
#include <fstream>

using namespace lob;

void testMetricsCalculator() {
    std::cout << "[TEST] Running testMetricsCalculator..." << std::endl;

    MetricsCalculator calc;
    assert(calc.riskScore == 0.0);

    // Test Kyle Lambda on linear relationship DP = 0.5 * Q
    std::vector<double> dp = {0.5, 1.0, -0.5, -1.0};
    std::vector<double> q = {1.0, 2.0, -1.0, -2.0};
    double lambda = MetricsCalculator::computeKyleLambda(dp, q);
    assert(std::abs(lambda - 0.5) < 1e-4);

    // Test Amihud illiquidity
    std::vector<double> rets = {0.02, 0.04, 0.01};
    std::vector<double> dollars = {1000.0, 2000.0, 1000.0};
    double amihud = MetricsCalculator::computeAmihudIlliquidity(rets, dollars);
    assert(amihud > 0.0);

    std::cout << "  -> Kyle's Lambda: " << lambda << std::endl;
    std::cout << "  -> Amihud Ratio:  " << amihud << std::endl;
    std::cout << "[PASSED] testMetricsCalculator\n" << std::endl;
}

void testAnalyticsEngineAndInsights() {
    std::cout << "[TEST] Running testAnalyticsEngineAndInsights..." << std::endl;

    ScenarioResult r1;
    r1.scenarioName = "Baseline Normal Market";
    r1.type = ScenarioType::BASELINE;
    r1.maxDrawdownPercent = 0.18;
    r1.avgSpread = 0.071;
    r1.minLiquidityIndex = 0.759;
    r1.totalTrades = 4263;
    r1.flashCrashCount = 0;

    ScenarioResult r2;
    r2.scenarioName = "Institutional Sell Shock Crisis";
    r2.type = ScenarioType::SELL_SHOCK;
    r2.maxDrawdownPercent = 0.19;
    r2.avgSpread = 0.073;
    r2.minLiquidityIndex = 0.750;
    r2.totalTrades = 4372;
    r2.flashCrashCount = 0;

    ScenarioResult r3;
    r3.scenarioName = "Market Maker Liquidity Freeze";
    r3.type = ScenarioType::LIQUIDITY_FREEZE;
    r3.maxDrawdownPercent = 0.14;
    r3.avgSpread = 0.082;
    r3.minLiquidityIndex = 0.678;
    r3.totalTrades = 4242;
    r3.flashCrashCount = 0;

    ScenarioResult r4;
    r4.scenarioName = "Systemic Market Panic";
    r4.type = ScenarioType::MARKET_PANIC;
    r4.maxDrawdownPercent = 0.35;
    r4.avgSpread = 0.165;
    r4.minLiquidityIndex = 0.220;
    r4.totalTrades = 3950;
    r4.flashCrashCount = 2;

    std::vector<ScenarioResult> scenarioResults = {r1, r2, r3, r4};

    std::vector<ScenarioStepRecord> stepRecords;
    for (uint64_t t = 1; t <= 50; ++t) {
        ScenarioStepRecord rec;
        rec.tick = t;
        rec.price = 100.0 - (t > 25 ? (t - 25) * 0.1 : 0.0);
        rec.spread = (t > 25) ? 0.20 : 0.05;
        rec.liquidityIndex = (t > 25) ? 0.22 : 0.85;
        rec.volume = (t > 25) ? 250 : 2000;
        rec.orderImbalance = (t > 25) ? -0.4 : 0.0;
        rec.volatilityScore = (t > 25) ? 0.05 : 0.01;
        rec.isCrashActive = (t == 30 || t == 31);
        stepRecords.push_back(rec);
    }

    AnalyticsEngine engine;
    engine.performAnalysis(scenarioResults, stepRecords);

    const auto& res = engine.getResults();
    assert(res.totalCrashAlerts == 2);
    assert(res.totalTrades > 0);
    assert(res.minLiquidityIndex < 0.30);
    assert(!res.insights.empty());
    assert(res.scenarioRiskRankings.find("Systemic Market Panic") != res.scenarioRiskRankings.end());

    std::cout << "  -> Total Trades:    " << res.totalTrades << std::endl;
    std::cout << "  -> Aggregate Risk:  " << res.aggregateRiskScore << " / 100" << std::endl;
    std::cout << "  -> Total Insights:  " << res.insights.size() << std::endl;
    for (const auto& in : res.insights) {
        std::cout << "     [" << in.severity << "] " << in.title << std::endl;
    }
    std::cout << "[PASSED] testAnalyticsEngineAndInsights\n" << std::endl;
}

void testReportGeneratorExport() {
    std::cout << "[TEST] Running testReportGeneratorExport (Markdown, Text, JSON, CSV)..." << std::endl;

    ScenarioResult r1;
    r1.scenarioName = "Baseline Normal Market";
    r1.type = ScenarioType::BASELINE;
    r1.maxDrawdownPercent = 0.18;
    r1.avgSpread = 0.071;
    r1.minLiquidityIndex = 0.759;
    r1.totalTrades = 4263;
    r1.flashCrashCount = 0;

    ScenarioResult r2;
    r2.scenarioName = "Systemic Market Panic";
    r2.type = ScenarioType::MARKET_PANIC;
    r2.maxDrawdownPercent = 0.35;
    r2.avgSpread = 0.165;
    r2.minLiquidityIndex = 0.220;
    r2.totalTrades = 3950;
    r2.flashCrashCount = 2;

    std::vector<ScenarioResult> scenarioResults = {r1, r2};

    std::vector<ScenarioStepRecord> stepRecords;
    for (uint64_t t = 1; t <= 20; ++t) {
        ScenarioStepRecord rec;
        rec.tick = t;
        rec.price = 100.0 - t * 0.05;
        rec.spread = 0.08;
        rec.liquidityIndex = 0.75;
        rec.volume = 1600;
        rec.orderImbalance = 0.0;
        rec.volatilityScore = 0.01;
        rec.isCrashActive = false;
        stepRecords.push_back(rec);
    }

    AnalyticsEngine engine;
    engine.performAnalysis(scenarioResults, stepRecords);

    std::filesystem::create_directories("data/results");

    // Test Markdown report
    ReportGenerator mdGen("MARKDOWN");
    std::string mdText = mdGen.generateReport(engine.getResults());
    assert(mdText.find("# Market Microstructure") != std::string::npos);
    bool mdOk = mdGen.exportResults("data/results/test_unit_analytics_report.md", engine.getResults());
    assert(mdOk && std::filesystem::exists("data/results/test_unit_analytics_report.md"));

    // Test JSON report
    ReportGenerator jsonGen("JSON");
    std::string jsonText = jsonGen.generateReport(engine.getResults());
    assert(jsonText.find("\"aggregate_risk_score\"") != std::string::npos);
    bool jsonOk = jsonGen.exportResults("data/results/test_unit_analytics_report.json", engine.getResults());
    assert(jsonOk && std::filesystem::exists("data/results/test_unit_analytics_report.json"));

    // Test CSV report
    ReportGenerator csvGen("CSV");
    std::string csvText = csvGen.generateReport(engine.getResults());
    assert(csvText.find("aggregate_risk_score") != std::string::npos);
    bool csvOk = csvGen.exportResults("data/results/test_unit_analytics_summary.csv", engine.getResults());
    assert(csvOk && std::filesystem::exists("data/results/test_unit_analytics_summary.csv"));

    // Test TEXT report
    ReportGenerator txtGen("TEXT");
    std::string txt = txtGen.generateReport(engine.getResults());
    assert(txt.find("MARKET MICROSTRUCTURE") != std::string::npos);

    std::cout << "  -> Markdown exported: data/results/test_unit_analytics_report.md" << std::endl;
    std::cout << "  -> JSON exported:     data/results/test_unit_analytics_report.json" << std::endl;
    std::cout << "  -> CSV exported:      data/results/test_unit_analytics_summary.csv" << std::endl;
    std::cout << "[PASSED] testReportGeneratorExport\n" << std::endl;
}

int main() {
    std::cout << "=================================================================" << std::endl;
    std::cout << "       PHASE 6: ANALYTICS, METRICS & REPORTING TEST SUITE        " << std::endl;
    std::cout << "=================================================================" << std::endl;

    testMetricsCalculator();
    testAnalyticsEngineAndInsights();
    testReportGeneratorExport();

    std::cout << ">>> ALL PHASE 6 C++ ANALYTICS TESTS PASSED SUCCESSFULLY! <<<\n" << std::endl;
    return 0;
}
