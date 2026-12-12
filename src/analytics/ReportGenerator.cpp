#include "analytics/ReportGenerator.hpp"
#include <fstream>
#include <sstream>
#include <iomanip>

namespace lob {

std::string ReportGenerator::generateReport(const AnalysisResults& results) const {
    if (reportFormat == "JSON") {
        return generateJsonReport(results);
    } else if (reportFormat == "TEXT") {
        return generateTextReport(results);
    } else if (reportFormat == "CSV") {
        return generateCsvReport(results);
    }
    // Default: MARKDOWN
    return generateMarkdownReport(results);
}

bool ReportGenerator::exportResults(const std::string& filename, const AnalysisResults& results) const {
    std::ofstream out(filename);
    if (!out.is_open()) {
        return false;
    }
    out << generateReport(results);
    out.close();
    return true;
}

std::string ReportGenerator::generateMarkdownReport(const AnalysisResults& results) const {
    std::ostringstream oss;
    oss << "# Market Microstructure and Liquidity Fragility Analysis Report\n\n";
    oss << "## 1. Executive Summary\n\n";
    oss << "| Metric | Value |\n";
    oss << "| :--- | :--- |\n";
    oss << "| **Systemic Risk Score** | " << std::fixed << std::setprecision(2) << results.aggregateRiskScore << " / 100 |\n";
    oss << "| **Average Bid-Ask Spread** | $" << std::fixed << std::setprecision(4) << results.meanSpread << " |\n";
    oss << "| **Maximum Peak Drawdown** | " << std::fixed << std::setprecision(2) << results.maxDrawdownPercent << "% |\n";
    oss << "| **Minimum Liquidity Index** | " << std::fixed << std::setprecision(3) << results.minLiquidityIndex << " |\n";
    oss << "| **Total Matched Trades** | " << results.totalTrades << " |\n";
    oss << "| **Flash Crash Cascade Alerts** | " << results.totalCrashAlerts << " |\n";
    oss << "| **Amihud Illiquidity Ratio** | " << std::scientific << std::setprecision(4) << results.amihudIlliquidity << " |\n";
    oss << "| **Kyle's Lambda (Price Impact)** | " << std::scientific << std::setprecision(4) << results.kyleLambda << " |\n\n";

    oss << "## 2. Qualitative Surveillance Insights\n\n";
    for (const auto& in : results.insights) {
        oss << "- **[" << in.severity << "] " << in.title << "**: " << in.description << "\n";
    }
    oss << "\n";

    if (!results.scenarioRiskRankings.empty()) {
        oss << "## 3. Scenario Fragility Rankings\n\n";
        oss << "| Scenario Name | Fragility Index (0-100) |\n";
        oss << "| :--- | :--- |\n";
        for (const auto& [name, score] : results.scenarioRiskRankings) {
            oss << "| " << name << " | " << std::fixed << std::setprecision(1) << score << " |\n";
        }
        oss << "\n";
    }

    return oss.str();
}

std::string ReportGenerator::generateTextReport(const AnalysisResults& results) const {
    std::ostringstream oss;
    oss << "=================================================================\n";
    oss << "      MARKET MICROSTRUCTURE & LIQUIDITY FRAGILITY REPORT         \n";
    oss << "=================================================================\n\n";
    oss << "SYSTEMIC SUMMARY METRICS:\n";
    oss << "  Aggregate Risk Score:       " << std::fixed << std::setprecision(2) << results.aggregateRiskScore << " / 100\n";
    oss << "  Mean Bid-Ask Spread:        $" << std::fixed << std::setprecision(4) << results.meanSpread << "\n";
    oss << "  Maximum Drawdown:           " << std::fixed << std::setprecision(2) << results.maxDrawdownPercent << "%\n";
    oss << "  Minimum Liquidity Index:    " << std::fixed << std::setprecision(3) << results.minLiquidityIndex << "\n";
    oss << "  Total Trades Executed:      " << results.totalTrades << "\n";
    oss << "  Flash Crash Cascade Alerts: " << results.totalCrashAlerts << "\n";
    oss << "  Amihud Illiquidity Ratio:   " << std::scientific << std::setprecision(4) << results.amihudIlliquidity << "\n";
    oss << "  Kyle's Lambda:              " << std::scientific << std::setprecision(4) << results.kyleLambda << "\n\n";

    oss << "SURVEILLANCE INSIGHTS:\n";
    for (const auto& in : results.insights) {
        oss << "  * [" << in.severity << "] " << in.title << ": " << in.description << "\n";
    }
    oss << "\n";

    if (!results.scenarioRiskRankings.empty()) {
        oss << "SCENARIO FRAGILITY SCORES:\n";
        for (const auto& [name, score] : results.scenarioRiskRankings) {
            oss << "  * " << std::left << std::setw(35) << name << " : "
                << std::fixed << std::setprecision(1) << score << " / 100\n";
        }
        oss << "\n";
    }
    oss << "=================================================================\n";
    return oss.str();
}

std::string ReportGenerator::generateJsonReport(const AnalysisResults& results) const {
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"summary\": {\n";
    oss << "    \"aggregate_risk_score\": " << std::fixed << std::setprecision(2) << results.aggregateRiskScore << ",\n";
    oss << "    \"mean_spread\": " << std::fixed << std::setprecision(4) << results.meanSpread << ",\n";
    oss << "    \"max_drawdown_percent\": " << std::fixed << std::setprecision(2) << results.maxDrawdownPercent << ",\n";
    oss << "    \"min_liquidity_index\": " << std::fixed << std::setprecision(3) << results.minLiquidityIndex << ",\n";
    oss << "    \"total_trades\": " << results.totalTrades << ",\n";
    oss << "    \"total_crash_alerts\": " << results.totalCrashAlerts << ",\n";
    oss << "    \"amihud_illiquidity\": " << std::scientific << std::setprecision(6) << results.amihudIlliquidity << ",\n";
    oss << "    \"kyle_lambda\": " << std::scientific << std::setprecision(6) << results.kyleLambda << "\n";
    oss << "  },\n";
    oss << "  \"insights\": [\n";
    for (size_t i = 0; i < results.insights.size(); ++i) {
        const auto& in = results.insights[i];
        oss << "    {\n";
        oss << "      \"title\": \"" << in.title << "\",\n";
        oss << "      \"description\": \"" << in.description << "\",\n";
        oss << "      \"severity\": \"" << in.severity << "\"\n";
        oss << "    }" << (i + 1 < results.insights.size() ? "," : "") << "\n";
    }
    oss << "  ],\n";
    oss << "  \"scenario_rankings\": {\n";
    size_t count = 0;
    for (const auto& [name, score] : results.scenarioRiskRankings) {
        oss << "    \"" << name << "\": " << std::fixed << std::setprecision(2) << score
            << (++count < results.scenarioRiskRankings.size() ? "," : "") << "\n";
    }
    oss << "  }\n";
    oss << "}\n";
    return oss.str();
}

std::string ReportGenerator::generateCsvReport(const AnalysisResults& results) const {
    std::ostringstream oss;
    oss << "metric,value\n";
    oss << "aggregate_risk_score," << std::fixed << std::setprecision(2) << results.aggregateRiskScore << "\n";
    oss << "mean_spread," << std::fixed << std::setprecision(4) << results.meanSpread << "\n";
    oss << "max_drawdown_percent," << std::fixed << std::setprecision(2) << results.maxDrawdownPercent << "\n";
    oss << "min_liquidity_index," << std::fixed << std::setprecision(3) << results.minLiquidityIndex << "\n";
    oss << "total_trades," << results.totalTrades << "\n";
    oss << "total_crash_alerts," << results.totalCrashAlerts << "\n";
    oss << "amihud_illiquidity," << std::scientific << std::setprecision(6) << results.amihudIlliquidity << "\n";
    oss << "kyle_lambda," << std::scientific << std::setprecision(6) << results.kyleLambda << "\n";
    return oss.str();
}

} // namespace lob
