#pragma once

#include "analytics/AnalyticsEngine.hpp"
#include <string>

namespace lob {

class ReportGenerator {
public:
    std::string reportFormat{"MARKDOWN"}; // "MARKDOWN", "TEXT", "JSON", "CSV"

    ReportGenerator() = default;
    explicit ReportGenerator(std::string format) : reportFormat(std::move(format)) {}

    // Generates formatted report string from AnalysisResults
    std::string generateReport(const AnalysisResults& results) const;

    // Exports generated report or data to file on disk
    bool exportResults(const std::string& filename, const AnalysisResults& results) const;

private:
    std::string generateMarkdownReport(const AnalysisResults& results) const;
    std::string generateTextReport(const AnalysisResults& results) const;
    std::string generateJsonReport(const AnalysisResults& results) const;
    std::string generateCsvReport(const AnalysisResults& results) const;
};

} // namespace lob
