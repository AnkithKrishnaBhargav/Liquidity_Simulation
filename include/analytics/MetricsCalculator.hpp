#pragma once

#include "environment/MarketEnvironment.hpp"
#include <vector>
#include <string>
#include <cstdint>
#include <cmath>
#include <numeric>
#include <algorithm>

namespace lob {

class MetricsCalculator {
public:
    double riskScore{0.0};

    MetricsCalculator() = default;

    // Ingests instantaneous state from environment tick
    void computeMetrics(const MarketEnvironment& env) {
        double spread = env.getLiquidityMetrics().bidAskSpread;
        double liqIdx = env.getLiquidityMetrics().liquidityIndex;
        double vol = env.getVolatilityAnalyzer().getVolatilityScore();
        uint32_t volVolume = static_cast<uint32_t>(env.getMarketVolume());

        spreads_.push_back(spread);
        liquidityIndices_.push_back(liqIdx);
        volatilities_.push_back(vol);
        volumes_.push_back(volVolume);

        double mid = env.getMarketPrice();
        if (mid > 0.0) {
            if (peakPrice_ < mid) {
                peakPrice_ = mid;
            }
            double dd = (peakPrice_ - mid) / peakPrice_;
            if (dd > maxDrawdown_) {
                maxDrawdown_ = dd;
            }
        }

        evaluateRisk();
    }

    // Evaluates systemic risk score in [0.0, 100.0]
    double evaluateRisk() {
        if (liquidityIndices_.empty()) {
            riskScore = 0.0;
            return riskScore;
        }

        double latestLiq = liquidityIndices_.back();
        double latestSpread = spreads_.back();
        double latestVol = volatilities_.back();

        double avgSpread = getMeanSpread();
        double spreadRatio = (avgSpread > 1e-6) ? (latestSpread / avgSpread) : 1.0;

        // Weights: 40% illiquidity, 30% spread expansion, 30% volatility & drawdown
        double liqComponent = (1.0 - latestLiq) * 40.0;
        double spreadComponent = std::min(30.0, (spreadRatio - 1.0) * 15.0);
        if (spreadComponent < 0.0) spreadComponent = 0.0;
        double volComponent = std::min(30.0, latestVol * 300.0 + maxDrawdown_ * 30.0);

        riskScore = std::clamp(liqComponent + spreadComponent + volComponent, 0.0, 100.0);
        return riskScore;
    }

    // Amihud (2002) Illiquidity Measure: 1/N * sum(|R_t| / DollarVolume_t)
    static double computeAmihudIlliquidity(const std::vector<double>& returns, const std::vector<double>& dollarVolumes) {
        if (returns.empty() || returns.size() != dollarVolumes.size()) {
            return 0.0;
        }
        double sum = 0.0;
        size_t validPoints = 0;
        for (size_t i = 0; i < returns.size(); ++i) {
            if (dollarVolumes[i] > 1e-4) {
                sum += std::abs(returns[i]) / dollarVolumes[i];
                validPoints++;
            }
        }
        return validPoints > 0 ? (sum / static_cast<double>(validPoints)) : 0.0;
    }

    // Kyle's Lambda (Price Impact Coefficient): Cov(Delta P, Q) / Var(Q)
    static double computeKyleLambda(const std::vector<double>& priceChanges, const std::vector<double>& orderFlowImbalance) {
        if (priceChanges.size() < 2 || priceChanges.size() != orderFlowImbalance.size()) {
            return 0.0;
        }
        size_t n = priceChanges.size();
        double meanDP = std::accumulate(priceChanges.begin(), priceChanges.end(), 0.0) / n;
        double meanQ = std::accumulate(orderFlowImbalance.begin(), orderFlowImbalance.end(), 0.0) / n;

        double cov = 0.0;
        double varQ = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double diffDP = priceChanges[i] - meanDP;
            double diffQ = orderFlowImbalance[i] - meanQ;
            cov += diffDP * diffQ;
            varQ += diffQ * diffQ;
        }

        return (varQ > 1e-9) ? (cov / varQ) : 0.0;
    }

    // Aggregate Statistical Getters
    double getMeanSpread() const {
        if (spreads_.empty()) return 0.0;
        return std::accumulate(spreads_.begin(), spreads_.end(), 0.0) / spreads_.size();
    }

    double getMinLiquidityIndex() const {
        if (liquidityIndices_.empty()) return 1.0;
        double minVal = 1.0;
        for (double v : liquidityIndices_) {
            if (v < minVal) minVal = v;
        }
        return minVal;
    }

    double getMaxDrawdown() const {
        return maxDrawdown_;
    }

    double getMeanVolatility() const {
        if (volatilities_.empty()) return 0.0;
        return std::accumulate(volatilities_.begin(), volatilities_.end(), 0.0) / volatilities_.size();
    }

    const std::vector<double>& getSpreads() const { return spreads_; }
    const std::vector<double>& getLiquidityIndices() const { return liquidityIndices_; }
    const std::vector<double>& getVolatilities() const { return volatilities_; }
    const std::vector<uint32_t>& getVolumes() const { return volumes_; }

    void reset() {
        riskScore = 0.0;
        spreads_.clear();
        liquidityIndices_.clear();
        volatilities_.clear();
        volumes_.clear();
        peakPrice_ = 0.0;
        maxDrawdown_ = 0.0;
    }

private:
    std::vector<double> spreads_;
    std::vector<double> liquidityIndices_;
    std::vector<double> volatilities_;
    std::vector<uint32_t> volumes_;
    double peakPrice_{0.0};
    double maxDrawdown_{0.0};
};

} // namespace lob
