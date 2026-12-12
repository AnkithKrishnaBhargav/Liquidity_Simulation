#include "environment/MarketEnvironment.hpp"

namespace lob {

MarketEnvironment::MarketEnvironment(double initialPrice, double crashThreshold)
    : marketPrice_(initialPrice), prevPrice_(initialPrice),
      marketVolume_(0), prevVolume_(0), currentTick_(0),
      flashCrashDetector_(crashThreshold) {
    updateMarket();
}

void MarketEnvironment::reset(double initialPrice) {
    marketPrice_ = initialPrice;
    prevPrice_ = initialPrice;
    marketVolume_ = 0;
    prevVolume_ = 0;
    currentTick_ = 0;

    orderBook_.clear();
    tradeEngine_.reset();
    volatilityAnalyzer_.reset();
    flashCrashDetector_.reset();
    recentTrades_.clear();

    updateMarket();
}

ExecutionReport MarketEnvironment::processOrder(Order order) {
    auto report = tradeEngine_.processOrder(orderBook_, order, currentTick_);

    if (report.totalFilledQty > 0) {
        marketVolume_ += report.totalFilledQty;
        marketPrice_ = report.averageExecutionPrice;
        for (const auto& tr : report.trades) {
            recentTrades_.push_back(tr);
            if (tradeListener_) {
                tradeListener_(tr);
            }
        }
    }

    return report;
}

void MarketEnvironment::updateMarket() {
    auto bb = orderBook_.getBestBid();
    auto ba = orderBook_.getBestAsk();

    if (bb.has_value() && ba.has_value()) {
        marketPrice_ = static_cast<double>(*bb + *ba) / 2.0;
    } else if (tradeEngine_.getLastTradedPrice() > 0) {
        // Book is one-sided (e.g. all bids or asks were wiped out by a shock)
        marketPrice_ = static_cast<double>(tradeEngine_.getLastTradedPrice());
    } else if (bb.has_value()) {
        marketPrice_ = static_cast<double>(*bb);
    } else if (ba.has_value()) {
        marketPrice_ = static_cast<double>(*ba);
    }

    double priceDelta = marketPrice_ - prevPrice_;
    uint64_t volumeDelta = marketVolume_ - prevVolume_;

    latestLiquidity_ = liquidityEngine_.calculateLiquidity(orderBook_, priceDelta, volumeDelta);
    volatilityAnalyzer_.calculateVolatility(marketPrice_);
    flashCrashDetector_.detectCrash(currentTick_, marketPrice_, latestLiquidity_);

    prevPrice_ = marketPrice_;
    prevVolume_ = marketVolume_;
}

void MarketEnvironment::simulationTick() {
    currentTick_++;
    recentTrades_.clear();
    updateMarket();
}

} // namespace lob
