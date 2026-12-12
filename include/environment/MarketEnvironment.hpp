#pragma once

#include "core/Order.hpp"
#include "core/Trade.hpp"
#include "core/OrderBook.hpp"
#include "core/TradeEngine.hpp"
#include "analytics/LiquidityEngine.hpp"
#include "analytics/VolatilityAnalyzer.hpp"
#include "analytics/FlashCrashDetector.hpp"
#include "analytics/MarketShock.hpp"
#include <vector>
#include <optional>
#include <functional>

namespace lob {

class MarketEnvironment {
public:
    using TradeListener = std::function<void(const Trade&)>;
    MarketEnvironment(double initialPrice = 10000.0, double crashThreshold = 0.05);
    ~MarketEnvironment() = default;

    void setTradeListener(TradeListener listener) { tradeListener_ = std::move(listener); }

    // SRS Class 8 Attributes & Methods
    [[nodiscard]] double getMarketPrice() const noexcept { return marketPrice_; }
    [[nodiscard]] uint64_t getMarketVolume() const noexcept { return marketVolume_; }
    [[nodiscard]] Timestamp getCurrentTick() const noexcept { return currentTick_; }

    void updateMarket();
    ExecutionReport processOrder(Order order);
    void simulationTick();

    // Component accessors
    OrderBook& getOrderBook() noexcept { return orderBook_; }
    const OrderBook& getOrderBook() const noexcept { return orderBook_; }
    TradeEngine& getTradeEngine() noexcept { return tradeEngine_; }
    const TradeEngine& getTradeEngine() const noexcept { return tradeEngine_; }
    LiquidityEngine& getLiquidityEngine() noexcept { return liquidityEngine_; }
    const LiquidityEngine& getLiquidityEngine() const noexcept { return liquidityEngine_; }
    VolatilityAnalyzer& getVolatilityAnalyzer() noexcept { return volatilityAnalyzer_; }
    const VolatilityAnalyzer& getVolatilityAnalyzer() const noexcept { return volatilityAnalyzer_; }
    FlashCrashDetector& getFlashCrashDetector() noexcept { return flashCrashDetector_; }
    const FlashCrashDetector& getFlashCrashDetector() const noexcept { return flashCrashDetector_; }
    MarketShock& getMarketShock() noexcept { return marketShock_; }

    [[nodiscard]] const std::vector<Trade>& getRecentTrades() const noexcept { return recentTrades_; }
    [[nodiscard]] const LiquidityMetrics& getLiquidityMetrics() const noexcept { return latestLiquidity_; }

    void reset(double initialPrice = 10000.0);

private:
    double marketPrice_{10000.0};
    double prevPrice_{10000.0};
    uint64_t marketVolume_{0};
    uint64_t prevVolume_{0};
    Timestamp currentTick_{0};

    OrderBook orderBook_;
    TradeEngine tradeEngine_;
    LiquidityEngine liquidityEngine_;
    VolatilityAnalyzer volatilityAnalyzer_;
    FlashCrashDetector flashCrashDetector_;
    MarketShock marketShock_;

    LiquidityMetrics latestLiquidity_;
    std::vector<Trade> recentTrades_;
    TradeListener tradeListener_;
};

} // namespace lob
