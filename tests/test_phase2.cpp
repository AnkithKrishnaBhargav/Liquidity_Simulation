#include "environment/SimulationController.hpp"
#include "analytics/LiquidityEngine.hpp"
#include "analytics/VolatilityAnalyzer.hpp"
#include "analytics/FlashCrashDetector.hpp"
#include "analytics/MarketShock.hpp"
#include <iostream>
#include <cassert>
#include <iomanip>

using namespace lob;

void testLiquidityEngineCalculations() {
    std::cout << "[TEST] Running testLiquidityEngineCalculations..." << std::endl;
    OrderBook book;
    LiquidityEngine liqEngine;

    // Empty book check
    auto emptyMetrics = liqEngine.calculateLiquidity(book);
    assert(emptyMetrics.bidAskSpread >= 999990.0);
    assert(emptyMetrics.liquidityIndex < 0.3);

    // Populate book with tight quotes
    book.addOrder(Order(1, 1, Side::BUY, OrderType::LIMIT, 10000, 500, 1));
    book.addOrder(Order(2, 2, Side::SELL, OrderType::LIMIT, 10010, 500, 1));

    auto tightMetrics = liqEngine.calculateLiquidity(book);
    assert(tightMetrics.bidAskSpread == 10.0);
    assert(tightMetrics.top5BidDepth == 500);
    assert(tightMetrics.top5AskDepth == 500);
    assert(tightMetrics.orderImbalance == 0.0);
    assert(tightMetrics.liquidityIndex > 0.6);

    std::cout << "  -> Spread: " << tightMetrics.bidAskSpread 
              << ", Depth: " << (tightMetrics.top5BidDepth + tightMetrics.top5AskDepth)
              << ", Liquidity Index: " << tightMetrics.liquidityIndex << std::endl;
    std::cout << "[PASSED] testLiquidityEngineCalculations" << std::endl;
}

void testVolatilityAnalyzer() {
    std::cout << "[TEST] Running testVolatilityAnalyzer..." << std::endl;
    VolatilityAnalyzer analyzer(10);

    // Initial flat prices -> zero volatility
    for (int i = 0; i < 5; ++i) {
        analyzer.calculateVolatility(100.0);
    }
    assert(analyzer.getVolatilityScore() == 0.0);
    assert(analyzer.analyzeTrend() == MarketTrend::NEUTRAL);

    // Steady upward trend
    for (int i = 1; i <= 10; ++i) {
        analyzer.calculateVolatility(100.0 + i * 2.0);
    }
    assert(analyzer.getVolatilityScore() > 0.0);
    assert(analyzer.analyzeTrend() == MarketTrend::BULLISH);
    assert(analyzer.getTrendMomentum() > 0.0);

    std::cout << "  -> Volatility Score: " << analyzer.getVolatilityScore()
              << ", Trend: " << (analyzer.analyzeTrend() == MarketTrend::BULLISH ? "BULLISH" : "OTHER")
              << ", Fast EMA: " << analyzer.getFastEMA() 
              << ", Slow EMA: " << analyzer.getSlowEMA() << std::endl;
    std::cout << "[PASSED] testVolatilityAnalyzer" << std::endl;
}

void testFlashCrashDetectionAndShock() {
    std::cout << "[TEST] Running testFlashCrashDetectionAndShock..." << std::endl;
    MarketEnvironment env(10000.0, 0.04); // 4% crash threshold ($4.00 drop)

    // Seed market with deep ladder bids down to 92.00 (800 ticks below)
    for (int i = 1; i <= 20; ++i) {
        Price bidPrice = 10000 - i * 40; // 9960, 9920, ..., 9200
        env.processOrder(Order(i * 2 - 1, 1, Side::BUY, OrderType::LIMIT, bidPrice, 50, 1));
        Price askPrice = 10000 + i * 40;
        env.processOrder(Order(i * 2, 2, Side::SELL, OrderType::LIMIT, askPrice, 50, 1));
    }
    env.updateMarket();

    assert(!env.getFlashCrashDetector().isCrashActive());

    // Inject SELL SHOCK: 900 units market sell order, sweeping bids down through 18 levels
    env.getMarketShock().setShockIntensity(1.5);
    env.getMarketShock().injectShock(env, ShockType::SELL_SHOCK, 2);

    // Price should collapse past 4% and trigger the flash crash detector
    assert(env.getFlashCrashDetector().getCrashCount() >= 1);
    assert(env.getFlashCrashDetector().isCrashActive());

    std::cout << "  -> Crashes Detected: " << env.getFlashCrashDetector().getCrashCount()
              << ", Market Price post-shock: $" << (env.getMarketPrice() / 100.0) << std::endl;
    std::cout << "[PASSED] testFlashCrashDetectionAndShock" << std::endl;
}

void testFullMultiAgentSimulationLoop() {
    std::cout << "\n[TEST] Running Full Multi-Agent Simulation Loop (142 Agents)..." << std::endl;
    SimulationController controller;
    SimulationConfig config;
    config.numMarketMakers = 5;
    config.numMomentumTraders = 20;
    config.numLiquidityTraders = 15;
    config.numNoiseTraders = 100;
    config.numInstitutionalTraders = 2;
    config.marketDuration = 60;
    config.initialPrice = 10000.0;

    controller.initializeSimulation(config);
    assert(controller.getAgents().size() == 142);
    assert(controller.getSimulationState() == SimulationState::INITIALIZED);

    std::cout << "  -> Initialized " << controller.getAgents().size() << " heterogeneous agents." << std::endl;

    // Run baseline for 30 ticks
    controller.run(30);

    auto& env = controller.getEnvironment();
    std::cout << "  -> After 30 normal trading ticks:" << std::endl;
    std::cout << "     Market Price: $" << std::fixed << std::setprecision(2) << (env.getMarketPrice() / 100.0)
              << " | Total Vol: " << env.getMarketVolume()
              << " | Total Trades: " << env.getTradeEngine().getTransactionCount()
              << " | Liquidity Index: " << std::setprecision(3) << env.getLiquidityMetrics().liquidityIndex << std::endl;

    assert(env.getMarketVolume() > 0);
    assert(env.getTradeEngine().getTransactionCount() > 0);

    // Inject Market Panic at tick 31
    std::cout << "\n  -> INJECTING MARKET PANIC SHOCK at tick 31..." << std::endl;
    controller.injectShock(ShockType::MARKET_PANIC);

    // Continue simulation for 20 more ticks post-shock
    controller.run(20);

    std::cout << "  -> After shock (tick " << controller.getCurrentStep() << "):" << std::endl;
    std::cout << "     Market Price: $" << std::fixed << std::setprecision(2) << (env.getMarketPrice() / 100.0)
              << " | Total Vol: " << env.getMarketVolume()
              << " | Flash Crash Alerts: " << env.getFlashCrashDetector().getCrashCount()
              << " | Liquidity Index: " << std::setprecision(3) << env.getLiquidityMetrics().liquidityIndex << std::endl;

    assert(env.getFlashCrashDetector().getCrashCount() >= 1);
    std::cout << "[PASSED] Full Multi-Agent Simulation Loop\n" << std::endl;
}

int main() {
    std::cout << "=================================================================\n";
    std::cout << "     PHASE 2: MARKET ENVIRONMENT & MULTI-AGENT SYSTEM TESTS       \n";
    std::cout << "=================================================================\n";

    testLiquidityEngineCalculations();
    testVolatilityAnalyzer();
    testFlashCrashDetectionAndShock();
    testFullMultiAgentSimulationLoop();

    std::cout << ">>> ALL PHASE 2 TESTS PASSED SUCCESSFULLY! <<<\n";
    return 0;
}
