#include "environment/ScenarioManager.hpp"
#include <algorithm>
#include <numeric>
#include <iostream>

namespace lob {

ScenarioConfig ScenarioManager::createDefaultConfig(ScenarioType type, double intensity, uint64_t shockTick) {
    ScenarioConfig cfg;
    cfg.type = type;
    cfg.shockTick = shockTick;
    cfg.shockIntensity = intensity;

    cfg.simConfig.numMarketMakers = 5;
    cfg.simConfig.numMomentumTraders = 20;
    cfg.simConfig.numLiquidityTraders = 15;
    cfg.simConfig.numNoiseTraders = 100;
    cfg.simConfig.numInstitutionalTraders = 2;
    cfg.simConfig.marketDuration = 100;
    cfg.simConfig.initialPrice = 10000.0;

    switch (type) {
        case ScenarioType::BASELINE:
            cfg.name = "Baseline Normal Market";
            break;
        case ScenarioType::SELL_SHOCK:
            cfg.name = "Institutional Sell Shock Crisis";
            break;
        case ScenarioType::LIQUIDITY_FREEZE:
            cfg.name = "Market Maker Liquidity Freeze";
            break;
        case ScenarioType::VOLATILITY_SPIKE:
            cfg.name = "Volatility Spike Cascade";
            break;
        case ScenarioType::MARKET_PANIC:
            cfg.name = "Systemic Market Panic";
            break;
    }
    return cfg;
}

void ScenarioManager::loadScenario(const ScenarioConfig& config) {
    currentConfig_ = config;
}

void ScenarioManager::switchScenario(ScenarioType type) {
    currentConfig_ = createDefaultConfig(type, currentConfig_.shockIntensity, currentConfig_.shockTick);
}

ScenarioResult ScenarioManager::runScenario(SimulationController& controller) {
    controller.initializeSimulation(currentConfig_.simConfig);
    controller.startSimulation();

    ScenarioResult result;
    result.scenarioName = currentConfig_.name;
    result.type = currentConfig_.type;
    result.totalSteps = currentConfig_.simConfig.marketDuration;
    result.initialPrice = currentConfig_.simConfig.initialPrice;
    result.minPrice = currentConfig_.simConfig.initialPrice;
    result.maxPrice = currentConfig_.simConfig.initialPrice;

    double peakPrice = currentConfig_.simConfig.initialPrice;
    double spreadSum = 0.0;
    double liqSum = 0.0;
    bool shockInjected = false;
    uint64_t postShockRecoveryCounter = 0;

    for (uint64_t tick = 1; tick <= currentConfig_.simConfig.marketDuration; ++tick) {
        // Scheduled shock injection
        if (tick == currentConfig_.shockTick && currentConfig_.type != ScenarioType::BASELINE) {
            ShockType sType;
            switch (currentConfig_.type) {
                case ScenarioType::SELL_SHOCK: sType = ShockType::SELL_SHOCK; break;
                case ScenarioType::LIQUIDITY_FREEZE: sType = ShockType::LIQUIDITY_FREEZE; break;
                case ScenarioType::VOLATILITY_SPIKE: sType = ShockType::VOLATILITY_SPIKE; break;
                case ScenarioType::MARKET_PANIC: sType = ShockType::MARKET_PANIC; break;
                default: sType = ShockType::SELL_SHOCK; break;
            }
            controller.getEnvironment().getMarketShock().setShockIntensity(currentConfig_.shockIntensity);
            controller.injectShock(sType);
            shockInjected = true;
        }

        controller.step();

        const auto& env = controller.getEnvironment();
        const auto& liq = env.getLiquidityMetrics();
        double currentPrice = env.getMarketPrice();

        // Track price extrema and drawdown
        if (currentPrice > peakPrice) peakPrice = currentPrice;
        if (currentPrice < result.minPrice) result.minPrice = currentPrice;
        if (currentPrice > result.maxPrice) result.maxPrice = currentPrice;

        double drawdown = (peakPrice > 0.0) ? (peakPrice - currentPrice) / peakPrice : 0.0;
        if (drawdown > result.maxDrawdownPercent) {
            result.maxDrawdownPercent = drawdown;
        }

        // Track spread
        if (liq.bidAskSpread < 999990.0) {
            spreadSum += liq.bidAskSpread;
            if (liq.bidAskSpread > result.maxSpread) {
                result.maxSpread = liq.bidAskSpread;
            }
        }

        // Track liquidity index
        liqSum += liq.liquidityIndex;
        if (liq.liquidityIndex < result.minLiquidityIndex) {
            result.minLiquidityIndex = liq.liquidityIndex;
        }

        // Recovery tracking post-shock
        if (shockInjected && tick > currentConfig_.shockTick) {
            if (env.getFlashCrashDetector().isCrashActive()) {
                postShockRecoveryCounter++;
            }
        }

        ScenarioStepRecord rec{
            tick,
            currentPrice,
            liq.bidAskSpread,
            liq.liquidityIndex,
            liq.orderImbalance,
            env.getVolatilityAnalyzer().getVolatilityScore(),
            env.getMarketVolume(),
            env.getTradeEngine().getTransactionCount(),
            env.getFlashCrashDetector().isCrashActive()
        };
        result.stepRecords.push_back(rec);
    }

    const auto& finalEnv = controller.getEnvironment();
    result.finalPrice = finalEnv.getMarketPrice();
    result.totalTrades = finalEnv.getTradeEngine().getTransactionCount();
    result.totalVolume = finalEnv.getMarketVolume();
    result.flashCrashCount = finalEnv.getFlashCrashDetector().getCrashCount();
    result.avgSpread = (result.totalSteps > 0) ? (spreadSum / result.totalSteps) : 0.0;
    result.avgLiquidityIndex = (result.totalSteps > 0) ? (liqSum / result.totalSteps) : 0.0;
    result.recoveryTicks = postShockRecoveryCounter;
    result.recovered = (result.finalPrice >= result.initialPrice * 0.98 && result.minLiquidityIndex > 0.3);

    resultsHistory_.push_back(result);
    return result;
}

} // namespace lob
