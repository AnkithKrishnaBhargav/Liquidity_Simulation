#include "environment/SimulationController.hpp"
#include <iostream>
#include <iomanip>

int main() {
    std::cout << "=================================================================\n";
    std::cout << "  Multi-Agent RL Simulation of Liquidity Crises in Financial Markets\n";
    std::cout << "  Distributed Limit Order Book & Heterogeneous Agent Simulation (Phase 2)\n";
    std::cout << "=================================================================\n\n";

    lob::SimulationController controller;
    lob::SimulationConfig config;
    config.numMarketMakers = 5;
    config.numMomentumTraders = 20;
    config.numLiquidityTraders = 15;
    config.numNoiseTraders = 100;
    config.numInstitutionalTraders = 2;
    config.marketDuration = 100;
    config.initialPrice = 10000.0;

    std::cout << "[Init] Initializing Simulation with " << config.totalAgents() << " Agents:\n";
    std::cout << "  - Market Makers:        " << config.numMarketMakers << " (Inventory skew & ladder quoting)\n";
    std::cout << "  - Momentum Traders:     " << config.numMomentumTraders << " (EMA trend-following)\n";
    std::cout << "  - Liquidity Traders:    " << config.numLiquidityTraders << " (Passive tranche execution)\n";
    std::cout << "  - Noise Traders:        " << config.numNoiseTraders << " (Stochastic Poisson order flow)\n";
    std::cout << "  - Institutional Traders:" << config.numInstitutionalTraders << " (Large block capital)\n\n";

    controller.initializeSimulation(config);
    controller.startSimulation();

    std::cout << std::setw(6) << "Tick" 
              << std::setw(12) << "MidPrice" 
              << std::setw(10) << "Spread" 
              << std::setw(14) << "Bid/Ask Depth" 
              << std::setw(10) << "OBI" 
              << std::setw(12) << "LiqIndex" 
              << std::setw(10) << "Trades" 
              << std::setw(12) << "Status" << "\n";
    std::cout << std::string(86, '-') << "\n";

    for (uint64_t tick = 1; tick <= 80; ++tick) {
        // At tick 40, inject an exogenous Sell Shock
        if (tick == 40) {
            std::cout << "\n>>> [TICK 40] INJECTING EXOGENOUS SELL SHOCK (LIQUIDITY STRESS) <<<\n\n";
            controller.injectShock(lob::ShockType::SELL_SHOCK);
        }

        controller.step();

        const auto& env = controller.getEnvironment();
        const auto& liq = env.getLiquidityMetrics();

        if (tick % 5 == 0 || tick == 40 || tick == 41 || tick == 42) {
            std::string status = env.getFlashCrashDetector().isCrashActive() ? "CRASH_ALERT" : "NORMAL";
            std::cout << std::setw(6) << tick 
                      << std::setw(10) << "$" << std::fixed << std::setprecision(2) << (env.getMarketPrice() / 100.0)
                      << std::setw(8) << "$" << std::setprecision(2) << (liq.bidAskSpread / 100.0)
                      << std::setw(7) << liq.top5BidDepth << "/" << std::setw(6) << liq.top5AskDepth
                      << std::setw(10) << std::setprecision(3) << liq.orderImbalance
                      << std::setw(12) << std::setprecision(3) << liq.liquidityIndex
                      << std::setw(10) << env.getTradeEngine().getTransactionCount()
                      << std::setw(12) << status << "\n";
        }
    }

    std::cout << std::string(86, '-') << "\n";
    const auto& finalEnv = controller.getEnvironment();
    std::cout << "\n[Summary] Simulation Complete:\n";
    std::cout << "  Total Transactions:       " << finalEnv.getTradeEngine().getTransactionCount() << "\n";
    std::cout << "  Total Volume Traded:      " << finalEnv.getMarketVolume() << " shares\n";
    std::cout << "  Total Flash Crashes Logged:" << finalEnv.getFlashCrashDetector().getCrashCount() << "\n";
    std::cout << "  Final Market Mid Price:   $" << (finalEnv.getMarketPrice() / 100.0) << "\n";
    std::cout << "  Final Liquidity Index:    " << finalEnv.getLiquidityMetrics().liquidityIndex << "\n\n";

    std::cout << "[Success] Phase 2 Multi-Agent Simulation executed successfully.\n";
    return 0;
}
