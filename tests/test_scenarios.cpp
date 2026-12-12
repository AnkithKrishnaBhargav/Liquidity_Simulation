#include "environment/ScenarioManager.hpp"
#include "environment/SimulationController.hpp"
#include <iostream>
#include <cassert>
#include <iomanip>

using namespace lob;

void testScenarioTransitionsAndConfig() {
    std::cout << "[TEST] Running testScenarioTransitionsAndConfig..." << std::endl;
    ScenarioManager manager;

    assert(manager.getCurrentConfig().type == ScenarioType::BASELINE);

    manager.switchScenario(ScenarioType::SELL_SHOCK);
    assert(manager.getCurrentConfig().type == ScenarioType::SELL_SHOCK);

    manager.switchScenario(ScenarioType::MARKET_PANIC);
    assert(manager.getCurrentConfig().type == ScenarioType::MARKET_PANIC);

    std::cout << "  -> Current scenario: " << manager.getCurrentConfig().name << std::endl;
    std::cout << "[PASSED] testScenarioTransitionsAndConfig\n" << std::endl;
}

void testAllScenarioExecutions() {
    std::cout << "[TEST] Running testAllScenarioExecutions (Baseline, Sell Shock, Freeze, Vol Spike, Panic)..." << std::endl;
    ScenarioManager manager;
    SimulationController controller;

    std::vector<ScenarioType> scenarios = {
        ScenarioType::BASELINE,
        ScenarioType::SELL_SHOCK,
        ScenarioType::LIQUIDITY_FREEZE,
        ScenarioType::VOLATILITY_SPIKE,
        ScenarioType::MARKET_PANIC
    };

    std::cout << std::setw(32) << "Scenario"
              << std::setw(12) << "MaxDrawdown"
              << std::setw(12) << "AvgSpread"
              << std::setw(12) << "MinLiqIdx"
              << std::setw(10) << "Trades"
              << std::setw(10) << "Crashes" << "\n";
    std::cout << std::string(88, '-') << "\n";

    for (auto st : scenarios) {
        manager.switchScenario(st);
        auto res = manager.runScenario(controller);

        assert(res.stepRecords.size() == 100);
        assert(res.totalVolume > 0);
        assert(res.totalTrades > 0);

        std::cout << std::setw(32) << res.scenarioName
                  << std::setw(11) << std::fixed << std::setprecision(2) << (res.maxDrawdownPercent * 100.0) << "%"
                  << std::setw(10) << "$" << std::setprecision(2) << (res.avgSpread / 100.0)
                  << std::setw(12) << std::setprecision(3) << res.minLiquidityIndex
                  << std::setw(10) << res.totalTrades
                  << std::setw(10) << res.flashCrashCount << "\n";
    }

    assert(manager.getHistory().size() == 5);
    std::cout << std::string(88, '-') << "\n";
    std::cout << "[PASSED] testAllScenarioExecutions\n" << std::endl;
}

int main() {
    std::cout << "=================================================================\n";
    std::cout << "           PHASE 5: SCENARIO MANAGER & STRESS TESTING            \n";
    std::cout << "=================================================================\n";

    testScenarioTransitionsAndConfig();
    testAllScenarioExecutions();

    std::cout << ">>> ALL PHASE 5 C++ SCENARIO TESTS PASSED SUCCESSFULLY! <<<\n";
    return 0;
}
