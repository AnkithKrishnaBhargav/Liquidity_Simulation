cmake_minimum_required(VERSION 3.20)
project(LiquidityCrisesSimulation VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Optimization flags for high-performance trading engine
if(MSVC)
    add_compile_options(/W4 /O2 /permissive-)
else()
    add_compile_options(-Wall -Wextra -O3)
endif()

include_directories(include)

# Core Limit Order Book & Market Simulation static library
add_library(lob_core STATIC
    src/core/OrderBook.cpp
    src/core/TradeEngine.cpp
    src/analytics/LiquidityEngine.cpp
    src/analytics/VolatilityAnalyzer.cpp
    src/analytics/FlashCrashDetector.cpp
    src/analytics/MarketShock.cpp
    src/analytics/MetricsCalculator.cpp
    src/analytics/AnalyticsEngine.cpp
    src/analytics/ReportGenerator.cpp
    src/environment/MarketEnvironment.cpp
    src/environment/SimulationController.cpp
    src/environment/ScenarioManager.cpp
    src/agents/TradingAgent.cpp
    src/agents/MarketMaker.cpp
    src/agents/MomentumTrader.cpp
    src/agents/LiquidityTrader.cpp
    src/agents/NoiseTrader.cpp
    src/agents/InstitutionalTrader.cpp
    src/agents/RLAgent.cpp
)

target_include_directories(lob_core PUBLIC include)

# High-performance C-ABI shared library for Python / Gymnasium integration
add_library(lob_shared SHARED
    src/bindings/lob_c_api.cpp
)
target_link_libraries(lob_shared PRIVATE lob_core)
target_include_directories(lob_shared PUBLIC include)
set_target_properties(lob_shared PROPERTIES OUTPUT_NAME "lob_sim_core")

if(MINGW)
    target_link_options(lob_shared PRIVATE -static -static-libgcc -static-libstdc++)
endif()

# Main simulation demo executable
add_executable(lob_sim src/main.cpp)
target_link_libraries(lob_sim PRIVATE lob_core)

# Phase 1 Test and Benchmark suite
add_executable(test_order_book tests/test_order_book.cpp)
target_link_libraries(test_order_book PRIVATE lob_core)

# Phase 2 Multi-Agent and Fragility Test suite
add_executable(test_phase2 tests/test_phase2.cpp)
target_link_libraries(test_phase2 PRIVATE lob_core)

# Phase 5 Scenario Manager & Stress Testing suite
add_executable(test_scenarios tests/test_scenarios.cpp)
target_link_libraries(test_scenarios PRIVATE lob_core)

# Phase 6 Analytics and Reporting Engine suite
add_executable(test_analytics tests/test_analytics.cpp)
target_link_libraries(test_analytics PRIVATE lob_core)

enable_testing()
add_test(NAME OrderBookTests COMMAND test_order_book)
add_test(NAME Phase2Tests COMMAND test_phase2)
add_test(NAME ScenarioTests COMMAND test_scenarios)
add_test(NAME AnalyticsTests COMMAND test_analytics)
