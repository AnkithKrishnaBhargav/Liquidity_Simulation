#include "bindings/lob_c_api.h"
#include "environment/SimulationController.hpp"
#include "agents/RLAgent.hpp"

extern "C" {

void* lob_create_simulation_seeded(
    size_t numMarketMakers,
    size_t numMomentumTraders,
    size_t numLiquidityTraders,
    size_t numNoiseTraders,
    size_t numInstitutionalTraders,
    uint64_t marketDuration,
    double initialPrice,
    uint32_t seed
) {
    auto* ctrl = new lob::SimulationController();
    lob::SimulationConfig config;
    config.numMarketMakers = numMarketMakers;
    config.numMomentumTraders = numMomentumTraders;
    config.numLiquidityTraders = numLiquidityTraders;
    config.numNoiseTraders = numNoiseTraders;
    config.numInstitutionalTraders = numInstitutionalTraders;
    config.marketDuration = marketDuration;
    config.initialPrice = initialPrice;
    config.randomSeed = seed;

    ctrl->initializeSimulation(config);
    ctrl->startSimulation();
    return reinterpret_cast<void*>(ctrl);
}

void* lob_create_simulation(
    size_t numMarketMakers,
    size_t numMomentumTraders,
    size_t numLiquidityTraders,
    size_t numNoiseTraders,
    size_t numInstitutionalTraders,
    uint64_t marketDuration,
    double initialPrice
) {
    return lob_create_simulation_seeded(
        numMarketMakers,
        numMomentumTraders,
        numLiquidityTraders,
        numNoiseTraders,
        numInstitutionalTraders,
        marketDuration,
        initialPrice,
        42
    );
}

void lob_set_seed(void* handle, uint32_t seed) {
    if (!handle) return;
    auto* ctrl = reinterpret_cast<lob::SimulationController*>(handle);
    ctrl->setSeed(seed);
}

void lob_destroy_simulation(void* handle) {
    if (handle) {
        delete reinterpret_cast<lob::SimulationController*>(handle);
    }
}

void lob_reset(void* handle, double initialPrice) {
    if (!handle) return;
    auto* ctrl = reinterpret_cast<lob::SimulationController*>(handle);
    auto config = ctrl->getConfig();
    config.initialPrice = initialPrice;
    ctrl->initializeSimulation(config);
    ctrl->startSimulation();
}

void lob_step(void* handle) {
    if (!handle) return;
    auto* ctrl = reinterpret_cast<lob::SimulationController*>(handle);
    ctrl->step();
}

void lob_agent_action(
    void* handle,
    uint64_t agentId,
    int32_t actionType,
    double priceOffset,
    uint32_t quantity
) {
    if (!handle) return;
    auto* ctrl = reinterpret_cast<lob::SimulationController*>(handle);
    auto* rlAgent = ctrl->getRLAgent(agentId);
    if (rlAgent) {
        rlAgent->executeAction(ctrl->getEnvironment(), actionType, priceOffset, quantity);
    }
}

int32_t lob_get_market_state(void* handle, CMarketState* outState) {
    if (!handle || !outState) return 0;
    auto* ctrl = reinterpret_cast<lob::SimulationController*>(handle);
    const auto& env = ctrl->getEnvironment();
    const auto& liq = env.getLiquidityMetrics();

    outState->midPrice = env.getMarketPrice();
    outState->bidAskSpread = liq.bidAskSpread;
    outState->relativeSpread = liq.relativeSpread;
    outState->top5BidDepth = liq.top5BidDepth;
    outState->top5AskDepth = liq.top5AskDepth;
    outState->orderImbalance = liq.orderImbalance;
    outState->volatilityScore = env.getVolatilityAnalyzer().getVolatilityScore();
    outState->liquidityIndex = liq.liquidityIndex;
    outState->amihudIlliquidity = liq.amihudIlliquidity;
    outState->totalTrades = env.getTradeEngine().getTransactionCount();
    outState->marketVolume = env.getMarketVolume();
    outState->currentTick = env.getCurrentTick();
    outState->isCrashActive = env.getFlashCrashDetector().isCrashActive() ? 1 : 0;
    outState->crashCount = env.getFlashCrashDetector().getCrashCount();
    outState->marketTrend = static_cast<int32_t>(env.getVolatilityAnalyzer().analyzeTrend());

    return 1;
}

int32_t lob_get_agent_state(void* handle, uint64_t agentId, CAgentState* outState) {
    if (!handle || !outState) return 0;
    auto* ctrl = reinterpret_cast<lob::SimulationController*>(handle);
    auto* agent = ctrl->getAgent(agentId);
    if (!agent) return 0;

    double midPrice = ctrl->getEnvironment().getMarketPrice();
    outState->agentId = agent->getAgentID();
    outState->capital = agent->getCapital();
    outState->inventory = agent->getInventory();
    outState->portfolioValue = agent->getPortfolioValue(midPrice);
    outState->pnl = agent->getPnL(midPrice);
    outState->activeOrdersCount = agent->getActiveOrders().size();

    return 1;
}

void lob_inject_shock(void* handle, int32_t shockType, double intensity) {
    if (!handle) return;
    auto* ctrl = reinterpret_cast<lob::SimulationController*>(handle);
    ctrl->getEnvironment().getMarketShock().setShockIntensity(intensity);
    ctrl->injectShock(static_cast<lob::ShockType>(shockType));
}

uint64_t lob_add_rl_agent(void* handle, double initialCapital) {
    if (!handle) return 0;
    auto* ctrl = reinterpret_cast<lob::SimulationController*>(handle);
    return ctrl->addRLAgent(initialCapital);
}

int32_t lob_get_level_depths(
    void* handle,
    uint64_t* outBidVolumes,
    uint64_t* outAskVolumes,
    size_t maxLevels
) {
    if (!handle || !outBidVolumes || !outAskVolumes) return 0;
    auto* ctrl = reinterpret_cast<lob::SimulationController*>(handle);
    const auto& book = ctrl->getEnvironment().getOrderBook();
    auto bids = book.getBidDepth(maxLevels);
    auto asks = book.getAskDepth(maxLevels);

    for (size_t i = 0; i < maxLevels; ++i) {
        outBidVolumes[i] = (i < bids.size()) ? bids[i].volume : 0;
        outAskVolumes[i] = (i < asks.size()) ? asks[i].volume : 0;
    }
    return 1;
}

int32_t lob_submit_order(
    void* handle,
    uint64_t orderId,
    uint64_t agentId,
    int32_t side,
    int32_t orderType,
    int64_t price,
    uint32_t quantity,
    uint32_t* outFilledQty,
    double* outAvgPrice
) {
    if (!handle) return 0;
    auto* ctrl = reinterpret_cast<lob::SimulationController*>(handle);
    auto& env = ctrl->getEnvironment();

    lob::Order order(
        orderId,
        agentId,
        static_cast<lob::Side>(side),
        static_cast<lob::OrderType>(orderType),
        price,
        quantity,
        env.getCurrentTick()
    );

    auto report = env.processOrder(order);
    if (outFilledQty) *outFilledQty = report.totalFilledQty;
    if (outAvgPrice) *outAvgPrice = report.averageExecutionPrice;
    return report.success ? 1 : 0;
}

int32_t lob_cancel_order(
    void* handle,
    uint64_t orderId
) {
    if (!handle) return 0;
    auto* ctrl = reinterpret_cast<lob::SimulationController*>(handle);
    bool ok = ctrl->getEnvironment().getOrderBook().removeOrder(orderId);
    return ok ? 1 : 0;
}

void lob_step_market(void* handle) {
    if (!handle) return;
    auto* ctrl = reinterpret_cast<lob::SimulationController*>(handle);
    ctrl->getEnvironment().simulationTick();
}

int32_t lob_get_recent_trades(
    void* handle,
    CTradeRecord* outTrades,
    size_t maxTrades,
    size_t* outCount
) {
    if (!handle || !outTrades || !outCount) return 0;
    auto* ctrl = reinterpret_cast<lob::SimulationController*>(handle);
    const auto& trades = ctrl->getEnvironment().getRecentTrades();
    size_t n = std::min(maxTrades, trades.size());
    for (size_t i = 0; i < n; ++i) {
        outTrades[i].tradeId = trades[i].tradeId;
        outTrades[i].makerOrderId = trades[i].makerOrderId;
        outTrades[i].takerOrderId = trades[i].takerOrderId;
        outTrades[i].makerAgentId = trades[i].makerAgentId;
        outTrades[i].takerAgentId = trades[i].takerAgentId;
        outTrades[i].takerSide = static_cast<int32_t>(trades[i].takerSide);
        outTrades[i].price = trades[i].price;
        outTrades[i].quantity = trades[i].quantity;
        outTrades[i].timestamp = trades[i].timestamp;
    }
    *outCount = n;
    return 1;
}

}

