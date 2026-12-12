#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
#define LOB_EXPORT __declspec(dllexport)
#else
#define LOB_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Representation of market state for Python / Gymnasium
typedef struct {
    double midPrice;
    double bidAskSpread;
    double relativeSpread;
    uint64_t top5BidDepth;
    uint64_t top5AskDepth;
    double orderImbalance;
    double volatilityScore;
    double liquidityIndex;
    double amihudIlliquidity;
    uint64_t totalTrades;
    uint64_t marketVolume;
    uint64_t currentTick;
    int32_t isCrashActive;
    uint64_t crashCount;
    int32_t marketTrend; // 0: BEARISH, 1: NEUTRAL, 2: BULLISH
} CMarketState;

// Representation of individual agent state for RL agent
typedef struct {
    uint64_t agentId;
    double capital;
    int64_t inventory;
    double portfolioValue;
    double pnl;
    uint64_t activeOrdersCount;
} CAgentState;

LOB_EXPORT void* lob_create_simulation(
    size_t numMarketMakers,
    size_t numMomentumTraders,
    size_t numLiquidityTraders,
    size_t numNoiseTraders,
    size_t numInstitutionalTraders,
    uint64_t marketDuration,
    double initialPrice
);

LOB_EXPORT void* lob_create_simulation_seeded(
    size_t numMarketMakers,
    size_t numMomentumTraders,
    size_t numLiquidityTraders,
    size_t numNoiseTraders,
    size_t numInstitutionalTraders,
    uint64_t marketDuration,
    double initialPrice,
    uint32_t seed
);

LOB_EXPORT void lob_set_seed(void* handle, uint32_t seed);

LOB_EXPORT void lob_destroy_simulation(void* handle);

LOB_EXPORT void lob_reset(void* handle, double initialPrice);

LOB_EXPORT void lob_step(void* handle);

// RL Agent interaction
// action: 0: HOLD, 1: BUY_MARKET, 2: SELL_MARKET, 3: LIMIT_BUY, 4: LIMIT_SELL, 5: CANCEL_ALL
LOB_EXPORT void lob_agent_action(
    void* handle,
    uint64_t agentId,
    int32_t actionType,
    double priceOffset,
    uint32_t quantity
);

LOB_EXPORT int32_t lob_get_market_state(void* handle, CMarketState* outState);

LOB_EXPORT int32_t lob_get_agent_state(void* handle, uint64_t agentId, CAgentState* outState);

LOB_EXPORT void lob_inject_shock(void* handle, int32_t shockType, double intensity);

LOB_EXPORT uint64_t lob_add_rl_agent(void* handle, double initialCapital);

LOB_EXPORT int32_t lob_get_level_depths(
    void* handle,
    uint64_t* outBidVolumes,
    uint64_t* outAskVolumes,
    size_t maxLevels
);

// High-Throughput Direct Order Submission & Distributed Coordination API
typedef struct {
    uint64_t tradeId;
    uint64_t makerOrderId;
    uint64_t takerOrderId;
    uint64_t makerAgentId;
    uint64_t takerAgentId;
    int32_t takerSide;
    int64_t price;
    uint32_t quantity;
    uint64_t timestamp;
} CTradeRecord;

LOB_EXPORT int32_t lob_submit_order(
    void* handle,
    uint64_t orderId,
    uint64_t agentId,
    int32_t side,
    int32_t orderType,
    int64_t price,
    uint32_t quantity,
    uint32_t* outFilledQty,
    double* outAvgPrice
);

LOB_EXPORT int32_t lob_cancel_order(
    void* handle,
    uint64_t orderId
);

LOB_EXPORT void lob_step_market(void* handle);

LOB_EXPORT int32_t lob_get_recent_trades(
    void* handle,
    CTradeRecord* outTrades,
    size_t maxTrades,
    size_t* outCount
);

#ifdef __cplusplus
}
#endif

