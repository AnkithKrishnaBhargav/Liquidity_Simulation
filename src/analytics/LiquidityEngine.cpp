#include "analytics/LiquidityEngine.hpp"
#include <cmath>
#include <algorithm>

namespace lob {

double LiquidityEngine::measureSpread(const OrderBook& book) const noexcept {
    auto spreadOpt = book.getSpread();
    return spreadOpt.has_value() ? static_cast<double>(*spreadOpt) : 999999.0;
}

LiquidityMetrics LiquidityEngine::calculateLiquidity(const OrderBook& book, double priceDelta, uint64_t volumeDelta) {
    LiquidityMetrics m;

    auto bb = book.getBestBid();
    auto ba = book.getBestAsk();
    auto mid = book.getMidPrice();

    if (bb.has_value() && ba.has_value() && mid.has_value() && *mid > 0.0) {
        m.bidAskSpread = static_cast<double>(*ba - *bb);
        m.relativeSpread = m.bidAskSpread / *mid;
    } else {
        m.bidAskSpread = 999999.0;
        m.relativeSpread = 1.0;
    }

    auto bidDepth = book.getBidDepth(5);
    auto askDepth = book.getAskDepth(5);

    for (const auto& l : bidDepth) m.top5BidDepth += l.volume;
    for (const auto& l : askDepth) m.top5AskDepth += l.volume;

    m.orderImbalance = book.getOrderImbalance(5);

    // Amihud illiquidity: |price change| / volume
    if (volumeDelta > 0) {
        m.amihudIlliquidity = std::abs(priceDelta) / static_cast<double>(volumeDelta);
    } else {
        m.amihudIlliquidity = 0.0;
    }

    // Composite Liquidity Index calculation:
    // High index (close to 1.0) means narrow spread, deep book, and balanced supply/demand.
    // Low index (close to 0.0) means wide spread, hollow book (liquidity freeze/crash).
    double depthScore = std::min(1.0, static_cast<double>(m.top5BidDepth + m.top5AskDepth) / 1000.0);
    double spreadScore = 1.0 / (1.0 + (m.bidAskSpread / 100.0)); // tight spread -> near 1.0
    double balanceScore = 1.0 - std::abs(m.orderImbalance);

    m.liquidityIndex = std::clamp(0.5 * spreadScore + 0.3 * depthScore + 0.2 * balanceScore, 0.0, 1.0);

    currentMetrics_ = m;
    return m;
}

} // namespace lob
