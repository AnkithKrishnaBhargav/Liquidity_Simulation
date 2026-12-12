#pragma once

#include "Order.hpp"
#include <string>

namespace lob {

using TradeId = uint64_t;

struct Trade {
    TradeId tradeId{0};
    OrderId makerOrderId{0};
    OrderId takerOrderId{0};
    AgentId makerAgentId{0};
    AgentId takerAgentId{0};
    Side takerSide{Side::BUY};
    Price price{0};             // Executed price (matches maker's resting price)
    Quantity quantity{0};       // Executed volume
    Timestamp timestamp{0};     // Execution time
    double slippage{0.0};       // Price slippage relative to top of book (for taker)

    Trade() = default;

    Trade(TradeId id_, OrderId makerOid, OrderId takerOid,
          AgentId makerAid, AgentId takerAid, Side tSide,
          Price pr, Quantity qty, Timestamp ts, double slip = 0.0)
        : tradeId(id_), makerOrderId(makerOid), takerOrderId(takerOid),
          makerAgentId(makerAid), takerAgentId(takerAid), takerSide(tSide),
          price(pr), quantity(qty), timestamp(ts), slippage(slip) {}
};

} // namespace lob
