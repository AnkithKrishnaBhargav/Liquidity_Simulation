#include "core/Order.hpp"
#include "core/OrderBook.hpp"
#include "core/TradeEngine.hpp"
#include <iostream>
#include <cassert>
#include <chrono>
#include <random>

using namespace lob;

void testBasicOrderInsertionAndBestQuotes() {
    std::cout << "[TEST] Running testBasicOrderInsertionAndBestQuotes..." << std::endl;
    OrderBook book;

    // Insert bids
    book.addOrder(Order(1, 101, Side::BUY, OrderType::LIMIT, 10000, 10, 1));
    book.addOrder(Order(2, 102, Side::BUY, OrderType::LIMIT, 10050, 20, 2));
    book.addOrder(Order(3, 103, Side::BUY, OrderType::LIMIT, 9950, 15, 3));

    // Insert asks
    book.addOrder(Order(4, 104, Side::SELL, OrderType::LIMIT, 10100, 25, 4));
    book.addOrder(Order(5, 105, Side::SELL, OrderType::LIMIT, 10150, 30, 5));

    assert(book.getBestBid().value() == 10050);
    assert(book.getBestAsk().value() == 10100);
    assert(book.getSpread().value() == 50);
    assert(book.getMidPrice().value() == 10075.0);
    assert(book.getTotalBidVolume() == 45);
    assert(book.getTotalAskVolume() == 55);

    std::cout << "  -> Best Bid: " << *book.getBestBid() 
              << ", Best Ask: " << *book.getBestAsk() 
              << ", Spread: " << *book.getSpread() 
              << ", Mid: " << *book.getMidPrice() << std::endl;
    std::cout << "[PASSED] testBasicOrderInsertionAndBestQuotes" << std::endl;
}

void testOrderCancellation() {
    std::cout << "[TEST] Running testOrderCancellation..." << std::endl;
    OrderBook book;

    book.addOrder(Order(1, 101, Side::BUY, OrderType::LIMIT, 10000, 10, 1));
    book.addOrder(Order(2, 102, Side::BUY, OrderType::LIMIT, 10050, 20, 2));

    assert(book.getBestBid().value() == 10050);
    assert(book.totalOrders() == 2);

    // Cancel top order
    bool cancelled = book.removeOrder(2);
    assert(cancelled);
    assert(book.totalOrders() == 1);
    assert(book.getBestBid().value() == 10000);

    // Try cancelling non-existent order
    bool nonExistent = book.removeOrder(999);
    assert(!nonExistent);

    std::cout << "[PASSED] testOrderCancellation" << std::endl;
}

void testPriceTimePriorityMatching() {
    std::cout << "[TEST] Running testPriceTimePriorityMatching..." << std::endl;
    OrderBook book;
    TradeEngine engine;

    // Resting sell orders at price 10100: Order 1 placed at t=1, Order 2 placed at t=2
    engine.processOrder(book, Order(1, 101, Side::SELL, OrderType::LIMIT, 10100, 10, 1), 1);
    engine.processOrder(book, Order(2, 102, Side::SELL, OrderType::LIMIT, 10100, 15, 2), 2);

    // Incoming buy market order for 15 units at t=3
    auto report = engine.processOrder(book, Order(3, 201, Side::BUY, OrderType::MARKET, 0, 15, 3), 3);

    assert(report.totalFilledQty == 15);
    assert(report.trades.size() == 2);

    // First trade should execute against Order 1 (10 units) due to FIFO time priority
    assert(report.trades[0].makerOrderId == 1);
    assert(report.trades[0].quantity == 10);
    assert(report.trades[0].price == 10100);

    // Second trade should execute against Order 2 (5 units)
    assert(report.trades[1].makerOrderId == 2);
    assert(report.trades[1].quantity == 5);
    assert(report.trades[1].price == 10100);

    // Order 2 should remain with 10 units
    assert(book.hasOrder(2));
    assert(book.getOrder(2)->remainingQty == 10);
    assert(!book.hasOrder(1));

    std::cout << "[PASSED] testPriceTimePriorityMatching" << std::endl;
}

void testMultiLevelSweepAndSlippage() {
    std::cout << "[TEST] Running testMultiLevelSweepAndSlippage..." << std::endl;
    OrderBook book;
    TradeEngine engine;

    // Level 1: 10 units @ 100
    engine.processOrder(book, Order(1, 101, Side::SELL, OrderType::LIMIT, 100, 10, 1), 1);
    // Level 2: 20 units @ 105
    engine.processOrder(book, Order(2, 102, Side::SELL, OrderType::LIMIT, 105, 20, 2), 2);
    // Level 3: 30 units @ 110
    engine.processOrder(book, Order(3, 103, Side::SELL, OrderType::LIMIT, 110, 30, 3), 3);

    // Aggressive buy order sweeps 25 units
    auto report = engine.processOrder(book, Order(4, 201, Side::BUY, OrderType::MARKET, 0, 25, 4), 4);

    assert(report.totalFilledQty == 25);
    assert(report.trades.size() == 2);

    // 10 units @ 100, 15 units @ 105
    // Avg price = (10*100 + 15*105) / 25 = (1000 + 1575) / 25 = 2575 / 25 = 103.0
    assert(report.averageExecutionPrice == 103.0);
    // Slippage: Level 1 has 0 slippage, Level 2 has +5 slippage
    // Avg slippage = (10*0 + 15*5) / 25 = 75 / 25 = 3.0
    assert(report.slippage == 3.0);

    std::cout << "  -> Avg Price: " << report.averageExecutionPrice 
              << ", Avg Slippage: " << report.slippage << std::endl;
    std::cout << "[PASSED] testMultiLevelSweepAndSlippage" << std::endl;
}

void testOrderBookDepthAndImbalance() {
    std::cout << "[TEST] Running testOrderBookDepthAndImbalance..." << std::endl;
    OrderBook book;

    // Add bids
    book.addOrder(Order(1, 1, Side::BUY, OrderType::LIMIT, 100, 50, 1));
    book.addOrder(Order(2, 2, Side::BUY, OrderType::LIMIT, 99, 30, 2));

    // Add asks
    book.addOrder(Order(3, 3, Side::SELL, OrderType::LIMIT, 101, 20, 3));

    // Total Bid Vol = 80, Total Ask Vol = 20
    // Imbalance = (80 - 20) / (80 + 20) = 60 / 100 = 0.60
    double obi = book.getOrderImbalance(5);
    assert(std::abs(obi - 0.60) < 1e-6);

    auto bidDepth = book.getBidDepth(2);
    assert(bidDepth.size() == 2);
    assert(bidDepth[0].price == 100 && bidDepth[0].volume == 50);
    assert(bidDepth[1].price == 99 && bidDepth[1].volume == 30);

    std::cout << "  -> OBI: " << obi << ", Bid Depth Levels: " << bidDepth.size() << std::endl;
    std::cout << "[PASSED] testOrderBookDepthAndImbalance" << std::endl;
}

void runPerformanceBenchmark(size_t numOrders = 200000) {
    std::cout << "\n[BENCHMARK] Running High-Speed Throughput Benchmark with " 
              << numOrders << " order events..." << std::endl;
    OrderBook book;
    TradeEngine engine;

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> sideDist(0, 1);
    std::uniform_int_distribution<Price> priceDist(9800, 10200);
    std::uniform_int_distribution<Quantity> qtyDist(1, 100);
    std::uniform_int_distribution<int> actionDist(0, 9); // 0-7 limit, 8 market, 9 cancel

    std::vector<OrderId> activeOrderIds;
    activeOrderIds.reserve(numOrders);

    auto startTime = std::chrono::high_resolution_clock::now();

    for (size_t i = 1; i <= numOrders; ++i) {
        int act = actionDist(rng);
        if (act == 9 && !activeOrderIds.empty()) {
            // Cancel random order
            size_t idx = rng() % activeOrderIds.size();
            OrderId toCancel = activeOrderIds[idx];
            engine.cancelOrder(book, toCancel);
        } else if (act == 8) {
            // Market order
            Side s = sideDist(rng) == 0 ? Side::BUY : Side::SELL;
            Quantity q = qtyDist(rng);
            engine.processOrder(book, Order(i, 100, s, OrderType::MARKET, 0, q, i), i);
        } else {
            // Limit order
            Side s = sideDist(rng) == 0 ? Side::BUY : Side::SELL;
            Price p = priceDist(rng);
            Quantity q = qtyDist(rng);
            auto rep = engine.processOrder(book, Order(i, 100, s, OrderType::LIMIT, p, q, i), i);
            if (rep.restingOrderPlaced) {
                activeOrderIds.push_back(i);
            }
        }
    }

    auto endTime = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = endTime - startTime;

    double opsPerSec = static_cast<double>(numOrders) / elapsed.count();
    std::cout << "  -> Processed " << numOrders << " order events in " 
              << elapsed.count() << " seconds." << std::endl;
    std::cout << "  -> Throughput: " << static_cast<uint64_t>(opsPerSec) 
              << " order operations / second" << std::endl;
    std::cout << "  -> Total matched trades: " << engine.getTransactionCount() << std::endl;
    std::cout << "  -> Total volume executed: " << engine.getTotalVolumeTraded() << std::endl;
    std::cout << "  -> Book active orders remaining: " << book.totalOrders() << std::endl;
    std::cout << "[PASSED] Benchmark completed successfully.\n" << std::endl;
}

int main() {
    std::cout << "=====================================================" << std::endl;
    std::cout << "   PHASE 1: LIMIT ORDER BOOK & MATCHING ENGINE TESTS  " << std::endl;
    std::cout << "=====================================================" << std::endl;

    testBasicOrderInsertionAndBestQuotes();
    testOrderCancellation();
    testPriceTimePriorityMatching();
    testMultiLevelSweepAndSlippage();
    testOrderBookDepthAndImbalance();

    runPerformanceBenchmark(250000);

    std::cout << ">>> ALL PHASE 1 TESTS PASSED SUCCESSFULLY! <<<" << std::endl;
    return 0;
}
