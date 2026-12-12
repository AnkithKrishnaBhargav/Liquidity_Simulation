import os
import sys
import ctypes
from ctypes import c_double, c_uint64, c_int64, c_int32, c_uint32, c_size_t, c_void_p, POINTER, Structure

class CMarketState(Structure):
    _fields_ = [
        ("midPrice", c_double),
        ("bidAskSpread", c_double),
        ("relativeSpread", c_double),
        ("top5BidDepth", c_uint64),
        ("top5AskDepth", c_uint64),
        ("orderImbalance", c_double),
        ("volatilityScore", c_double),
        ("liquidityIndex", c_double),
        ("amihudIlliquidity", c_double),
        ("totalTrades", c_uint64),
        ("marketVolume", c_uint64),
        ("currentTick", c_uint64),
        ("isCrashActive", c_int32),
        ("crashCount", c_uint64),
        ("marketTrend", c_int32)
    ]

class CAgentState(Structure):
    _fields_ = [
        ("agentId", c_uint64),
        ("capital", c_double),
        ("inventory", c_int64),
        ("portfolioValue", c_double),
        ("pnl", c_double),
        ("activeOrdersCount", c_uint64)
    ]

class CTradeRecord(Structure):
    _fields_ = [
        ("tradeId", c_uint64),
        ("makerOrderId", c_uint64),
        ("takerOrderId", c_uint64),
        ("makerAgentId", c_uint64),
        ("takerAgentId", c_uint64),
        ("takerSide", c_int32),
        ("price", c_int64),
        ("quantity", c_uint32),
        ("timestamp", c_uint64)
    ]

def load_lob_library():
    """
    Locates and loads the compiled liblob_sim_core shared library.
    """
    possible_paths = [
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "build", "liblob_sim_core.dll")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "build", "liblob_sim_core.so")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "build", "liblob_sim_core.dylib")),
        os.path.abspath(os.path.join(os.getcwd(), "build", "liblob_sim_core.dll")),
    ]

    lib_path = None
    for p in possible_paths:
        if os.path.exists(p):
            lib_path = p
            break

    if lib_path is None:
        raise FileNotFoundError(f"Could not locate liblob_sim_core shared library in paths: {possible_paths}")

    lib = ctypes.CDLL(lib_path)

    # Function signatures
    lib.lob_create_simulation.argtypes = [
        c_size_t, c_size_t, c_size_t, c_size_t, c_size_t, c_uint64, c_double
    ]
    lib.lob_create_simulation.restype = c_void_p

    lib.lob_create_simulation_seeded.argtypes = [
        c_size_t, c_size_t, c_size_t, c_size_t, c_size_t, c_uint64, c_double, c_uint32
    ]
    lib.lob_create_simulation_seeded.restype = c_void_p

    lib.lob_set_seed.argtypes = [c_void_p, c_uint32]
    lib.lob_set_seed.restype = None

    lib.lob_destroy_simulation.argtypes = [c_void_p]
    lib.lob_destroy_simulation.restype = None

    lib.lob_reset.argtypes = [c_void_p, c_double]
    lib.lob_reset.restype = None

    lib.lob_step.argtypes = [c_void_p]
    lib.lob_step.restype = None

    lib.lob_agent_action.argtypes = [c_void_p, c_uint64, c_int32, c_double, c_uint32]
    lib.lob_agent_action.restype = None

    lib.lob_get_market_state.argtypes = [c_void_p, POINTER(CMarketState)]
    lib.lob_get_market_state.restype = c_int32

    lib.lob_get_agent_state.argtypes = [c_void_p, c_uint64, POINTER(CAgentState)]
    lib.lob_get_agent_state.restype = c_int32

    lib.lob_inject_shock.argtypes = [c_void_p, c_int32, c_double]
    lib.lob_inject_shock.restype = None

    lib.lob_add_rl_agent.argtypes = [c_void_p, c_double]
    lib.lob_add_rl_agent.restype = c_uint64

    lib.lob_get_level_depths.argtypes = [c_void_p, POINTER(c_uint64), POINTER(c_uint64), c_size_t]
    lib.lob_get_level_depths.restype = c_int32

    # Direct order submission, cancellation, step, and trade reporting
    lib.lob_submit_order.argtypes = [
        c_void_p, c_uint64, c_uint64, c_int32, c_int32, c_int64, c_uint32,
        POINTER(c_uint32), POINTER(c_double)
    ]
    lib.lob_submit_order.restype = c_int32

    lib.lob_cancel_order.argtypes = [c_void_p, c_uint64]
    lib.lob_cancel_order.restype = c_int32

    lib.lob_step_market.argtypes = [c_void_p]
    lib.lob_step_market.restype = None

    lib.lob_get_recent_trades.argtypes = [
        c_void_p, POINTER(CTradeRecord), c_size_t, POINTER(c_size_t)
    ]
    lib.lob_get_recent_trades.restype = c_int32

    return lib

