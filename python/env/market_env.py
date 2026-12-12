import ctypes
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional, Tuple, Dict, Any

from .c_bindings import load_lob_library, CMarketState, CAgentState

class MarketEnv(gym.Env):
    """
    Gymnasium environment wrapper interfacing with the high-performance C++ Limit Order Book engine.
    Simulates heterogeneous agents, continuous double auction matching, and liquidity crisis dynamics.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        num_market_makers: int = 5,
        num_momentum_traders: int = 20,
        num_liquidity_traders: int = 15,
        num_noise_traders: int = 100,
        num_institutional_traders: int = 2,
        market_duration: int = 500,
        initial_price: float = 10000.0,
        initial_capital: float = 1000000.0,
        inventory_penalty_gamma: float = 0.0001,
        default_order_qty: int = 10
    ):
        super().__init__()
        self.num_market_makers = num_market_makers
        self.num_momentum_traders = num_momentum_traders
        self.num_liquidity_traders = num_liquidity_traders
        self.num_noise_traders = num_noise_traders
        self.num_institutional_traders = num_institutional_traders
        self.market_duration = market_duration
        self.initial_price = initial_price
        self.initial_capital = initial_capital
        self.inventory_penalty_gamma = inventory_penalty_gamma
        self.default_order_qty = default_order_qty

        # Load C shared library
        self.lib = load_lob_library()
        self.sim_handle = None
        self.rl_agent_id = None

        self._market_state_buf = CMarketState()
        self._agent_state_buf = CAgentState()
        self._prev_portfolio_val = initial_capital
        self._current_seed = 42

        # Action Space: Discrete(6)
        # 0: HOLD
        # 1: BUY_MARKET
        # 2: SELL_MARKET
        # 3: LIMIT_BUY (tight at best bid)
        # 4: LIMIT_SELL (tight at best ask)
        # 5: CANCEL_ALL
        self.action_space = spaces.Discrete(6)

        # Observation Space: Box(12,)
        # [mid_price_norm, spread_norm, relative_spread, bid_depth_norm, ask_depth_norm,
        #  order_imbalance, volatility_score, liquidity_index, market_trend,
        #  inventory_norm, pnl_norm, crash_active]
        low = np.array([-np.inf] * 12, dtype=np.float32)
        high = np.array([np.inf] * 12, dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self._init_simulation()

    def _init_simulation(self, seed: Optional[int] = None):
        if self.sim_handle is not None:
            self.lib.lob_destroy_simulation(self.sim_handle)

        if seed is not None:
            self._current_seed = int(seed)

        self.sim_handle = self.lib.lob_create_simulation_seeded(
            self.num_market_makers,
            self.num_momentum_traders,
            self.num_liquidity_traders,
            self.num_noise_traders,
            self.num_institutional_traders,
            self.market_duration,
            self.initial_price,
            int(self._current_seed)
        )
        self.rl_agent_id = self.lib.lob_add_rl_agent(self.sim_handle, self.initial_capital)
        self._prev_portfolio_val = self.initial_capital
        self._prev_total_volume = 0

    def _get_observation(self) -> np.ndarray:
        self.lib.lob_get_market_state(self.sim_handle, self._market_state_buf)
        self.lib.lob_get_agent_state(self.sim_handle, self.rl_agent_id, self._agent_state_buf)

        ms = self._market_state_buf
        as_ = self._agent_state_buf

        mid_price_norm = float(ms.midPrice / self.initial_price)
        spread_norm = float(np.clip(ms.bidAskSpread / 100.0, 0.0, 50.0))
        relative_spread = float(np.clip(ms.relativeSpread, 0.0, 1.0))
        bid_depth_norm = float(np.log1p(ms.top5BidDepth) / 10.0)
        ask_depth_norm = float(np.log1p(ms.top5AskDepth) / 10.0)
        order_imbalance = float(np.clip(ms.orderImbalance, -1.0, 1.0))
        volatility_score = float(np.clip(ms.volatilityScore, 0.0, 50.0))
        liquidity_index = float(np.clip(ms.liquidityIndex, 0.0, 1.0))

        # market trend: 0: BEARISH (-1), 1: NEUTRAL (0), 2: BULLISH (1)
        trend_val = float(ms.marketTrend - 1)

        inventory_norm = float(np.clip(as_.inventory / 100.0, -10.0, 10.0))
        pnl_norm = float(np.clip(as_.pnl / 10000.0, -10.0, 10.0))
        crash_active = 1.0 if ms.isCrashActive else 0.0

        obs = np.array([
            mid_price_norm,
            spread_norm,
            relative_spread,
            bid_depth_norm,
            ask_depth_norm,
            order_imbalance,
            volatility_score,
            liquidity_index,
            trend_val,
            inventory_norm,
            pnl_norm,
            crash_active
        ], dtype=np.float32)

        return obs

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._current_seed = int(seed)
        elif hasattr(self, "np_random"):
            self._current_seed = int(self.np_random.integers(0, 2**31 - 1))
        self._init_simulation(seed=self._current_seed)
        obs = self._get_observation()
        info = {
            "tick": self._market_state_buf.currentTick,
            "mid_price": self._market_state_buf.midPrice,
            "spread": self._market_state_buf.bidAskSpread,
            "liquidity_index": self._market_state_buf.liquidityIndex,
            "is_crash_active": bool(self._market_state_buf.isCrashActive),
            "portfolio_value": self._agent_state_buf.portfolioValue,
            "inventory": self._agent_state_buf.inventory,
            "pnl": self._agent_state_buf.pnl
        }
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        # Map discrete action to C-ABI execution
        # Action offsets: 0 for market; -5 ticks for limit buy; +5 ticks for limit sell
        price_offset = 0.0
        if action == 3: # LIMIT_BUY
            price_offset = -5.0
        elif action == 4: # LIMIT_SELL
            price_offset = 5.0

        self.lib.lob_agent_action(
            self.sim_handle,
            self.rl_agent_id,
            int(action),
            float(price_offset),
            int(self.default_order_qty)
        )

        # Advance C++ simulation tick
        self.lib.lob_step(self.sim_handle)

        obs = self._get_observation()
        ms = self._market_state_buf
        as_ = self._agent_state_buf

        delta_pnl = as_.portfolioValue - self._prev_portfolio_val
        self._prev_portfolio_val = as_.portfolioValue

        inventory_penalty = self.inventory_penalty_gamma * (as_.inventory ** 2)
        crash_penalty = 50.0 if ms.isCrashActive else 0.0

        reward = float(delta_pnl - inventory_penalty - crash_penalty)

        terminated = bool(ms.currentTick >= self.market_duration)
        truncated = False

        step_volume = max(0, int(ms.marketVolume - self._prev_total_volume))
        self._prev_total_volume = int(ms.marketVolume)

        info = {
            "tick": ms.currentTick,
            "mid_price": ms.midPrice,
            "spread": ms.bidAskSpread,
            "liquidity_index": ms.liquidityIndex,
            "is_crash_active": bool(ms.isCrashActive),
            "portfolio_value": as_.portfolioValue,
            "inventory": as_.inventory,
            "pnl": as_.pnl,
            "market_volume": int(ms.marketVolume),
            "step_volume": step_volume,
            "total_trades": int(ms.totalTrades)
        }

        return obs, reward, terminated, truncated, info

    def inject_shock(self, shock_type: int, intensity: float = 1.0):
        """
        Injects a crisis shock into the simulation.
        shock_type: 0: SELL_SHOCK, 1: LIQUIDITY_FREEZE, 2: VOLATILITY_SPIKE, 3: MARKET_PANIC
        """
        self.lib.lob_inject_shock(self.sim_handle, int(shock_type), float(intensity))

    def get_level_depths(self, max_levels: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Retrieves real executable volume at each price level (L1 to L5) from the C++ LOB engine.
        Returns:
            Tuple of (bid_volumes_array, ask_volumes_array)
        """
        bid_buf = (ctypes.c_uint64 * max_levels)()
        ask_buf = (ctypes.c_uint64 * max_levels)()
        self.lib.lob_get_level_depths(self.sim_handle, bid_buf, ask_buf, max_levels)
        return np.array(list(bid_buf), dtype=float), np.array(list(ask_buf), dtype=float)

    def close(self):
        if self.sim_handle is not None:
            self.lib.lob_destroy_simulation(self.sim_handle)
            self.sim_handle = None

    def __del__(self):
        self.close()
