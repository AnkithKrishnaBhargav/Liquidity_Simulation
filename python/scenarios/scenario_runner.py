import os
import sys
import json
import time
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from python.env import MarketEnv
from python.rl import PPOAgent

class ScenarioRunner:
    """
    Automated batch runner and parameter sweep engine for market crisis experimentation.
    """
    SCENARIO_MAP = {
        "BASELINE": -1,
        "SELL_SHOCK": 0,
        "LIQUIDITY_FREEZE": 1,
        "VOLATILITY_SPIKE": 2,
        "MARKET_PANIC": 3
    }

    def __init__(
        self,
        model_path: Optional[str] = "data/results/ppo_market_maker.pt",
        output_dir: str = "data/results"
    ):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        self.agent = None
        if model_path and os.path.exists(model_path):
            self.agent = PPOAgent(state_dim=12, action_dim=6, hidden_dim=64)
            self.agent.load(model_path)

    def run_single_experiment(
        self,
        scenario_name: str,
        shock_tick: int = 40,
        shock_intensity: float = 1.5,
        num_market_makers: int = 5,
        market_duration: int = 100,
        use_rl_agent: bool = True
    ) -> Dict[str, Any]:
        """
        Executes a single market crisis simulation scenario with the RL agent or baseline.
        """
        env = MarketEnv(
            num_market_makers=num_market_makers,
            num_momentum_traders=20,
            num_liquidity_traders=15,
            num_noise_traders=100,
            num_institutional_traders=2,
            market_duration=market_duration
        )

        obs, info = env.reset()
        shock_type = self.SCENARIO_MAP.get(scenario_name, -1)

        history = []
        peak_price = info["mid_price"]
        min_price = info["mid_price"]
        max_drawdown = 0.0

        for tick in range(1, market_duration + 1):
            if tick == shock_tick and shock_type >= 0:
                env.inject_shock(shock_type=shock_type, intensity=shock_intensity)

            if use_rl_agent and self.agent is not None:
                action, _, _ = self.agent.act(obs)
            else:
                action = 0 # Naive HOLD

            obs, reward, terminated, truncated, step_info = env.step(action)

            current_price = step_info["mid_price"]
            if current_price > peak_price:
                peak_price = current_price
            if current_price < min_price:
                min_price = current_price

            drawdown = (peak_price - current_price) / peak_price if peak_price > 0 else 0.0
            if drawdown > max_drawdown:
                max_drawdown = drawdown

            step_record = {
                "scenario": scenario_name,
                "tick": tick,
                "price": float(current_price / 100.0),
                "spread": float(step_info["spread"] / 100.0),
                "liquidity_index": float(step_info["liquidity_index"]),
                "inventory": int(step_info["inventory"]),
                "pnl": float(step_info["pnl"]),
                "is_crash": bool(step_info["is_crash_active"]),
                "action": int(action),
                "volume": int(step_info.get("step_volume", 0)),
                "total_trades": int(step_info.get("total_trades", 0))
            }
            history.append(step_record)

            if terminated or truncated:
                break

        env.close()

        spreads = [h["spread"] for h in history]
        liq_indices = [h["liquidity_index"] for h in history]
        crash_count = sum(1 for h in history if h["is_crash"])

        summary = {
            "scenario": scenario_name,
            "use_rl_agent": use_rl_agent,
            "shock_intensity": shock_intensity,
            "num_market_makers": num_market_makers,
            "initial_price": float(history[0]["price"]),
            "final_price": float(history[-1]["price"]),
            "min_price": float(min_price / 100.0),
            "max_drawdown_percent": float(max_drawdown * 100.0),
            "avg_spread": float(np.mean(spreads)),
            "max_spread": float(np.max(spreads)),
            "min_liquidity_index": float(np.min(liq_indices)),
            "avg_liquidity_index": float(np.mean(liq_indices)),
            "crash_ticks": crash_count,
            "agent_final_pnl": float(history[-1]["pnl"]),
            "total_volume": int(sum(h.get("volume", 0) for h in history)),
            "total_trades": int(history[-1].get("total_trades", 0))
        }

        return {"summary": summary, "history": history}

    def run_all_scenarios(self, shock_intensity: float = 1.5) -> Dict[str, Any]:
        """
        Runs comprehensive comparative batch across all 5 standard scenarios.
        """
        scenarios = ["BASELINE", "SELL_SHOCK", "LIQUIDITY_FREEZE", "VOLATILITY_SPIKE", "MARKET_PANIC"]
        all_summaries = []
        all_histories = []

        for sc in scenarios:
            res = self.run_single_experiment(sc, shock_intensity=shock_intensity, use_rl_agent=True)
            all_summaries.append(res["summary"])
            all_histories.extend(res["history"])

        # Save summary JSON and telemetry CSV
        summary_path = os.path.join(self.output_dir, "scenario_comparison.json")
        with open(summary_path, "w") as f:
            json.dump(all_summaries, f, indent=2)

        telemetry_df = pd.DataFrame(all_histories)
        csv_path = os.path.join(self.output_dir, "scenario_telemetry.csv")
        telemetry_df.to_csv(csv_path, index=False)

        return {"summaries": all_summaries, "csv_path": csv_path, "json_path": summary_path}

    def run_market_maker_resilience_sweep(self, mm_counts: List[int] = [1, 2, 5, 10, 15]) -> List[Dict[str, Any]]:
        """
        Sweeps market maker population density to quantify systemic liquidity resilience under panic.
        """
        sweep_results = []
        for count in mm_counts:
            res = self.run_single_experiment(
                scenario_name="MARKET_PANIC",
                shock_intensity=2.0,
                num_market_makers=count,
                use_rl_agent=True
            )
            s = res["summary"]
            sweep_results.append({
                "num_market_makers": count,
                "avg_spread": s["avg_spread"],
                "min_liquidity_index": s["min_liquidity_index"],
                "max_drawdown_percent": s["max_drawdown_percent"],
                "crash_ticks": s["crash_ticks"]
            })

        sweep_path = os.path.join(self.output_dir, "market_maker_resilience_sweep.json")
        with open(sweep_path, "w") as f:
            json.dump(sweep_results, f, indent=2)

        return sweep_results
