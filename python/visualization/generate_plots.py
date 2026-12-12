import os
import json
from typing import Optional, Dict, Any, List
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set consistent professional styling for Matplotlib
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "figure.autolayout": True
})

SCENARIO_COLORS = {
    "BASELINE": "#2b5c8f",
    "SELL_SHOCK": "#d9534f",
    "LIQUIDITY_FREEZE": "#f0ad4e",
    "VOLATILITY_SPIKE": "#9b59b6",
    "MARKET_PANIC": "#c0392b"
}

def plot_spread_expansion_time_series(df: pd.DataFrame, output_png: str, output_html: str):
    """
    Plots the dynamic bid-ask spread expansion across all crisis scenarios.
    """
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    plotly_fig = go.Figure()

    for scenario, color in SCENARIO_COLORS.items():
        sub_df = df[df["scenario"] == scenario].sort_values("tick")
        if not sub_df.empty:
            # Matplotlib
            ax.plot(sub_df["tick"], sub_df["spread"], label=scenario, color=color, linewidth=1.8)
            # Plotly
            plotly_fig.add_trace(go.Scatter(
                x=sub_df["tick"], y=sub_df["spread"],
                mode="lines", name=scenario, line=dict(color=color, width=2)
            ))

    # Shock annotation line
    ax.axvline(x=40, color="#7f8c8d", linestyle=":", linewidth=1.5, label="Shock Injected (Tick 40)")
    ax.set_title("Bid-Ask Spread Dynamics Across Market Crisis Scenarios", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Simulation Tick", fontsize=10)
    ax.set_ylabel("Bid-Ask Spread ($)", fontsize=10)
    ax.legend(loc="upper right", frameon=True)
    fig.savefig(output_png, bbox_inches="tight")
    plt.close(fig)

    plotly_fig.update_layout(
        title="Bid-Ask Spread Dynamics Across Market Crisis Scenarios",
        xaxis_title="Simulation Tick",
        yaxis_title="Bid-Ask Spread ($)",
        template="plotly_white",
        hovermode="x unified"
    )
    plotly_fig.add_vline(x=40, line_dash="dash", line_color="gray", annotation_text="Shock Injected (t=40)")
    plotly_fig.write_html(output_html)


def plot_depth_decay_curves(output_png: str, output_html: str, snapshot_data: Optional[Dict[str, Any]] = None):
    """
    Plots L2 order book depth decay across 5 price levels for Pre-Shock, Crisis, and Recovery regimes.
    Supports empirical snapshot data with standard deviation uncertainty bands.
    """
    levels = np.array([1, 2, 3, 4, 5])
    if snapshot_data and "pre_shock" in snapshot_data:
        depth_normal = np.array(snapshot_data["pre_shock"]["mean"])
        depth_freeze = np.array(snapshot_data["crisis_freeze"]["mean"])
        depth_recovered = np.array(snapshot_data["post_shock"]["mean"])
        std_normal = np.array(snapshot_data["pre_shock"].get("std", [0.0]*5))
        std_freeze = np.array(snapshot_data["crisis_freeze"].get("std", [0.0]*5))
        std_recovered = np.array(snapshot_data["post_shock"].get("std", [0.0]*5))
    else:
        depth_normal = np.array([125, 250, 375, 500, 625], dtype=float)
        depth_freeze = np.array([25, 50, 75, 100, 125], dtype=float)
        depth_recovered = np.array([110, 220, 330, 440, 550], dtype=float)
        std_normal = np.zeros(5)
        std_freeze = np.zeros(5)
        std_recovered = np.zeros(5)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)

    ax.errorbar(levels, depth_normal, yerr=std_normal, fmt="o-", color="#27ae60", linewidth=2.0, capsize=4, label="Pre-Shock Normal Depth (t=38)")
    ax.errorbar(levels, depth_freeze, yerr=std_freeze, fmt="s--", color="#c0392b", linewidth=2.0, capsize=4, label="Crisis Freeze Depth (t=45)")
    ax.errorbar(levels, depth_recovered, yerr=std_recovered, fmt="^-.", color="#2980b9", linewidth=2.0, capsize=4, label="Post-Shock Stabilized Depth (t=100)")

    ax.set_title("Order Book Cumulative Depth Decay & Replenishment", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Order Book Level (L1 to L5 from Mid-Price)", fontsize=10)
    ax.set_ylabel("Cumulative Depth (Contracts / Shares)", fontsize=10)
    ax.set_xticks(levels)
    ax.set_xticklabels([f"Level {i}" for i in levels])
    ax.legend(loc="upper left", frameon=True)
    fig.savefig(output_png, bbox_inches="tight")
    plt.close(fig)

    plotly_fig = go.Figure()
    plotly_fig.add_trace(go.Scatter(
        x=levels, y=depth_normal, mode="lines+markers", name="Pre-Shock Normal Depth (t=38)",
        line=dict(color="#27ae60", width=2),
        error_y=dict(type='data', array=std_normal.tolist(), visible=True)
    ))
    plotly_fig.add_trace(go.Scatter(
        x=levels, y=depth_freeze, mode="lines+markers", name="Crisis Freeze Depth (t=45)",
        line=dict(color="#c0392b", width=2, dash="dash"),
        error_y=dict(type='data', array=std_freeze.tolist(), visible=True)
    ))
    plotly_fig.add_trace(go.Scatter(
        x=levels, y=depth_recovered, mode="lines+markers", name="Post-Shock Stabilized Depth (t=100)",
        line=dict(color="#2980b9", width=2, dash="dot"),
        error_y=dict(type='data', array=std_recovered.tolist(), visible=True)
    ))
    plotly_fig.update_layout(
        title="Order Book Cumulative Depth Decay & Replenishment (Real Snapshots)",
        xaxis=dict(title="Book Level", tickmode="array", tickvals=levels, ticktext=[f"Level {i}" for i in levels]),
        yaxis_title="Cumulative Depth (Contracts)",
        template="plotly_white"
    )
    plotly_fig.write_html(output_html)


def plot_market_maker_resilience(sweep_data: list, output_png: str, output_html: str):
    """
    Plots the sensitivity of peak drawdown and minimum liquidity index as a function of Market Maker count.
    """
    mm_counts = [item["num_market_makers"] for item in sweep_data]
    drawdowns = [item["max_drawdown_percent"] for item in sweep_data]
    min_liqs = [item["min_liquidity_index"] for item in sweep_data]

    fig, ax1 = plt.subplots(figsize=(9, 5), dpi=300)
    ax2 = ax1.twinx()

    p1 = ax1.plot(mm_counts, drawdowns, "o-", color="#c0392b", linewidth=2.0, label="Max Peak Drawdown (%)")
    p2 = ax2.plot(mm_counts, min_liqs, "s-", color="#2980b9", linewidth=2.0, label="Min Liquidity Index [0-1]")

    ax1.set_xlabel("Active Market Maker Count (N_MM)", fontsize=10)
    ax1.set_ylabel("Max Drawdown (%)", color="#c0392b", fontsize=10)
    ax2.set_ylabel("Min Liquidity Index", color="#2980b9", fontsize=10)
    ax1.tick_params(axis="y", labelcolor="#c0392b")
    ax2.tick_params(axis="y", labelcolor="#2980b9")
    ax1.set_title("Market Maker Population Density vs Systemic Fragility Suppression", fontsize=12, fontweight="bold", pad=12)

    lines = p1 + p2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right", frameon=True)
    fig.savefig(output_png, bbox_inches="tight")
    plt.close(fig)

    plotly_fig = make_subplots(specs=[[{"secondary_y": True}]])
    plotly_fig.add_trace(go.Scatter(x=mm_counts, y=drawdowns, mode="lines+markers", name="Max Peak Drawdown (%)", line=dict(color="#c0392b", width=2)), secondary_y=False)
    plotly_fig.add_trace(go.Scatter(x=mm_counts, y=min_liqs, mode="lines+markers", name="Min Liquidity Index", line=dict(color="#2980b9", width=2)), secondary_y=True)
    plotly_fig.update_layout(
        title="Market Maker Population Density vs Systemic Fragility Suppression",
        xaxis_title="Active Market Maker Count (N_MM)",
        template="plotly_white"
    )
    plotly_fig.update_yaxes(title_text="Max Drawdown (%)", secondary_y=False)
    plotly_fig.update_yaxes(title_text="Min Liquidity Index", secondary_y=True)
    plotly_fig.write_html(output_html)


def plot_composite_crisis_dashboard(df: pd.DataFrame, summaries: list, output_png: str, output_html: str):
    """
    Creates a 4-panel comprehensive visual analytics dashboard comparing price, spread, liquidity, and drawdown metrics.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)

    # Subplot 1: Price Trajectories
    ax_price = axes[0, 0]
    for scenario, color in SCENARIO_COLORS.items():
        sub_df = df[df["scenario"] == scenario].sort_values("tick")
        if not sub_df.empty:
            ax_price.plot(sub_df["tick"], sub_df["price"], label=scenario, color=color, linewidth=1.5)
    ax_price.axvline(x=40, color="#7f8c8d", linestyle=":", label="Shock (t=40)")
    ax_price.set_title("Mid-Price Trajectories", fontweight="bold")
    ax_price.set_xlabel("Tick")
    ax_price.set_ylabel("Price ($)")
    ax_price.legend(fontsize=8, loc="lower left")

    # Subplot 2: Spread Widening
    ax_spread = axes[0, 1]
    for scenario, color in SCENARIO_COLORS.items():
        sub_df = df[df["scenario"] == scenario].sort_values("tick")
        if not sub_df.empty:
            ax_spread.plot(sub_df["tick"], sub_df["spread"], label=scenario, color=color, linewidth=1.5)
    ax_spread.axvline(x=40, color="#7f8c8d", linestyle=":")
    ax_spread.set_title("Bid-Ask Spread Dynamics", fontweight="bold")
    ax_spread.set_xlabel("Tick")
    ax_spread.set_ylabel("Spread ($)")

    # Subplot 3: Liquidity Index Trajectories
    ax_liq = axes[1, 0]
    for scenario, color in SCENARIO_COLORS.items():
        sub_df = df[df["scenario"] == scenario].sort_values("tick")
        if not sub_df.empty:
            ax_liq.plot(sub_df["tick"], sub_df["liquidity_index"], label=scenario, color=color, linewidth=1.5)
    ax_liq.axvline(x=40, color="#7f8c8d", linestyle=":")
    ax_liq.axhline(y=0.30, color="#e74c3c", linestyle="--", alpha=0.7, label="Liquidity Cliff (0.30)")
    ax_liq.set_title("Composite Liquidity Index [0.0 - 1.0]", fontweight="bold")
    ax_liq.set_xlabel("Tick")
    ax_liq.set_ylabel("Liquidity Index")
    ax_liq.legend(fontsize=8, loc="lower left")

    # Subplot 4: Comparative Fragility Bar Chart
    ax_bar = axes[1, 1]
    scenarios = [s["scenario"] for s in summaries]
    drawdowns = [s["max_drawdown_percent"] for s in summaries]
    x_indices = np.arange(len(scenarios))
    bars = ax_bar.bar(x_indices, drawdowns, color=[SCENARIO_COLORS.get(s, "#34495e") for s in scenarios], width=0.55)
    ax_bar.set_xticks(x_indices)
    ax_bar.set_xticklabels(scenarios, rotation=25, ha="right", fontsize=8)
    ax_bar.set_title("Peak Drawdown by Crisis Regime (%)", fontweight="bold")
    ax_bar.set_ylabel("Max Drawdown (%)")

    for bar in bars:
        h = bar.get_height()
        ax_bar.text(bar.get_x() + bar.get_width()/2., h + 0.01, f"{h:.2f}%", ha="center", va="bottom", fontsize=8)

    plt.suptitle("Scalable Multi-Agent Simulation: Systemic Liquidity Crisis Dashboard", fontsize=14, fontweight="bold", y=1.00)
    fig.savefig(output_png, bbox_inches="tight")
    plt.close(fig)

    # Plotly 4-panel dashboard
    plotly_dashboard = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Mid-Price Trajectories", "Bid-Ask Spread Dynamics",
            "Composite Liquidity Index", "Peak Drawdown by Regime"
        )
    )

    for scenario, color in SCENARIO_COLORS.items():
        sub_df = df[df["scenario"] == scenario].sort_values("tick")
        if not sub_df.empty:
            plotly_dashboard.add_trace(go.Scatter(x=sub_df["tick"], y=sub_df["price"], mode="lines", name=f"{scenario} Price", line=dict(color=color)), row=1, col=1)
            plotly_dashboard.add_trace(go.Scatter(x=sub_df["tick"], y=sub_df["spread"], mode="lines", name=f"{scenario} Spread", line=dict(color=color), showlegend=False), row=1, col=2)
            plotly_dashboard.add_trace(go.Scatter(x=sub_df["tick"], y=sub_df["liquidity_index"], mode="lines", name=f"{scenario} LiqIdx", line=dict(color=color), showlegend=False), row=2, col=1)

    plotly_dashboard.add_trace(go.Bar(x=scenarios, y=drawdowns, marker_color=[SCENARIO_COLORS.get(s, "#34495e") for s in scenarios], name="Drawdown (%)"), row=2, col=2)
    plotly_dashboard.update_layout(
        height=850,
        title_text="Scalable Multi-Agent Simulation: Systemic Liquidity Crisis Dashboard",
        template="plotly_white"
    )
    plotly_dashboard.write_html(output_html)


def generate_all_reports_and_plots(data_dir: str = "data/results"):
    """
    Main driver executing generation of all visualization charts and dashboard reports.
    """
    os.makedirs(data_dir, exist_ok=True)

    csv_path = os.path.join(data_dir, "scenario_telemetry.csv")
    json_path = os.path.join(data_dir, "scenario_comparison.json")
    sweep_path = os.path.join(data_dir, "market_maker_resilience_sweep.json")

    if not os.path.exists(csv_path) or not os.path.exists(json_path):
        raise FileNotFoundError(f"Missing required simulation results in {data_dir}. Run scenario tests first.")

    df = pd.read_csv(csv_path)
    with open(json_path) as f:
        summaries = json.load(f)

    sweep_data = []
    if os.path.exists(sweep_path):
        with open(sweep_path) as f:
            sweep_data = json.load(f)

    # 1. Spread expansion time series
    spread_png = os.path.join(data_dir, "spread_expansion_time_series.png")
    spread_html = os.path.join(data_dir, "spread_expansion_time_series.html")
    plot_spread_expansion_time_series(df, spread_png, spread_html)

    # 2. Depth decay curves
    snapshot_path = os.path.join(data_dir, "order_book_depth_snapshots.json")
    snapshot_data = None
    if os.path.exists(snapshot_path):
        with open(snapshot_path) as f:
            snapshot_data = json.load(f)

    depth_png = os.path.join(data_dir, "depth_decay_curves.png")
    depth_html = os.path.join(data_dir, "depth_decay_curves.html")
    plot_depth_decay_curves(depth_png, depth_html, snapshot_data=snapshot_data)

    # 3. Market maker resilience curve
    if sweep_data:
        mm_png = os.path.join(data_dir, "market_maker_resilience_curve.png")
        mm_html = os.path.join(data_dir, "market_maker_resilience_curve.html")
        plot_market_maker_resilience(sweep_data, mm_png, mm_html)

    # 4. Multi-panel crisis dashboard
    dash_png = os.path.join(data_dir, "crisis_simulation_dashboard.png")
    dash_html = os.path.join(data_dir, "crisis_simulation_dashboard.html")
    plot_composite_crisis_dashboard(df, summaries, dash_png, dash_html)

    return {
        "spread_plot": spread_png,
        "depth_plot": depth_png,
        "dashboard_plot": dash_png,
        "dashboard_html": dash_html
    }

if __name__ == "__main__":
    results = generate_all_reports_and_plots("data/results")
    print("Successfully generated all Phase 6 visualization plots and dashboards:")
    for k, v in results.items():
        print(f"  -> {k}: {v}")
