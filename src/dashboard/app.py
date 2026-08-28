"""Streamlit dashboard: configure, run, analyze, and export simulations.

Entry: ``streamlit run src/dashboard/app.py`` (from the repository root).
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from src.analytics import AnalyticsEngine, ReportGenerator
from src.dashboard.charts import live_figures, overlay_figure
from src.dashboard.io import (
    LIVE_SERIES,
    MIX_LABELS,
    MIX_ORDER,
    NONE_SCENARIO,
    RUNS_DIR,
    default_config,
    list_policy_checkpoints,
    list_run_ids,
    list_scenarios,
    read_run_meta,
    read_status,
    read_ticks,
    run_dir,
)
from src.dashboard.runner import (
    comparison_table,
    is_run_active,
    start_run,
)
from src.sim import SimulationConfig
from src.sim.scenario_manager import ScenarioSpec

st.set_page_config(page_title="LOB Liquidity Sim", layout="wide")


def _init_session() -> None:
    if st.session_state.get("_config_ready"):
        return
    cfg = default_config()
    for key in MIX_ORDER:
        st.session_state[f"mix_{key}"] = int(cfg.agent_mix.get(key, 0))
    st.session_state.market_duration = int(cfg.market_duration)
    st.session_state.volatility_threshold = float(cfg.volatility_threshold)
    st.session_state.seed = int(cfg.seed)
    st.session_state.rl_agents = 0
    st.session_state.policy_choice = "(none)"
    st.session_state.policy_custom = ""
    st.session_state.scenario_name = NONE_SCENARIO
    st.session_state.saved_config = cfg
    st.session_state.saved_scenario = None
    st.session_state.saved_rl_agents = 0
    st.session_state.saved_policy = None
    st.session_state._config_ready = True


def _apply_pending_scenario_load() -> None:
    name = st.session_state.pop("_load_scenario", None)
    if not name:
        return
    if name == NONE_SCENARIO:
        cfg = default_config()
    else:
        spec = ScenarioSpec.from_name(name, _REPO_ROOT / "config" / "scenarios")
        cfg = spec.simulation if spec.simulation is not None else default_config()
    for key in MIX_ORDER:
        st.session_state[f"mix_{key}"] = int(cfg.agent_mix.get(key, 0))
    st.session_state.market_duration = int(cfg.market_duration)
    st.session_state.volatility_threshold = float(cfg.volatility_threshold)
    st.session_state.seed = int(cfg.seed)


def _mix_from_state() -> dict[str, int]:
    return {key: int(st.session_state.get(f"mix_{key}", 0)) for key in MIX_ORDER}


def _policy_from_widgets() -> str | None:
    custom = str(st.session_state.get("policy_custom") or "").strip()
    if custom:
        return custom
    choice = str(st.session_state.get("policy_choice") or "(none)")
    if choice in {"(none)", ""}:
        return None
    return choice


def _build_config_from_state() -> SimulationConfig:
    mix = _mix_from_state()
    return SimulationConfig(
        num_agents=sum(mix.values()),
        agent_mix=mix,
        market_duration=int(st.session_state.market_duration),
        volatility_threshold=float(st.session_state.volatility_threshold),
        seed=int(st.session_state.seed),
    )


def _render_configure() -> None:
    st.subheader("Simulation configuration")
    scenarios = [NONE_SCENARIO, *list_scenarios()]
    st.selectbox("Scenario (from config/scenarios/)", scenarios, key="scenario_name")
    selected = st.session_state.scenario_name
    if selected != NONE_SCENARIO:
        try:
            spec = ScenarioSpec.from_name(selected, _REPO_ROOT / "config" / "scenarios")
            trigger = spec.trigger
            trigger_text = (
                f"at tick {trigger.at_tick}"
                if trigger.kind == "tick"
                else f"if volatility > {trigger.volatility_gt}"
            )
            st.caption(
                f"Shock `{spec.shock_type}` · intensity {spec.shock_intensity} · "
                f"trigger {trigger_text}"
            )
        except FileNotFoundError as exc:
            st.warning(str(exc))

    if st.button("Load scenario simulation params"):
        st.session_state._load_scenario = selected
        st.rerun()

    with st.form("simulation_config"):
        st.markdown("**Agent mix**")
        cols = st.columns(len(MIX_ORDER))
        for column, key in zip(cols, MIX_ORDER):
            with column:
                st.slider(MIX_LABELS[key], min_value=0, max_value=40, step=1, key=f"mix_{key}")
        st.caption("num_agents is the sum of the mix sliders (validated on save).")

        dcol, vcol, scol = st.columns(3)
        with dcol:
            st.number_input("Duration (ticks)", min_value=1, max_value=20_000, step=10, key="market_duration")
        with vcol:
            st.number_input(
                "Volatility threshold",
                min_value=0.0,
                max_value=1.0,
                step=0.001,
                format="%.4f",
                key="volatility_threshold",
            )
        with scol:
            st.number_input("Seed", min_value=0, max_value=2_147_483_647, step=1, key="seed")

        st.markdown("**RL agents**")
        rcol, pcol = st.columns(2)
        with rcol:
            st.number_input("RL agent count", min_value=0, max_value=100, step=1, key="rl_agents")
        checkpoints = list_policy_checkpoints()
        with pcol:
            options = ["(none)", *checkpoints]
            current = st.session_state.get("policy_choice", "(none)")
            if current not in options:
                options.append(current)
            st.selectbox("Policy checkpoint", options, key="policy_choice")
        st.text_input("Or policy path (SB3 `.zip`)", key="policy_custom")

        submitted = st.form_submit_button("Save configuration")

    if submitted:
        try:
            cfg = _build_config_from_state()
        except ValidationError as exc:
            st.error(f"Invalid configuration: {exc}")
            return
        policy = _policy_from_widgets()
        rl_agents = int(st.session_state.rl_agents)
        if rl_agents > 0 and not policy:
            st.error("RL agents require a policy checkpoint.")
            return
        st.session_state.saved_config = cfg
        st.session_state.saved_scenario = (
            None if selected == NONE_SCENARIO else selected
        )
        st.session_state.saved_rl_agents = rl_agents
        st.session_state.saved_policy = policy
        st.success(
            f"Saved: {cfg.num_agents} agents, {cfg.market_duration} ticks, "
            f"seed {cfg.seed}"
            + (f", scenario `{selected}`" if selected != NONE_SCENARIO else "")
            + (f", {rl_agents} RL agents" if rl_agents else "")
        )

    saved: SimulationConfig | None = st.session_state.get("saved_config")
    if saved is not None:
        st.caption(
            f"Active: mix={saved.agent_mix} · duration={saved.market_duration} · "
            f"seed={saved.seed} · scenario={st.session_state.get('saved_scenario') or 'none'} · "
            f"rl_agents={st.session_state.get('saved_rl_agents') or 0}"
        )


def _render_run() -> None:
    st.subheader("Run simulation")
    cfg: SimulationConfig | None = st.session_state.get("saved_config")
    if cfg is None:
        st.info("Save a configuration on the Configure tab first.")
        return

    scenario = st.session_state.get("saved_scenario")
    rl_agents = int(st.session_state.get("saved_rl_agents") or 0)
    policy = st.session_state.get("saved_policy")
    active_id = st.session_state.get("active_run_id")
    running = is_run_active(active_id)

    st.write(
        f"`{cfg.num_agents}` agents · `{cfg.market_duration}` ticks · seed `{cfg.seed}`"
        + (f" · scenario `{scenario}`" if scenario else "")
        + (f" · `{rl_agents}` RL agents" if rl_agents else "")
    )

    if st.button("Run Simulation", type="primary", disabled=running):
        try:
            run_id = start_run(
                cfg,
                scenario=scenario,
                rl_agents=rl_agents,
                policy=policy,
                output_root=RUNS_DIR,
            )
        except (ValueError, FileNotFoundError) as exc:
            st.error(str(exc))
            return
        st.session_state.active_run_id = run_id
        st.session_state.export_run_id = run_id
        st.rerun()

    _live_run_panel()


@st.fragment(run_every=1.0)
def _live_run_panel() -> None:
    run_id = st.session_state.get("active_run_id")
    if not run_id:
        st.info("No active run. Click **Run Simulation** to start.")
        return

    dest = run_dir(run_id)
    status = read_status(dest)
    ticks = read_ticks(dest / "ticks.csv")
    duration = int(status.get("duration") or 0)
    saved = st.session_state.get("saved_config")
    if duration <= 0 and saved is not None:
        duration = int(saved.market_duration)
    n_ticks = int(len(ticks))
    state = str(status.get("status") or "running")

    if duration > 0:
        fraction = min(1.0, n_ticks / duration)
        st.progress(fraction, text=f"tick {n_ticks} / {duration} · {state}")
    else:
        st.progress(0.0, text=state)

    st.caption(f"run_id `{run_id}` · reading `{dest / 'ticks.csv'}`")

    if state == "error":
        st.error(status.get("error") or "Simulation failed.")
        return
    if state == "done":
        st.success("Run complete.")
    elif n_ticks == 0:
        st.info("Waiting for the first tick…")

    figures = live_figures(ticks)
    top = st.columns(2)
    bottom = st.columns(2)
    for column, cell in zip(LIVE_SERIES, [*top, *bottom]):
        with cell:
            st.plotly_chart(
                figures[column],
                use_container_width=True,
                key=f"live-{run_id}-{column}",
            )


def _render_analyze() -> None:
    st.subheader("Scenario comparison")
    available = list_run_ids()
    if len(available) < 2:
        st.info("Need at least two completed runs under `data/runs/` to compare.")
        if available:
            st.caption("Found: " + ", ".join(available))
        return

    selected = st.multiselect(
        "Pick 2+ past runs",
        options=available,
        default=available[:2],
        key="compare_runs",
    )
    if len(selected) < 2:
        st.warning("Select at least two runs.")
        return

    dirs = [run_dir(run_id) for run_id in selected]
    try:
        analysis, rows = comparison_table(dirs)
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    frames = {
        run_id: analysis.ticks[analysis.ticks["run_id"] == run_id]
        for run_id in analysis.run_ids
    }
    st.plotly_chart(
        overlay_figure(frames, "mid_price", "Mid-price overlay"),
        use_container_width=True,
        key="overlay-mid",
    )
    st.plotly_chart(
        overlay_figure(frames, "liquidity_index", "Liquidity index overlay"),
        use_container_width=True,
        key="overlay-liq",
    )

    table = pd.DataFrame(rows)
    display = table.copy()
    display["collapse_probability"] = display["collapse_probability"].map(lambda v: f"{100 * v:.2f}%")
    display["risk_score"] = display["risk_score"].map(lambda v: f"{v:.4f}")
    st.markdown("**Collapse probability and risk score**")
    st.dataframe(display, use_container_width=True, hide_index=True)

    overall = analysis.collapse_probability
    cols = st.columns(len(rows) or 1)
    for cell, row in zip(cols, rows):
        with cell:
            st.metric(
                label=row["run_id"],
                value=f"{row['risk_score']:.3f}",
                delta=f"collapse {100 * row['collapse_probability']:.1f}%",
            )
            st.caption(f"risk {row['risk_level']} · crashed={row['crashed']}")

    if analysis.insights:
        st.markdown("**Insights**")
        for note in analysis.insights:
            st.write(f"- {note}")
    st.caption(
        f"Overall tick crash fraction {100 * float(overall.get('tick_fraction') or 0):.2f}% · "
        f"runs with crash {overall.get('runs_with_crash', 0)}/{overall.get('n_runs', 0)}"
    )


def _render_export() -> None:
    st.subheader("Export a run")
    available = list_run_ids()
    if not available:
        st.info("No runs to export yet.")
        return

    default = st.session_state.get("export_run_id") or st.session_state.get("active_run_id")
    index = available.index(default) if default in available else 0
    run_id = st.selectbox("Selected run", available, index=index, key="export_run_select")
    dest = run_dir(run_id)
    ticks_path = dest / "ticks.csv"
    meta = read_run_meta(dest)
    if meta:
        st.caption(
            f"scenario={meta.get('scenario') or 'none'} · "
            f"rl_agents={meta.get('rl_agents') or 0}"
        )

    if not ticks_path.is_file():
        st.error(f"ticks.csv missing under {dest}")
        return

    ticks_bytes = ticks_path.read_bytes()
    st.download_button(
        "Download CSV (ticks)",
        data=ticks_bytes,
        file_name=f"{run_id}_ticks.csv",
        mime="text/csv",
        key="dl-csv",
    )

    json_path = dest / "analysis.json"
    metrics_path = dest / "metrics.json"
    html_path = dest / "report.html"
    if st.button("Generate JSON + HTML report", key="gen-report"):
        try:
            with st.spinner("Generating report…"):
                analysis = AnalyticsEngine().perform_analysis(dest)
                ReportGenerator(output_dir=dest).generate_report(analysis)
            st.success(f"Wrote {html_path.name} and analysis.json")
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc))
            return

    if json_path.is_file():
        json_bytes = json_path.read_bytes()
        json_name = f"{run_id}_analysis.json"
    elif metrics_path.is_file():
        json_bytes = metrics_path.read_bytes()
        json_name = f"{run_id}_metrics.json"
    else:
        json_bytes = None
        json_name = f"{run_id}_analysis.json"

    if json_bytes:
        st.download_button(
            "Download JSON",
            data=json_bytes,
            file_name=json_name,
            mime="application/json",
            key="dl-json",
        )
    else:
        st.caption("JSON export appears after the run finishes, or after generating a report.")

    if html_path.is_file():
        st.download_button(
            "Download HTML report",
            data=html_path.read_bytes(),
            file_name=f"{run_id}_report.html",
            mime="text/html",
            key="dl-html",
        )
    else:
        st.caption("Click **Generate JSON + HTML report** to build the Matplotlib HTML report.")


def main() -> None:
    _init_session()
    _apply_pending_scenario_load()
    st.title("Liquidity simulation")
    st.caption("Configure a mix, run in the background, watch live Plotly charts, then compare and export.")
    configure, run, analyze, export = st.tabs(["Configure", "Run", "Analyze", "Export"])
    with configure:
        _render_configure()
    with run:
        _render_run()
    with analyze:
        _render_analyze()
    with export:
        _render_export()


main()
