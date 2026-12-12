# Liquidity Lab — Frontend Plan (Phase 0: Data & Claims Audit)

**Status:** audit only — no UI code written. **Revision 2** (2026-11-20), supersedes revision 1 (commit `d1123db`).

**Sources read:** README, ARCHITECTURE, EXPERIMENTS, RESEARCH_METHODOLOGY, SYSTEMIC_LIQUIDITY_COLLAPSE_STUDY,
COMPUTATIONAL_SCALABILITY_STUDY, INDEPENDENT_VALIDATION_REPORT, IMPLEMENTATION_STATUS, plus RESULT_ANALYSIS (origin
of the N≥5 claim) and `research/reports/MAJOR_PROJECT_FINAL_REPORT.md` (origin of the n=20 N=2 claim). Every file
in `research/results/` and `data/results/**` was loaded by script. Every aggregate that has an episode-level source was
recomputed from it. Where an experiment's setup matters, the generating script was read (read-only).

**Ground rule:** raw files win over prose. When a document disagrees with the data, the UI shows the data value and
attaches a "documented value differs" note. Numbers that exist only in prose carry the badge
**"documented, not recomputed"** (written 📄 below).

Status legend for claims: ✅ supported by data · ⚠️ supported with a material caveat · ❌ contradicted by data · 📄 no data file.

---

## 1. Dataset inventory

"Rows" = data rows, excluding the header. **Tier** controls where a dataset may appear in the UI:
`primary` (headline views), `legacy` (comparison / integrity views only), `fixture` (raw-file explorer only).

### 1.1 `research/results/` — tier `primary`

| Path | Schema | Rows | Provenance & setup |
|---|---|---|---|
| `scenario_raw_episodes.csv` | scenario, episode, seed, initial_price, final_price, min_price, max_drawdown_percent, avg_spread, max_spread, min_liquidity_index, avg_liquidity_index, total_volume, total_trades, has_crashed, recovery_time, right_censored | 125 | Study **S1**. 5 regimes × 25 seeds (3000–3024), seeds matched across regimes. |
| `scenario_results.csv` | scenario, sample_size, mean/median/p95/std_max_drawdown, crash_probability, wilson_ci_lower/upper, mean_spread, max_spread, min/avg_liquidity_index, mean_recovery_time, total_volume, total_trades | 5 | Aggregate of the file above; recomputation matches exactly. |
| `scenario_telemetry.csv` | scenario, tick, price, spread, liquidity_index, volume, total_trades, is_crash | 500 | 5 × 100 ticks for **seed 3000 only**, which did not crash in any regime (`is_crash` is never True). |
| `market_maker_raw_episodes.csv` | num_market_makers, scenario, seed, max_drawdown_percent, avg_spread, max_spread, min/avg_liquidity_index, has_crashed, recovery_time, right_censored, final_price, initial_price | 600 | Study **S2**. N_MM ∈ {1,2,5,10,15,20} × 5 regimes × 20 seeds (1900–21319). |
| `market_maker_population_results.csv` | num_market_makers, scenario, sample_size, mean/median/p95/std_mdd, crash_count, crash_probability, wilson_ci_lower/upper, mean_spread, max_spread, min/avg_liquidity_index, mean_recovery_time, censored_crashes | 30 | Aggregate of the file above; 0 of 30 cells differ on recomputation. |
| `order_book_depth_snapshots.csv` | episode, seed, tick, stage, level, bid_depth_level, ask_depth_level, cum_bid_depth, cum_ask_depth, cum_total_depth | 250 | 10 episodes (seeds 2000–2009), LIQUIDITY_FREEZE at intensity 2.0, 100 ticks. Stages: pre_shock (t=38), shock_onset (41), crisis_freeze (45), recovery (65), post_shock (100); levels L1–L5. |
| `order_book_depth_snapshots.json` | {stage: {mean[5], std[5], median[5]}} | 5 stages | Aggregates of `cum_total_depth`, using population SD (ddof=0). The file does not name the metric. |
| `econometric_results.csv` | scenario, max_drawdown_percent, kyle_lambda/t_stat/p_val/r2, amihud_ratio, mean/max_vpin, vpin_alert, csd_max_ar1, csd_pre_shock_ar1, csd_lead_time_ticks, csd_bifurcation_risk, surface_lambda/alpha/beta/r2/status, var_95, var_99, cvar_95, cvar_99 | 5 | A flattened copy of `statistical_analysis.json`. |
| `statistical_analysis.json` | {regime: {canonical_drawdown{…, drawdown_series[100]}, tail_risk, amihud_illiquidity, kyles_lambda{coeff, se, t, p, r², n=99, CI95}, vpin, critical_slowing_down, price_impact_surface}} | 5 regimes | Input is `scenario_telemetry.csv` (seed 3000); drawdowns match exactly. Byte-identical to `data/results/econometric_analysis.json`. |
| `ppo_evaluation_results.csv` | scenario, episode, seed, control_pnl, control_inventory, rule_based_pnl, rule_based_inventory, ppo_pnl, ppo_inventory, pnl_diff_ppo_vs_rule | 200 | Study **S6**. 5 regimes × 40 matched seeds (4900–5690). `control_pnl` and `control_inventory` are 0 in all 200 rows. |
| `research_summary.json` | sample_size, control/rule_based/ppo mean & std PnL, ppo_median_pnl, welch t/p, paired t/p, ks stat/p, cohens_d | 1 object | Summary of the PPO CSV. SDs use ddof=0. `cohens_d` is the paired d_z = mean(diff)/sd(diff). |
| `systematic_crisis_results.csv` / `.json` (`summaries`) | scenario, num_market_makers, shock_intensity, sample_size, collapse_prob, collapse_ci_lower/upper, mean_peak_spread, mean_spread_expansion, mean_depth_depletion_pct, mean_max_drawdown_pct, price_recovery_rate, liquidity_recovery_rate, mean_price_rec_ticks, mean_liq_rec_ticks, mean_recovery_divergence_gap, gap_ci_lower/upper, mean_kyles_lambda, mean_amihud | 40 | Study **S3 (Phase 10)**. JSON adds `critical_thresholds` (8 keys) and `meta`. JSON and CSV are identical. **No episode-level file**, so only Wilson-CI consistency can be checked (0 mismatches). |
| `systematic_crisis_manifest.json` | experiment_id, objective, seed_range [30000, 30199], total_episodes 200, output_files, runtime_seconds 6.524 | 1 object | Manifest for S3 only. |
| `systemic_liquidity_collapse_study.csv` / `.json` (`sweep_results`) | scenario, num_market_makers, shock_intensity, sample_size, collapse_prob, collapse_ci_lower/upper, mean_drawdown_pct, mean_peak_spread, mean_spread_expansion, mean_depth_depletion_pct, mean_recovery_divergence_gap, gap_ci_lower/upper, mean_kyles_lambda, mean_amihud | 64 | Study **S4 (Phase 14)**. JSON adds `ablation_study` (4 configs, n=5 each). JSON and CSV are identical. **No episode-level file and no manifest.** |
| `gpu_acceleration_results.csv` / `.json` | num_agents, num_iterations, total_decisions_evaluated, cpu_/gpu_ total_runtime_seconds, per_iteration_latency_ms, decisions_per_sec, memory_mb, speedup, gpu_execution_mode (+ JSON: gpu_device, d2h_transfer_time_sec, note; top-level device=`cpu`, hardware_cuda_available=`false`) | 3 | Phase 7: 1k/10k/100k agents × 10 iterations, one run each. Mode `cpu_tensor_emulated` in every row. The CSV drops the `note` and `gpu_device` fields, so the export must take the caveat from the JSON. |
| `scalability_results.csv` / `.json` | population_size, num_market_makers, num_noise_traders, num_ticks, init/sim/total_runtime_seconds, total_orders, orders/events_per_second, memory_mb, cpu_utilization_pct | 4 | Phase 9: 1k–100k agents, 10 ticks. CSV and JSON are identical. |
| `scalability_benchmark_results.csv` / `.json` | num_agents, num_workers, single_process, num_ticks, simulation_runtime_seconds, orders/events_per_second, memory_mb, cpu_utilization_pct, speedup, parallel_efficiency_pct (+ JSON: total_runtime_seconds, total_orders, total_events, comm_overhead_ms) | 6 | Milestone 3: 100–10k agents, 1/2/4/8 local worker processes, 10 ticks. |
| `comprehensive_scalability_study.csv` / `.json` | CSV: population_size, num_ticks, sim_runtime_sec, total_orders_matched, orders_per_second, agent_decisions_per_second, memory_mb, cpu_utilization_pct. JSON adds init_time_sec, total_orders_cancelled, `execution_modes[3]`, `one_million_agent_feasibility`, `hardware_environment` | 4 (+3 +1) | Phase 13: 15 ticks. JSON timestamp is 2026-11-05, five days after the doc. |
| `experiment_manifest.json` | manifest_id, created_at, git_commit `bbfe421`, experiments [] (empty), artifacts {14 paths}, summary_metrics {} (empty) | — | Provenance only. All referenced figure paths exist under `research/figures/`. |

### 1.2 `data/results/` — tier `legacy` unless marked

| Path | Schema | Rows | Provenance & setup |
|---|---|---|---|
| `research/phase_transition_surface.csv` | scenario, market_makers, shock_intensity, valid_episodes, crash_count, crash_probability, ci_lower_95, ci_upper_95, mean_peak_spread, recovery_count, mean_recovery_ticks | 100 | Study **S5** (the RESULT_ANALYSIS battery, `python/scenarios/research_battery.py`). Recomputation from the raw file matches (0 mismatches). |
| `research/phase_transition_raw_episodes.csv` | episode_id, scenario, market_makers, shock_intensity, seed, crash_triggered, peak_spread, baseline_spread, recovered, recovery_ticks | 500 | Seeds 20000–20499. Only 2 of 500 episodes recovered. |
| `research/research_summary.json` | mode, total_execution_seconds 227.9, phase_transition_grid_points 100, raw_episodes_recorded 500, rl_seeds_trained 4, hypothesis_testing{…}, econometrics{vpin, surface_fit, tail_risk, csd_summary} | 1 object | No episode-level PPO file accompanies it, so its PPO numbers cannot be recomputed (📄). |
| `scenario_comparison.json` | [{scenario, use_rl_agent, shock_intensity 1.8, num_market_makers 5, prices, max_drawdown_percent, spreads, liquidity, crash_ticks, agent_final_pnl, total_volume, total_trades}] | 5 | One run per regime. Consistent with `scenario_telemetry.csv` in the same folder. |
| `scenario_telemetry.csv` | scenario, tick, price, spread, liquidity_index, inventory, pnl, is_crash, action, volume, total_trades | 500 | Includes the RL agent's inventory, PnL, and action. `is_crash` is never True. |
| `market_maker_resilience_sweep.json` | [{num_market_makers, avg_spread, min_liquidity_index, max_drawdown_percent, crash_ticks}] | 3 | N ∈ {2,5,10}, one run each. |
| `econometric_analysis.json` | same as `statistical_analysis.json` | 5 | Byte-identical duplicate of the research file, so it was **not** computed from the telemetry beside it (I-37). |
| `test_cli_econometrics.json` | same schema | 5 | Computed from `data/results/scenario_telemetry.csv` (drawdowns match). Tier `fixture`. |
| `test_1.0/scenario_comparison.json`, `test_1.0/scenario_telemetry.csv`, `test_1.0/market_maker_resilience_sweep.json` | as the non-test versions | 5 / 500 / 6 | Intensity 2.5. LIQUIDITY_FREEZE has 57 crash ticks; the resilience sweep covers N ∈ {1,2,5,10,15,20}, one run each. Tier `fixture`. |
| `test_1.0/econometric_analysis.json` | reduced schema (tail_risk, vpin, csd, surface) | 5 | Surface fit is α=0.500, β=0.200, R²=1.000 in every regime, which looks like a synthetic/fallback fit. Tier `fixture`. |
| `analytics_report.json` / `.md`, `analytics_summary.csv` | summary{8 metrics}, insights[3], scenario_rankings{2} | 8 metrics | Byte-identical to the `test_unit_analytics_*` files, i.e. a C++ unit-test fixture. Tier `fixture`. |

### 1.3 Non-tabular artifacts (not rendered as data; linkable in the integrity view)
- **Figures (PNG/HTML):** `research/figures/` (14 files), `data/results/` (4 PNG + 4 HTML), `data/results/test_1.0/` (4 + 4), and
  `data/results/research/` (3 PNG + 1 HTML). They are pre-rendered by Python and cannot be traced to numbers, so the UI
  never embeds them as evidence.
- **Checkpoints:** `data/results/ppo_market_maker.pt`, `data/results/test_mini_ppo.pt`, `data/results/research/best_research_ppo.pt`.
- **No data exists for:** RL training curves (only a PNG), distributed TCP runs (tests only), or the README throughput figures.

### 1.4 Experimental setups (rendered as "setup cards" next to every cross-study comparison)

All values below were taken from the generating scripts.

| Study | Script | N_MM levels | Intensities | Seeds per cell | Horizon / shock tick | Crash definition |
|---|---|---|---|---|---|---|
| S1 Scenario comparison | `research/experiments/master_research_runner.py` | 5 (fixed) | 2.0 (BASELINE: 0) | 25 | 100 / 40 | crash flag **or** drawdown ≥ 5%; recovery censored at 60 ticks |
| S2 MM population | same | 1, 2, 5, 10, 15, 20 | 2.0 | **20** | 100 / 40 | as S1 |
| S3 Phase 10 | `python/scenarios/systematic_crisis_research.py` | 1, 2, 4, 8, 16 | 1.0, 2.5 | 5 | 350 / 100 | crash flag **or** (drawdown ≥ 2% **and** spread expansion ≥ 3×) |
| S4 Phase 14 | `python/scenarios/systemic_collapse_hardening.py` | 1, 2, 3, 4, 5, 8, 12, 16 | 1.5, 2.5 | 5 | 350 / 100 | as S3 |
| S5 RESULT_ANALYSIS battery | `python/scenarios/research_battery.py` | 1, 2, 4, 8, 16 | 1, 2, 3, 4, 5 | 5 | 1000 / 300 | crash flag only |
| S6 PPO evaluation | `master_research_runner.py` | 5 | 2.0 | 40 per regime | 100 / 40 | n/a. Control = HOLD every tick; rule-based = alternate limit buy/sell each tick; PPO = greedy policy |

Shock mechanics (`src/analytics/MarketShock.cpp`, relevant to I-13 and I-14): SELL_SHOCK is a market sell of 1500×intensity
shares. LIQUIDITY_FREEZE cancels 80% of all resting orders. MARKET_PANIC is a LIQUIDITY_FREEZE **plus** a market sell of
2000×intensity shares placed by a synthetic institutional id (999998).

---

## 2. Claims to visualise

Every claim shows: the dataset IDs, n, the Wilson CI when it is a proportion, the setup card, and any linked inconsistency (I-xx, §3).

### A. Crisis regimes — S1 (n=25 per regime)
| # | Claim | Status | View |
|---|---|---|---|
| A1 | Crash probability: BASELINE, SELL_SHOCK, VOLATILITY_SPIKE 0/25 (Wilson [0, 0.133]); LIQUIDITY_FREEZE 11/25 = 0.44 [0.267, 0.629]; MARKET_PANIC 16/25 = 0.64 [0.445, 0.798] | ✅ | Bars + Wilson CI whiskers |
| A2 | Mean max drawdown (BASELINE / SELL_SHOCK / LIQUIDITY_FREEZE / VOLATILITY_SPIKE / PANIC): 0.18 / 0.43 / 4.97 / 0.20 / 11.17 %. PANIC is bimodal (median 17.74 > mean) | ✅ | Strip/box plot of all 25 episodes |
| A3 | Recovery after a crash: of 27 crashes, 21 are right-censored at the 60-tick cap and 6 recovered in 1 tick | ⚠️ `mean_recovery_time` (49.3 / 45.3) averages the cap as if it were an observation (I-30) | Censoring-aware step plot; the mean is never shown alone |
| A4 | Tick-level price, spread, and liquidity paths | ⚠️ one seed (3000) that did not crash | Canvas time series labelled "illustrative seed, no crash occurred" |
| A5 | Single-run comparisons at intensity 1.8 and 2.5 | ⚠️ n=1, legacy/fixture | Integrity view only |

### B. Market-maker density and critical thresholds (four studies side by side, each with a setup card)
| # | Claim | Status |
|---|---|---|
| B1 | **S2 (n=20, intensity 2.0):** SELL_SHOCK crashes 20/20 at N=1 [0.839, 1] and 0/20 at every N≥2 [0, 0.161]. This is the strongest threshold evidence in the repo, and it is what `MAJOR_PROJECT_FINAL_REPORT.md` cites. PANIC: 16/20 → 8/20 at N=20 ([0.584, 0.919] → [0.219, 0.613]). LIQUIDITY_FREEZE: 9, 9, 9, 5, 13, 13 of 20, i.e. non-monotone. VOLATILITY_SPIKE: 4/20 at N=1. | ✅ |
| B2 | **S3 / "SYSTEMIC study" claim:** N_crit = 2 for SELL_SHOCK at intensity 2.5 (`critical_thresholds` in the Phase 10 JSON). It rests on 1/5 crashes at N=1 [0.036, 0.624] vs 0/5 at N=2 [0, 0.434]. The intervals overlap, so it is not statistically distinguishable. | ⚠️ |
| B3 | **S4 Phase 14:** SELL_SHOCK has 0/5 crashes at **every** N at both intensities, so it does not reproduce B2. LIQUIDITY_FREEZE at 2.5 across N = 1…16: 0.2, 0.6, 0.4, 1.0, 0.4, 0.4, 0.6, 0.8. The doc's "40% at N=8 → 60% at N=12" values match, but the CIs [0.118, 0.769] and [0.231, 0.882] overlap. | ⚠️ |
| B4 | **S5 / RESULT_ANALYSIS:** "N_MM ≥ 5 threshold; N ≥ 10 eliminates crashes" | ❌ N=5 and N=10 were never simulated (grid is 1, 2, 4, 8, 16). SELL_SHOCK and VOLATILITY_SPIKE have 0 crashes in all 50 cells, and LIQUIDITY_FREEZE/PANIC show no threshold. The doc's matrix is shown 📄 next to the real heatmap. |
| B5 | Single-run resilience sweeps (N = 2, 5, 10 and test N = 1…20) | ⚠️ n=1; legacy/fixture |

The user-mandated pair (B4 "N≥5" vs B2 "N_crit=2") is always shown together with B1 and B3. The panel states that the
four studies differ in horizon, intensity, crash definition, and sample size (table in §1.4), so their thresholds are not
directly comparable.

### C. Recovery and the "phantom recovery" gap
| # | Claim | Status |
|---|---|---|
| C1 | Divergence gap (T_liq − T_price) per cell, with bootstrap CI: S3 0–9.0 ticks, S4 0–11.4 ticks | ⚠️ one S4 cell has a negative CI lower bound (−1.0), meaning liquidity recovered before price in some episodes |
| C2 | "PANIC gap 28–185 ticks" (SYSTEMIC), "30–150+" (IMPL_STATUS), "50–100+" (METHODOLOGY) | ❌ not present in any data file (I-11) |
| C3 | S3 recovery rates: `liquidity_recovery_rate` = 1.0 in all 40 cells; `price_recovery_rate` < 1 in 10 cells; `mean_price_rec_ticks` = 1.0 in all cells | ⚠️ in those 10 cells price is the side that failed to recover, the opposite of the phantom-recovery narrative (I-16) |
| C4 | L1–L5 cumulative depth across lifecycle stages (n=10). L5 mean: 2816 → 905 → 1180 → 259 → 651 | ✅ but skewed (pre-shock L1 mean 169.5 vs median 36), so the UI shows medians and IQR. The stage named "recovery" has the *lowest* depth (I-18) |

### D. Ablation — S4, MARKET_PANIC, intensity 2.5, n=5 per config
| # | Claim | Status |
|---|---|---|
| D1 | "Removing institutional sellers still gives 80% collapse, so quote withdrawal alone suffices" | ❌ as an interpretation. The values match the data, but Full and No-Institutional are identical in all 6 metrics, and the MARKET_PANIC shock itself contains a 5,000-share institutional dump, so the ablation never removes institutional selling (I-13) |
| D2 | No momentum traders: 5/5 collapse [0.566, 1], drawdown 11.48%. Saturated (N_MM=20): 1/5 [0.036, 0.624], drawdown 2.08% | ✅ values; n=5 CIs shown. Saturated has the *highest* depth depletion (99.72%) |
| D3 | Divergence gap 250 / 151 ticks in the ablation | ❌ 250 is a code placeholder, not a measurement (I-12). Not plotted as a gap |

### E. Econometrics — `statistical_analysis.json`. One non-crashing seed per regime, 99 returns each
Every econometrics view carries the banner: **"Computed on seed 3000, which did not crash in any regime."**
| # | Claim | Status |
|---|---|---|
| E1 | Kyle's λ per regime with SE, 95% CI, p (positive, 1.65e-5 to 4.78e-4) | ✅. LIQUIDITY_FREEZE p = 0.145 is not significant. `p = 0.0` (floating-point underflow) is displayed as "< 1e-15" |
| E2 | Amihud ratio per regime, 1.06e-8 to 5.07e-8 | ✅. The sweep columns are degenerate (I-20) |
| E3 | VPIN | ⚠️ mean 0.94–0.97 and max 1.0 in **every** regime including BASELINE, with the alert always True. Saturated and non-discriminating |
| E4 | VaR/CVaR at 95% and 99% | ⚠️ CVaR99 = VaR99 = max loss in every regime (one tail observation out of 99) |
| E5 | Critical slowing down as an early warning | ⚠️ `lead_time_ticks` = 0 and `early_warning_valid` = false everywhere. `bifurcation_risk` is driven by **post**-shock AR(1), so it is not a warning |
| E6 | Price-impact surface fit | ⚠️ R² 0.02–0.37, α 0.19–1.86. The RESULT_ANALYSIS claim "α = 0.5, R² = 1.0, square-root law" is ❌; only the test fixture produces that |
| E7 | Kyle's λ in the sweeps | ⚠️ negative in 40/40 (S3) and 64/64 (S4) rows, the opposite sign from E1 (I-19) |

### F. PPO market-making agent — S6
| # | Claim | Status |
|---|---|---|
| F1 | n = 200 matched episodes. Mean PnL: passive control **0 (HOLD every tick, PnL ≡ 0)**, rule-based −56.39, PPO 11.86. Welch t = 4.16 (p = 4.4e-5), paired t = 4.74, KS D = 0.17 (p = 0.006). Effect size: file `cohens_d` 0.336 is the paired d_z; pooled Cohen's d = 0.42. PPO vs 0: t = 2.58, p = 0.011 | ⚠️ modest. The rule-based baseline is a naive alternate-buy/sell heuristic and the control is passive, so the comparison is **not** a strong result |
| F2 | Per regime: BASELINE (p = 0.19) and VOLATILITY_SPIKE (p = 0.96) show no difference. SELL_SHOCK +7.9 (p = 2.7e-6). LIQUIDITY_FREEZE (+172) and PANIC (+160) gains come from the rule-based agent's large losses. PPO still loses in LIQUIDITY_FREEZE (mean −56.6, 22/40 episodes negative) and in 13/40 PANIC episodes | ✅ per-regime view is the default |
| F3 | Legacy summary: PPO 288 vs rule-based 173 vs no-action 0 (4 seeds, 100 evaluation episodes) | 📄 no raw episodes |
| F4 | RESULT_ANALYSIS: 8 seeds, 500 evaluation episodes, PPO −5.73, t = −111.57, KS 0.982, "8/8 converged" | ❌ matches neither summary file (I-24); training curves exist only as a PNG |

### G. Compute, scalability, and distribution
| # | Claim | Status |
|---|---|---|
| G1 | "GPU" speedup 0.551× / 0.380× / 1.195× at 1k / 10k / 100k agents. CPU 14.5M / 32.9M / 24.0M decisions/s; emulated tensor backend 8.0M / 12.5M / 28.6M | ✅ always with the badge **"CPU tensor emulation (device_type=cpu_tensor_emulated) — no CUDA used"**. One run per size; total runtimes 0.7–42 ms; the "D2H transfer" figure is a CPU memory copy |
| G2 | Phase 9: 100k agents, 515,213 orders in 3.845 s (133,989 orders/s), 619.41 MB; throughput falls from 184.6k orders/s at 1k agents | ✅ |
| G3 | Milestone 3 multi-worker "speedup" 0.97 / 1.02 / 1.03× | ⚠️ computed on simulation time only. On total runtime including communication overhead (101–216 ms) it is **0.49 / 0.43 / 0.31×**, i.e. multiprocessing is net slower (I-28) |
| G4 | Phase 13 population scaling: 73–88k matched orders/s, 103k–220k "decisions/s"; execution modes; 1M-agent feasibility | ⚠️ JSON differs from the doc (I-25). "Decisions/s" here means full-loop decisions, a different metric from G1's vectorized kernel (I-27). The 1M-agent run generated 740,592 orders and **matched none** |
| G5 | Distributed TCP execution | 📄 banner: **"Loopback 127.0.0.1, single machine — no multi-host run"** |
| G6 | README: ~6M LOB ops/s, 6,003,265 actions/s, 2,583,638 decisions/s, >30k env steps/s, >1,800 PPO steps/s | 📄 |
| G7 | Test-suite size | 📄 docs say 58, 62, and 63 (I-31). A static count finds 63 `def test_` functions in `tests/*.py` plus 4 C++ test sources; the suite was not executed in this audit |

---

## 3. Inconsistencies

IDs are stable: the claim registry and the Data Integrity view reference them.

### 3.1 Critical market-maker threshold
- **I-01** RESULT_ANALYSIS says "N_MM ≥ 5" on an 8×7 grid with 10 seeds (2,240 episodes). Its own CSV is a 5×5 grid with 5 seeds
  (500 episodes); N=5 and N=10 were never run; and the documented crash matrix (a monotone 1.00 → 0.00) does not appear in
  the data. SELL_SHOCK is 0.0 in all 25 cells. §7 also says the CSV has "224 configurations"; it has 100.
- **I-02** EXPERIMENTS, IMPLEMENTATION_STATUS, and the SYSTEMIC study state N_crit = 2 for SELL_SHOCK at 2.5. That value comes from
  **Phase 10** (S3, 1/5 vs 0/5, overlapping CIs). The SYSTEMIC (Phase 14) report presents it as its own result, yet Phase 14's
  CSV has 0/5 crashes at N=1.
- **I-03** The four studies disagree on SELL_SHOCK at N=1: S2 20/20, S3 1/5 (at 2.5), S4 0/5, S5 0/5 (all intensities). They use
  different horizons, intensities, and crash definitions (§1.4), so a single "N_crit" is not supported across setups.
- **I-04** EXPERIMENTS says "Market Panic (2.5): sub-critical collapse reaches 100%". In S3 the PANIC values at 2.5 are 0.8, 0.4,
  0.8, 1.0, 0.6 for N = 1…16; 100% occurs only at N=8.

### 3.2 SYSTEMIC_LIQUIDITY_COLLAPSE_STUDY.md (intensity-2.5 table) vs its own CSV
| Row | Doc | CSV |
|---|---|---|
| SELL_SHOCK N=1 | 20%, DD 2.15%, spread 32.40, depletion 92.1%, gap 2.4 | **0%**, DD 1.40%, spread 32.2, depletion 84.67%, gap 0.2 |
| SELL_SHOCK N=2 / 4 / 8 | DD 0.85 / 0.38 / 0.18; gap 1.2 / 0.4 / 0.2; depletion 89.4 / 85.1 / 79.6 | DD 0.47 / 0.29 / 0.16; gap 1.0 / 2.4 / 11.4; depletion 93.65 / 96.48 / 97.90 |
| LIQUIDITY_FREEZE N=1 | 100%, DD 12.85 | **20%**, DD 6.11 |
| LIQUIDITY_FREEZE N=3 | 60%, DD 8.91 | **40%**, DD 3.39 (8.91 is the N=4 value, where collapse is 100%) |
| LIQUIDITY_FREEZE N=8 | 40%, all metrics | match |
| LIQUIDITY_FREEZE N=12 | 60%, λ −0.00842 | 60% matches; λ is **−0.01019** |
| MARKET_PANIC N=1 | 100%, DD 18.24, spread $92.50, gap 185 | 100%, **DD 99.98**, spread **999999.0** (empty-book sentinel), gap 1.67 |
| MARKET_PANIC N=4 | 80%, DD 14.12, gap 110 | **40%**, DD 6.77, gap 5.5 |
| MARKET_PANIC N=16 | 20%, gap 28 | **40%**, gap 2.0 |
| §2 "PANIC 80% up to N=8" | | N=8 = **40%** |

- **I-10** The table above: 10 of the 11 doc rows differ from the cited CSV in at least one field. Only LIQUIDITY_FREEZE N=8 matches fully.
- **I-11** Phantom-recovery magnitudes (SYSTEMIC "28–185 ticks", IMPL_STATUS "30–150+", METHODOLOGY "50–100+") do not appear in any file.
  The largest cell mean is 11.4 (S4) / 9.0 (S3).
- **I-12** Ablation gaps of 250.0 come from `e["recovery_divergence_gap"] or 250.0` (`systemic_collapse_hardening.py`). Both
  "never recovered" (None) **and a real gap of 0** become 250 (= horizon − shock tick). 151.0 is a mean that mixes in these placeholders.
- **I-13** Ablation "No Institutional Sellers" removes only the background InstitutionalTrader agents. The MARKET_PANIC shock still
  sells 2000 × 2.5 = 5,000 shares under a synthetic institutional id (`MarketShock.cpp`). Full and No-Institutional are identical in all
  six metrics. The doc's conclusion ("proves quote withdrawal alone…") is therefore unsupported.
- **I-14** RESEARCH_METHODOLOGY and README describe LIQUIDITY_FREEZE as an "endogenous withdrawal of quotes by market makers responding
  to risk". In the engine it is an exogenous, mechanical cancellation of 80% of all resting orders at the shock tick.
- **I-15** The SYSTEMIC doc cites `systematic_crisis_manifest.json` as its reproducibility manifest. That manifest describes Phase 10
  (seeds 30000–30199, 200 episodes). Phase 14 (seeds 50000+ / 70000+) has no manifest.
- **I-16** In S3, `liquidity_recovery_rate` = 1.0 in every cell while `price_recovery_rate` drops to 0.6–0.8 in 10 cells, and
  `mean_price_rec_ticks` is exactly 1.0 in all 40 cells. This is a suspicious constant and contradicts "price recovers, liquidity lags".
- **I-17** Empty-book sentinels contaminate means: S4 PANIC N=1 at 2.5 has peak spread 999999.0 (DD 99.98%); S4 PANIC N=1 at 1.5 has
  mean peak spread 200087.6; S3 PANIC N=1 at 2.5 has 800005.0. The UI renders these as "book emptied (∞)" and excludes them from spread scales.
- **I-18** EXPERIMENTS lists `order_book_depth_snapshots.json` as a Phase 10 output. It was produced by `master_research_runner.py`
  (LIQUIDITY_FREEZE, 100 ticks, seeds 2000–2009), not by the 350-tick Phase 10 setup. Its "recovery" stage (t=65) has the lowest depth of all stages.

### 3.3 Econometrics
- **I-19** `mean_kyles_lambda` is negative in all 40 (S3) and 64 (S4) rows, while the per-regime λ (E1) is positive. METHODOLOGY's
  definition implies positive impact for buy flow, so the sweeps likely have inverted sign conventions.
- **I-20** `mean_amihud` is 0.0 in 39/40 (S3) and 62/64 (S4) rows. It is degenerate in the sweeps.
- **I-21** The econometric suite (E1–E6) runs on seed 3000, which did not crash in any regime, yet the docs present it as crisis evidence.
- **I-22** VPIN: RESULT_ANALYSIS gives mean 0.2973 and max 0.52 ("fluctuates 0.15–0.28 in baseline"). Every data file has a mean ≈ 0.94–0.97
  and a max of 1.0, including BASELINE.
- **I-23** Surface fit: RESULT_ANALYSIS gives λ = 0.020, α = 0.500, β = 0.250, R² = 1.0. Its own summary JSON gives λ = 0.000109,
  α = 0.150, β = −0.301, R² = 0.190. Only the test fixture yields α = 0.5 and R² = 1.0. RESULT_ANALYSIS's CVaR99 (0.00115) and max
  loss (0.00145) also differ from the JSON (0.00408 / 0.0473), as do max AR(1) (0.8159 vs 0.8196) and runtime (1,197.6 s vs 227.9 s).

### 3.4 PPO
- **I-24** RESULT_ANALYSIS vs `data/results/research/research_summary.json`:

  | Item | Doc | JSON |
  |---|---|---|
  | Seeds trained | 8 × 40,000 steps | 4 (the script's default is 25,000 steps each) |
  | Evaluation episodes | 500, and "N = 4,500" in §1 | 100 |
  | PPO PnL | −5.73 ± 3.25 | 288.16 ± 56.57 (aggregate 301.15) |
  | Welch t / KS D | −111.57 / 0.982 | 6.07 / 0.53 |

- **I-24b** IMPLEMENTATION_STATUS Milestone 6 reports p = 4.39e-5 and d = 0.3359 as "PPO superiority". Those match the
  research/results file, but the doc does not say the comparator is a naive heuristic, or that d is a paired d_z (the pooled d is 0.42).

### 3.5 Compute and scalability
- **I-25** COMPUTATIONAL_SCALABILITY_STUDY.md vs `comprehensive_scalability_study.json`. The JSON was regenerated on 2026-11-05 and the doc was not updated:

  | Item | Doc | JSON |
  |---|---|---|
  | 1k agents: runtime / orders/s / decisions/s | 0.122 s / 96,327.6 / 122,741.6 | 0.1462 / 80,493.6 / 102,565.7 |
  | 10k | 1.204 s / 92,569.0 / 124,613.9 | 1.2706 / 87,695.0 / 118,052.7 |
  | 50k | 3.828 s / 85,777.3 / 195,921.6 / 694.0 MB | 4.4962 / 73,030.9 / 166,807.9 / 692.56 |
  | 100k | 6.427 s / 78,483.0 / 233,388.5 / 998.9 MB | 6.8177 / 73,986.5 / 220,017.1 / 1003.63 |
  | Single process | 0.569 s, 55,563 orders, 97,649.8/s | 0.5808 s, 55,585, 95,709.7/s |
  | Multiprocessing, 2 workers | 1.057 s, 0.54×, 27% | 0.7537 s, 0.77×, 39% |
  | Batch, 4 markets | 0.069 s, 33×, 83% | 0.0525 s, 44.23×, efficiency **22.11** (i.e. 2211%, invalid) |
  | 1M agents | 1.3 ms alloc, 48.3 ms, 20.7M/s, 740,987 orders | 1.5 ms, 42.4 ms, 23.6M/s, 740,592 |

  Matched-order counts per population are identical in doc and JSON; only timings differ.
- **I-26** The batch-mode "speedup" compares 4,005 orders against 55,585 orders, which are different workloads. The UI shows throughput only.
- **I-27** "Decisions/s" means two different things: the Phase 13 full simulation loop (1.0e5–2.2e5/s) and the Phase 7 / 1M vectorized
  kernel (2.0e7–2.9e7/s). The doc header "78,483 to 184,599.6 orders/s" also mixes Phase 13 (15 ticks) with Phase 9 (10 ticks).
- **I-28** Milestone 3 "speedup ≈ 1.0" excludes communication overhead. On total runtime it is 0.49 / 0.43 / 0.31× for 2 / 4 / 8 workers.
- **I-29** GPU claims:
  - IMPL_STATUS Phase 7 says "10k agents: 1.17× GPU speedup (15.20M decisions/s)"; the data say **0.38×** and 12.48M/s.
  - It also says "D2H < 0.16 ms", but that figure is a CPU→CPU copy.
  - The IMPL_STATUS header says "26.07M decisions/s", a pre-audit figure. The audited values are 23.97M (CPU) and 28.64M (emulated).
  - README says "GPU-accelerated policy evaluation" and ARCHITECTURE says "GPU tensor registers", but no CUDA was ever used
    (`hardware_cuda_available = false`).
  - `comprehensive_scalability_study.json` lists the RTX 2000 under `hardware_environment`; it was present but unused.
  - The RNG is called "Philox-4x32" in ARCHITECTURE and the IMPL_STATUS Phase 7 file list, but "Philox-2x32" in VALIDATION and IMPL_STATUS Phase 7/12.

### 3.6 Cross-document and data hygiene
- **I-30** `scenario_results.csv` and `market_maker_population_results.csv` report `mean_recovery_time` with right-censored episodes
  counted as 60. For example, LIQUIDITY_FREEZE's 49.3 comes from 9 censored and 2 observed recoveries.
- **I-31** Test count: 58 (EXPERIMENTS; IMPL_STATUS Phase 11 row) vs 62 (VALIDATION; IMPL_STATUS header) vs 63 (IMPL_STATUS Phase 11
  body and global summary). The static count is 63 Python test functions.
- **I-32** IMPL_STATUS Milestone 1 defers cross-node clustering, while Phase 8 claims "Multi-Machine Distributed Simulation — COMPLETED".
  Only loopback was tested (VALIDATION §4.3).
- **I-33** IMPL_STATUS Milestone 4 says inconsistencies were "permanently resolved". That is contradicted by §3.1–3.5.
- **I-34** `scenario_results.csv` Wilson lower bound = 1.39e-17 (float noise); it is clamped to 0 for display.
- **I-35** `experiment_manifest.json` has empty `experiments` and `summary_metrics`, so provenance stops at file paths.
- **I-36** Duplicates: `statistical_analysis.json` ≡ `data/results/econometric_analysis.json`; `analytics_*` ≡ `test_unit_analytics_*`;
  `develop-help.md` ≡ `DEVELOP_HELP.md`.
- **I-37** README's command `cli.py analyze --telemetry-csv data/results/scenario_telemetry.csv --output-json data/results/econometric_analysis.json`
  does not describe how that output was produced. The file is a copy of the research-telemetry analysis; the analysis of that
  telemetry is `test_cli_econometrics.json`.
- **I-38** `research_summary.json` (research/results) uses population SD (ddof=0): rule-based SD 221.906 vs sample SD 222.463. The UI states the estimator.

---

## 4. Mandatory honesty requirements → UI mechanisms

| Requirement | Mechanism (enforced by Playwright tests) |
|---|---|
| GPU is CPU tensor emulation | `<EmulatedGpuBadge/>` is rendered by any component that shows a `gpu_*` field. The label text comes from JSON `gpu_execution_mode` / `note`. The string "GPU accelerated" may not appear without the badge |
| Distributed = loopback | `<LoopbackBanner/>` on every distribution or scaling view that mentions workers |
| PPO baseline is passive | `<PassiveBaselineNote/>`: control ≡ 0 by construction (HOLD). The default PPO view is per-regime with effect sizes, and is not titled as a "win" |
| Conflicting thresholds | The threshold view always renders the S2 / S3 / S4 / S5 setup cards, and RESULT_ANALYSIS's N≥5 next to the actual S5 heatmap |
| Small samples | `<ProportionWithCI/>` computes Wilson from (k, n), recovering k from p·n with an integer check, for every proportion. An "n = 5" chip appears when n < 30 |
| Documented-only numbers | `<DocumentedOnly source="…"/>` badge; such values come from a generated `documented_claims.json`, never from literals |
| Sentinels and censoring | Spreads ≥ 1e5 render as "book emptied (∞)". Recovery views show censored counts, not raw means |

## 5. Proposed architecture (for approval)

- **Export (Python, additive, read-only):** `tools/export_frontend_data.py` reads the raw files, validates them against pydantic
  schemas, and writes `frontend/public/data/*.json` plus `manifest.json` (path, sha256, row count, tier, generated_at, setup card). It
  also writes `claims.json` and `inconsistencies.json` from §2–3 with machine-checked values. Pytest asserts the recomputed numbers in this plan.
- **FastAPI (`api/`):** serves the same validated payloads (`/datasets`, `/datasets/{id}`, `/claims`, `/inconsistencies`). The UI
  falls back to the static JSON so it works offline.
- **Frontend (`frontend/`):** Vite + React 18 + TypeScript strict, Tailwind, Zustand (UI state), TanStack Query (data), zod schemas
  mirroring pydantic, visx for charts, Canvas for telemetry and depth, Framer Motion for transitions only.
- **One stats module** (`stats.ts`, mirrored by `api/stats.py`): Wilson, means, quantiles, censoring-aware summaries. Vitest checks it against the values above.
- **Views:** Overview · Crisis Regimes · MM Thresholds (four-study comparison) · Recovery & Depth · Ablation · Econometrics · PPO · Compute & Scale · Data Integrity (inconsistencies, setup cards, raw-file explorer).

### Phases
1. Export script + pydantic schemas + FastAPI + pytest (asserting the §2 numbers).
2. Frontend scaffold, typed data layer, stats lib, caveat components (Vitest).
3. Views.
4. Playwright end-to-end tests for the §4 guarantees.

Each phase ends with typecheck + lint + tests and one commit.

## 6. Decisions (confirmed 2026-11-20)
1. `legacy`-tier data (S5 heatmap, RESULT_ANALYSIS PPO summary) appears **only** in the threshold comparison and Data Integrity views.
2. The threshold view leads with **S2 (n=20)**. S3 (the documented N_crit=2, n=5) is shown as weaker corroboration, and S4 and S5 follow,
   each with its setup card.
3. `api/stats.py` (untracked, from an earlier session) is kept out of the Phase 0 commit and will be adopted in Phase 1.

---

## 7. Changes from revision 1
- **Corrected:** Amihud is zero in 39/40 and 62/64 sweep rows, not "all". Sentinel spreads also occur in S3 (800005.0) and S4
  at intensity 1.5. `research/figures/` exists and every manifest figure path resolves. In SYSTEMIC LIQUIDITY_FREEZE N=12, λ does
  *not* match. `cohens_d` is a paired d_z. Static test count is 63.
- **Added:** setup cards from the scripts (§1.4), including the different crash definitions (I-03); the ablation placeholder bug
  (I-12); the institutional dump inside the PANIC shock (I-13); exogenous LIQUIDITY_FREEZE (I-14); the missing Phase 14 manifest
  (I-15); the S3 recovery-rate anomaly (I-16); depth-snapshot provenance (I-18); econometrics on a non-crashing seed (I-21);
  censored recovery means (I-30); Milestone 3 total-runtime speedup (I-28); the 1M run matching no orders; README/CLI provenance
  (I-37); the absence of episode-level files for S3/S4; and the GPU CSV dropping its caveat fields.
