"""Ingest research/results and data/results into normalised, validated JSON.

    python api/ingest.py              # write frontend/public/data
    python api/ingest.py --check      # rebuild in memory, exit 1 if committed output is stale

Outputs (all validated against api/schemas.py before writing):
    <id>.json               one file per dataset: {id, row_schema, contract_version, rows[]}
    manifest.json           provenance for every dataset + every unexported source file
    reconciliation.json     cross-document discrepancies (see api/reconciliation.py)
    contract.schema.json    JSON Schema of the contract, used by the frontend drift tests

Ingest fails (non-zero exit, nothing written) on any raw-schema drift or integrity violation.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy import stats as sps

from api import schemas as S
from api.sources import (
    IntegrityError,
    SourceSchemaError,
    as_bool,
    as_bool01,
    as_float,
    as_int,
    count_csv_rows,
    file_digest,
    opt_float,
    read_csv,
    read_json,
)
from api.stats import close, infer_k, mean, median, population_sd, wilson_interval

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "frontend" / "public" / "data"
SCANNED_DIRS = ("research/results", "data/results")

SENTINEL_SPREAD = 1e5
WILSON_TOL = 1e-4
REGIMES = ("BASELINE", "SELL_SHOCK", "LIQUIDITY_FREEZE", "VOLATILITY_SPIKE", "MARKET_PANIC")

MASTER = "research/experiments/master_research_runner.py"
S3_SCRIPT = "python/scenarios/systematic_crisis_research.py"
S4_SCRIPT = "python/scenarios/systemic_collapse_hardening.py"
S5_SCRIPT = "python/scenarios/research_battery.py"

S1_EP = "research/results/scenario_raw_episodes.csv"
S1_AGG = "research/results/scenario_results.csv"
S2_EP = "research/results/market_maker_raw_episodes.csv"
S2_AGG = "research/results/market_maker_population_results.csv"
S3_JSON = "research/results/systematic_crisis_results.json"
S3_CSV = "research/results/systematic_crisis_results.csv"
S3_MANIFEST = "research/results/systematic_crisis_manifest.json"
S4_JSON = "research/results/systemic_liquidity_collapse_study.json"
S4_CSV = "research/results/systemic_liquidity_collapse_study.csv"
S5_EP = "data/results/research/phase_transition_raw_episodes.csv"
S5_AGG = "data/results/research/phase_transition_surface.csv"
S5_SUMMARY = "data/results/research/research_summary.json"
TELEM_S1 = "research/results/scenario_telemetry.csv"
TELEM_LEGACY = "data/results/scenario_telemetry.csv"
TELEM_FIXTURE = "data/results/test_1.0/scenario_telemetry.csv"
ECON_JSON = "research/results/statistical_analysis.json"
ECON_CSV = "research/results/econometric_results.csv"
DEPTH_CSV = "research/results/order_book_depth_snapshots.csv"
DEPTH_JSON = "research/results/order_book_depth_snapshots.json"
PPO_CSV = "research/results/ppo_evaluation_results.csv"
PPO_SUMMARY = "research/results/research_summary.json"
GPU_JSON = "research/results/gpu_acceleration_results.json"
GPU_CSV = "research/results/gpu_acceleration_results.csv"
P9_JSON = "research/results/scalability_results.json"
P9_CSV = "research/results/scalability_results.csv"
M3_JSON = "research/results/scalability_benchmark_results.json"
M3_CSV = "research/results/scalability_benchmark_results.csv"
P13_JSON = "research/results/comprehensive_scalability_study.json"
P13_CSV = "research/results/comprehensive_scalability_study.csv"
EXP_MANIFEST = "research/results/experiment_manifest.json"


# --------------------------------------------------------------------------- context


class Ctx:
    """Cached, provenance-tracking access to the repo."""

    def __init__(self, root: Path):
        self.root = root
        self._csv: dict[str, list[dict[str, str]]] = {}
        self._json: dict[str, Any] = {}
        self._digest: dict[str, tuple[str, int]] = {}
        self._git: dict[str, tuple[Optional[str], Optional[str]]] = {}
        self.consumed: set[str] = set()

    def csv(self, rel: str) -> list[dict[str, str]]:
        self.consumed.add(rel)
        if rel not in self._csv:
            self._csv[rel] = read_csv(self.root, rel)
        return self._csv[rel]

    def json(self, rel: str) -> Any:
        self.consumed.add(rel)
        if rel not in self._json:
            self._json[rel] = read_json(self.root, rel)
        return self._json[rel]

    def text(self, rel: str) -> str:
        path = self.root / rel
        if not path.is_file():
            raise SourceSchemaError(f"expected file is missing: {rel}")
        return path.read_text(encoding="utf-8")

    def digest(self, rel: str) -> tuple[str, int]:
        if rel not in self._digest:
            self._digest[rel] = file_digest(self.root / rel)
        return self._digest[rel]

    def git_last(self, rel: str) -> tuple[Optional[str], Optional[str]]:
        if rel not in self._git:
            out = _git(self.root, "log", "-1", "--format=%H %cI", "--", rel)
            parts = out.split() if out else []
            self._git[rel] = (parts[0], parts[1]) if len(parts) == 2 else (None, None)
        return self._git[rel]

    def script(self, rel: str, *must_match: str) -> str:
        """Return a generating-script path after checking it still contains the given patterns."""
        text = self.text(rel)
        for pat in must_match:
            if not re.search(pat, text):
                raise SourceSchemaError(
                    f"{rel}: expected code pattern not found ({pat!r}); the study setup "
                    "transcribed in api/ingest.py needs review"
                )
        return rel


def _git(root: Path, *args: str) -> Optional[str]:
    try:
        res = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout.strip() if res.returncode == 0 else None


# --------------------------------------------------------------------------- helpers


@dataclass
class Built:
    id: str
    title: str
    model: type[S.Strict]
    study: Optional[str]
    tier: str
    source: str
    source_rows: int
    rows: list[dict]
    script: Optional[str]
    cross_checks: list[tuple[str, str]] = field(default_factory=list)
    seed_range: Optional[dict] = None
    derived: list[tuple[str, str]] = field(default_factory=list)
    unavailable: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    embedded_timestamp: Optional[tuple[str, str]] = None


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise IntegrityError(msg)


def regime_of(value: str, where: str) -> str:
    if value not in REGIMES:
        raise SourceSchemaError(f"{where}: unknown regime {value!r}")
    return value


def k_of(p: float, n: int, where: str) -> int:
    try:
        return infer_k(p, n)
    except ValueError as exc:
        raise IntegrityError(f"{where}: {exc}") from exc


def snap01(x: float) -> float:
    if abs(x) < 1e-12:
        return 0.0
    if abs(x - 1.0) < 1e-12:
        return 1.0
    return x


def wilson(k: int, n: int, lo_file: Optional[float], hi_file: Optional[float], where: str):
    lo, hi = wilson_interval(k, n)
    if lo_file is None or hi_file is None:
        return lo, hi, "computed"
    if abs(lo_file - lo) > WILSON_TOL or abs(hi_file - hi) > WILSON_TOL:
        raise IntegrityError(
            f"{where}: Wilson CI in file [{lo_file}, {hi_file}] does not match "
            f"computed [{lo:.6f}, {hi:.6f}] for k={k}, n={n}"
        )
    return snap01(lo_file), snap01(hi_file), "file"


def group(rows: list[dict], *keys: str) -> dict[tuple, list[dict]]:
    out: dict[tuple, list[dict]] = {}
    for r in rows:
        out.setdefault(tuple(r[k] for k in keys), []).append(r)
    return out


def seed_range(seeds: list[int], source: str) -> dict:
    uniq = sorted(set(seeds))
    return {
        "min": uniq[0],
        "max": uniq[-1],
        "count": len(uniq),
        "contiguous": uniq[-1] - uniq[0] + 1 == len(uniq),
        "source": source,
    }


def same_table(json_rows: list[dict], csv_rows: list[dict[str, str]], where: str) -> None:
    """Every CSV cell must equal the corresponding JSON value (CSV may omit JSON fields)."""
    require(len(json_rows) == len(csv_rows), f"{where}: {len(json_rows)} JSON rows vs {len(csv_rows)} CSV rows")
    for i, (j, c) in enumerate(zip(json_rows, csv_rows)):
        for col, raw in c.items():
            require(col in j, f"{where}: CSV column {col!r} has no JSON counterpart")
            jv = j[col]
            if isinstance(jv, bool):
                ok = as_bool(raw) == jv
            elif isinstance(jv, (int, float)):
                ok = close(as_float(raw), float(jv))
            else:
                ok = raw == str(jv)
            require(ok, f"{where}: row {i} column {col!r}: CSV {raw!r} != JSON {jv!r}")


def sentinel_cell(mean_peak: Optional[float], n: int) -> bool:
    return mean_peak is not None and mean_peak * n >= SENTINEL_SPREAD


def s1s2_intensity(regime: str) -> float:
    return 0.0 if regime == "BASELINE" else 2.0


def critical_n(cells: list[tuple[int, float]]) -> Optional[int]:
    """Phase 10 rule (systematic_crisis_research.identify_critical_thresholds): first N_MM,
    in ascending order, whose collapse probability is <= 0.10."""
    for n_mm, p in sorted(cells):
        if p <= 0.10:
            return n_mm
    return None


def empty_cell_metrics() -> dict:
    return {
        "depth_depletion": None,
        "recovery_gap_ticks": None,
        "recovery_gap_ci_lo": None,
        "recovery_gap_ci_hi": None,
        **empty_recovery_split(),
        "kyle_lambda": None,
    }


RECOVERY_SPLIT = ["price_recovery_rate", "liquidity_recovery_rate", "price_recovery_ticks", "liquidity_recovery_ticks"]


def empty_recovery_split() -> dict:
    return dict.fromkeys(RECOVERY_SPLIT)


# --------------------------------------------------------------------------- S1 / S2


def _s1s2_episode(study: str, r: dict[str, str], n_mm: int, episode: Optional[int], where: str) -> dict:
    regime = regime_of(r["scenario"], where)
    crashed = as_bool(r["has_crashed"])
    censored = as_bool(r["right_censored"])
    rt = as_float(r["recovery_time"])
    require(crashed or (not censored and rt == 0), f"{where}: non-crashed episode has recovery data")
    require(not censored or rt == 60, f"{where}: censored episode recovery_time {rt} != cap 60")
    peak = as_float(r["max_spread"])
    return {
        "study": study,
        "regime": regime,
        "n_mm": n_mm,
        "intensity": s1s2_intensity(regime),
        "seed": as_int(r["seed"]),
        "episode": episode,
        "crashed": crashed,
        "max_drawdown": as_float(r["max_drawdown_percent"]),
        "peak_spread": peak,
        "peak_spread_sentinel": peak >= SENTINEL_SPREAD,
        "recovered": (not censored) if crashed else None,
        "recovery_ticks": rt if crashed and not censored else None,
        "right_censored": censored,
    }


S1S2_CRASH = r"has_crashed = any\(crash_active\) or \(mdd >= 5\.0\)"


def build_s1(ctx: Ctx) -> list[Built]:
    script = ctx.script(MASTER, r"market_duration=100", r"tick == 40 and shock_type >= 0",
                        r"shock_intensity = 2\.0 if shock_type >= 0 else 0\.0",
                        r"num_market_makers=5,")
    eps = [
        _s1s2_episode("S1", r, 5, as_int(r["episode"]), f"{S1_EP}:{i + 2}")
        for i, r in enumerate(ctx.csv(S1_EP))
    ]
    seeds = seed_range([e["seed"] for e in eps], "data")
    by = group(eps, "regime")
    cells = []
    for i, r in enumerate(ctx.csv(S1_AGG)):
        where = f"{S1_AGG}:{i + 2}"
        regime = regime_of(r["scenario"], where)
        e = by.get((regime,))
        require(e is not None, f"{where}: no episodes for {regime}")
        n = as_int(r["sample_size"])
        require(n == len(e), f"{where}: sample_size {n} != {len(e)} episodes")
        p = as_float(r["crash_probability"])
        k = k_of(p, n, where)
        require(k == sum(x["crashed"] for x in e), f"{where}: crash count differs from episodes")
        mdd = as_float(r["mean_max_drawdown"])
        require(close(mdd, mean([x["max_drawdown"] for x in e])), f"{where}: mean drawdown differs from episodes")
        lo, hi, src = wilson(k, n, as_float(r["wilson_ci_lower"]), as_float(r["wilson_ci_upper"]), where)
        cells.append({
            "study": "S1", "regime": regime, "n_mm": 5, "intensity": s1s2_intensity(regime),
            "n": n, "k": k, "collapse_prob": p, "wilson_lo": lo, "wilson_hi": hi, "wilson_source": src,
            "max_drawdown": mdd,
            "peak_spread": mean([x["peak_spread"] for x in e]),
            "peak_spread_sentinel": any(x["peak_spread_sentinel"] for x in e),
            **empty_cell_metrics(),
        })
    require(len(cells) == len(by), f"{S1_AGG}: {len(cells)} regimes vs {len(by)} in episodes")
    common = dict(study="S1", tier="primary", script=script, seed_range=seeds)
    return [
        Built("s1_scenario_episodes", "S1 scenario comparison: episodes", S.SweepEpisode,
              source=S1_EP, source_rows=len(eps), rows=eps, **common,
              derived=[("n_mm", "constant num_market_makers=5 in generating script"),
                       ("intensity", "constant 2.0 in generating script (0.0 for BASELINE: no shock injected)"),
                       ("recovery_ticks", "recovery_time when crashed and not right-censored, else null")]),
        Built("s1_scenario_cells", "S1 scenario comparison: per-regime cells", S.SweepCell,
              source=S1_AGG, source_rows=len(cells), rows=cells, **common,
              cross_checks=[(S1_EP, "n, k, collapse_prob and mean drawdown recomputed from episodes")],
              derived=[("peak_spread", "mean of per-episode max_spread from scenario_raw_episodes.csv")],
              unavailable=["depth_depletion", "recovery_gap_ticks", "kyle_lambda", *RECOVERY_SPLIT],
              caveats=["mean_recovery_time in the source file counts right-censored episodes as 60 ticks; not exported"]),
    ]


def build_s2(ctx: Ctx) -> list[Built]:
    script = ctx.script(MASTER, r"mm_counts = \[1, 2, 5, 10, 15, 20\]", S1S2_CRASH)
    eps = [
        _s1s2_episode("S2", r, as_int(r["num_market_makers"]), None, f"{S2_EP}:{i + 2}")
        for i, r in enumerate(ctx.csv(S2_EP))
    ]
    by = group(eps, "n_mm", "regime")
    cells = []
    for i, r in enumerate(ctx.csv(S2_AGG)):
        where = f"{S2_AGG}:{i + 2}"
        regime = regime_of(r["scenario"], where)
        n_mm = as_int(r["num_market_makers"])
        e = by.get((n_mm, regime))
        require(e is not None, f"{where}: no episodes for N_MM={n_mm} {regime}")
        n = as_int(r["sample_size"])
        require(n == len(e), f"{where}: sample_size {n} != {len(e)} episodes")
        p = as_float(r["crash_probability"])
        k = k_of(p, n, where)
        require(k == as_int(r["crash_count"]), f"{where}: crash_count != collapse_prob * n")
        require(k == sum(x["crashed"] for x in e), f"{where}: crash count differs from episodes")
        require(as_int(r["censored_crashes"]) == sum(bool(x["right_censored"]) for x in e),
                f"{where}: censored_crashes differs from episodes")
        mdd = as_float(r["mean_mdd"])
        require(close(mdd, mean([x["max_drawdown"] for x in e])), f"{where}: mean drawdown differs from episodes")
        lo, hi, src = wilson(k, n, as_float(r["wilson_ci_lower"]), as_float(r["wilson_ci_upper"]), where)
        cells.append({
            "study": "S2", "regime": regime, "n_mm": n_mm, "intensity": s1s2_intensity(regime),
            "n": n, "k": k, "collapse_prob": p, "wilson_lo": lo, "wilson_hi": hi, "wilson_source": src,
            "max_drawdown": mdd,
            "peak_spread": mean([x["peak_spread"] for x in e]),
            "peak_spread_sentinel": any(x["peak_spread_sentinel"] for x in e),
            **empty_cell_metrics(),
        })
    require(len(cells) == len(by), f"{S2_AGG}: {len(cells)} cells vs {len(by)} in episodes")
    common = dict(study="S2", tier="primary", script=script,
                  seed_range=seed_range([e["seed"] for e in eps], "data"))
    return [
        Built("s2_mm_population_episodes", "S2 market-maker population sweep: episodes", S.SweepEpisode,
              source=S2_EP, source_rows=len(eps), rows=eps, **common,
              derived=[("intensity", "constant 2.0 in generating script (0.0 for BASELINE: no shock injected)"),
                       ("recovery_ticks", "recovery_time when crashed and not right-censored, else null")],
              unavailable=["episode"]),
        Built("s2_mm_population_cells", "S2 market-maker population sweep: cells", S.SweepCell,
              source=S2_AGG, source_rows=len(cells), rows=cells, **common,
              cross_checks=[(S2_EP, "n, k, censored count and mean drawdown recomputed from episodes")],
              derived=[("peak_spread", "mean of per-episode max_spread from market_maker_raw_episodes.csv")],
              unavailable=["depth_depletion", "recovery_gap_ticks", "kyle_lambda", *RECOVERY_SPLIT],
              caveats=["mean_recovery_time in the source file counts right-censored episodes as 60 ticks; not exported"]),
    ]


# --------------------------------------------------------------------------- S3 / S4


def _sweep_cell(study: str, raw: Any, drawdown: float, where: str, split: Optional[dict] = None) -> dict:
    regime = regime_of(raw.scenario, where)
    n = raw.sample_size
    k = k_of(raw.collapse_prob, n, where)
    lo, hi, src = wilson(k, n, raw.collapse_ci_lower, raw.collapse_ci_upper, where)
    return {
        **(split or empty_recovery_split()),
        "study": study, "regime": regime, "n_mm": raw.num_market_makers, "intensity": raw.shock_intensity,
        "n": n, "k": k, "collapse_prob": raw.collapse_prob, "wilson_lo": lo, "wilson_hi": hi,
        "wilson_source": src,
        "max_drawdown": drawdown,
        "peak_spread": raw.mean_peak_spread,
        "peak_spread_sentinel": sentinel_cell(raw.mean_peak_spread, n),
        "depth_depletion": raw.mean_depth_depletion_pct,
        "recovery_gap_ticks": raw.mean_recovery_divergence_gap,
        "recovery_gap_ci_lo": raw.gap_ci_lower,
        "recovery_gap_ci_hi": raw.gap_ci_upper,
        "kyle_lambda": raw.mean_kyles_lambda,
    }


SWEEP_CAVEATS = [
    "No episode-level file exists; only k/n and Wilson consistency can be checked",
    "kyle_lambda is negative in every sweep row, the opposite sign of the per-regime estimate (I-19)",
    "peak_spread means include the 999999 empty-book sentinel where peak_spread_sentinel is true (I-17)",
]


def build_s3(ctx: Ctx) -> list[Built]:
    script = ctx.script(S3_SCRIPT, r"market_duration=350,\s*shock_tick=100",
                        r"collapse_triggered=collapse_detected or \(recovery_metrics\.max_drawdown_pct >= 2\.0 and spread_expansion >= 3\.0\)")
    raw = ctx.json(S3_JSON)
    same_table([s.model_dump() for s in raw.summaries], ctx.csv(S3_CSV), S3_CSV)
    cells = [_sweep_cell("S3", s, s.mean_max_drawdown_pct, f"{S3_JSON}#summaries[{i}]", split={
                 "price_recovery_rate": s.price_recovery_rate,
                 "liquidity_recovery_rate": s.liquidity_recovery_rate,
                 "price_recovery_ticks": s.mean_price_rec_ticks,
                 "liquidity_recovery_ticks": s.mean_liq_rec_ticks,
             }) for i, s in enumerate(raw.summaries)]
    split_gap = [abs(c["liquidity_recovery_ticks"] - c["price_recovery_ticks"] - c["recovery_gap_ticks"])
                 for c in cells if None not in (c["liquidity_recovery_ticks"], c["price_recovery_ticks"],
                                                c["recovery_gap_ticks"])]
    split_caveat = (
        [f"recovery_gap_ticks averages only episodes where both price and liquidity recovered, so it can differ "
         f"from liquidity_recovery_ticks - price_recovery_ticks (by up to {max(split_gap):g} ticks here)"]
        if split_gap and max(split_gap) > 1e-9 else [])
    require(raw.meta.total_summaries == len(cells), f"{S3_JSON}: meta.total_summaries mismatch")
    require(raw.meta.total_episodes == sum(c["n"] for c in cells), f"{S3_JSON}: meta.total_episodes mismatch")

    for key, thr in raw.critical_thresholds.items():
        sc, _, inten = key.partition("_int_")
        pts = [(c["n_mm"], c["collapse_prob"]) for c in cells
               if c["regime"] == sc and str(c["intensity"]) == inten]
        require(bool(pts), f"{S3_JSON}: critical_thresholds key {key} has no cells")
        require(critical_n(pts) == thr.critical_mm_threshold,
                f"{S3_JSON}: critical_thresholds[{key}] = {thr.critical_mm_threshold}, rule gives {critical_n(pts)}")

    man = ctx.json(S3_MANIFEST)
    require(man.total_episodes == raw.meta.total_episodes, f"{S3_MANIFEST}: total_episodes disagrees with results")
    lo_seed, hi_seed = man.seed_range
    seeds = {"min": lo_seed, "max": hi_seed, "count": man.total_episodes,
             "contiguous": hi_seed - lo_seed + 1 == man.total_episodes, "source": S3_MANIFEST}
    return [Built(
        "s3_systematic_crisis_cells", "S3 Phase 10 systematic crisis sweep: cells", S.SweepCell,
        study="S3", tier="primary", source=S3_JSON, source_rows=len(cells), rows=cells, script=script,
        cross_checks=[(S3_CSV, "CSV identical to JSON summaries"),
                      (S3_JSON, "critical_thresholds reproduced by the first-N with p<=0.10 rule"),
                      (S3_MANIFEST, "total_episodes matches")],
        derived=[("price_recovery_ticks, liquidity_recovery_ticks",
                  "mean_price_rec_ticks / mean_liq_rec_ticks: mean ticks after the shock, over recovered episodes")],
        seed_range=seeds, caveats=SWEEP_CAVEATS + split_caveat,
        embedded_timestamp=(raw.meta.generated_at, f"{S3_JSON}#meta.generated_at"),
    )]


def build_s4(ctx: Ctx) -> list[Built]:
    script = ctx.script(S4_SCRIPT, r"market_duration=350,\s*shock_tick=100",
                        r"crashes > 0 or \(recovery\.max_drawdown_pct >= 2\.0 and spread_expansion >= 3\.0\)",
                        r"seed=50000 \+ run_count")
    raw = ctx.json(S4_JSON)
    same_table([s.model_dump() for s in raw.sweep_results], ctx.csv(S4_CSV), S4_CSV)
    cells = [_sweep_cell("S4", s, s.mean_drawdown_pct, f"{S4_JSON}#sweep_results[{i}]")
             for i, s in enumerate(raw.sweep_results)]
    require(raw.total_sweep_configurations == len(cells), f"{S4_JSON}: total_sweep_configurations mismatch")
    total = sum(c["n"] for c in cells)
    ts = (raw.timestamp, f"{S4_JSON}#timestamp")

    code = ctx.text(S4_SCRIPT)
    body = code.split("def run_scientific_ablation_study", 1)[-1].split("\ndef ", 1)[0]
    cfgs = re.findall(r'"(\w+)":\s*\{"mm":\s*(\d+),\s*"inst":\s*(\d+),\s*"mom":\s*(\d+)\}', body)
    n_match = re.search(r"run_scientific_ablation_study\(seeds_per_config=(\d+)\)", code)
    sc_match = re.search(r'scenario="(\w+)"', body)
    int_match = re.search(r"shock_intensity=([\d.]+)", body)
    seed_match = re.search(r"seed=(\d+) \+ s\b", body)
    if not (cfgs and n_match and sc_match and int_match and seed_match):
        raise SourceSchemaError(f"{S4_SCRIPT}: ablation configuration no longer parseable")
    placeholder = re.search(r'e\["recovery_divergence_gap"\] or ([\d.]+)', body)
    n_abl = int(n_match.group(1))
    by_name = {name: (int(mm), int(inst), int(mom)) for name, mm, inst, mom in cfgs}
    require(set(by_name) == set(raw.ablation_study),
            f"{S4_JSON}: ablation configs {sorted(raw.ablation_study)} != script {sorted(by_name)}")
    abl = []
    for name, a in raw.ablation_study.items():
        where = f"{S4_JSON}#ablation_study.{name}"
        k = k_of(a.collapse_prob, n_abl, where)
        lo, hi, src = wilson(k, n_abl, a.collapse_ci[0], a.collapse_ci[1], where)
        mm, inst, mom = by_name[name]
        abl.append({
            "study": "S4", "config": name,
            "label": name.removeprefix("Ablation_").replace("_", " "),
            "regime": regime_of(sc_match.group(1), where), "intensity": float(int_match.group(1)),
            "n_mm": mm, "n_institutional": inst, "n_momentum": mom,
            "n": n_abl, "k": k, "collapse_prob": a.collapse_prob,
            "wilson_lo": lo, "wilson_hi": hi, "wilson_source": src,
            "max_drawdown": a.mean_drawdown_pct, "spread_expansion": a.mean_spread_expansion,
            "depth_depletion": a.mean_depth_depletion_pct,
            "recovery_gap_reported": a.mean_divergence_gap,
            "recovery_gap_reliable": placeholder is None,
        })
    abl_seed0 = int(seed_match.group(1))
    abl_caveats = [
        "MARKET_PANIC itself places a 2000 x intensity institutional market sell (MarketShock.cpp), so "
        "'No Institutional Sellers' removes only background institutional agents (I-13)",
    ]
    if placeholder:
        abl_caveats.append(
            f"recovery_gap_reported substitutes {placeholder.group(1)} for both 'never recovered' and a real "
            "gap of 0 (`or {0}` in {1}); it is not a measurement (I-12)".format(placeholder.group(1), S4_SCRIPT))
    return [
        Built("s4_systemic_collapse_cells", "S4 Phase 14 systemic collapse sweep: cells", S.SweepCell,
              study="S4", tier="primary", source=S4_JSON, source_rows=len(cells), rows=cells, script=script,
              cross_checks=[(S4_CSV, "CSV identical to JSON sweep_results")],
              seed_range={"min": 50000, "max": 50000 + total - 1, "count": total, "contiguous": True,
                          "source": f"{S4_SCRIPT} (seed=50000 + run_count; no run manifest exists)"},
              unavailable=list(RECOVERY_SPLIT),
              caveats=SWEEP_CAVEATS + ["No reproducibility manifest exists for Phase 14 (I-15)"],
              embedded_timestamp=ts),
        Built("s4_ablation", "S4 Phase 14 ablation study", S.AblationRow,
              study="S4", tier="primary", source=S4_JSON, source_rows=len(abl), rows=abl, script=script,
              seed_range={"min": abl_seed0, "max": abl_seed0 + n_abl - 1, "count": n_abl, "contiguous": True,
                          "source": f"{S4_SCRIPT} (seed={abl_seed0} + s, same seeds reused for every config)"},
              derived=[("n, regime, intensity, n_mm, n_institutional, n_momentum",
                        f"parsed from run_scientific_ablation_study in {S4_SCRIPT}"),
                       ("recovery_gap_reliable", "false when the script substitutes a placeholder for missing gaps")],
              caveats=abl_caveats, embedded_timestamp=ts),
    ]


# --------------------------------------------------------------------------- S5 (legacy)


def build_s5(ctx: Ctx) -> list[Built]:
    script = ctx.script(S5_SCRIPT, r"market_duration=1000", r"shock_tick = 300", r"episode_seed = 20000 \+ run_idx")
    eps = []
    for i, r in enumerate(ctx.csv(S5_EP)):
        where = f"{S5_EP}:{i + 2}"
        peak = as_float(r["peak_spread"])
        eps.append({
            "study": "S5", "regime": regime_of(r["scenario"], where),
            "n_mm": as_int(r["market_makers"]), "intensity": as_float(r["shock_intensity"]),
            "seed": as_int(r["seed"]), "episode": as_int(r["episode_id"]),
            "crashed": as_bool01(r["crash_triggered"]),
            "max_drawdown": None, "peak_spread": peak, "peak_spread_sentinel": peak >= SENTINEL_SPREAD,
            "recovered": as_bool(r["recovered"]), "recovery_ticks": opt_float(r["recovery_ticks"]),
            "right_censored": None,
        })
    by = group(eps, "regime", "n_mm", "intensity")
    cells = []
    for i, r in enumerate(ctx.csv(S5_AGG)):
        where = f"{S5_AGG}:{i + 2}"
        key = (regime_of(r["scenario"], where), as_int(r["market_makers"]), as_float(r["shock_intensity"]))
        e = by.get(key)
        require(e is not None, f"{where}: no episodes for {key}")
        n = as_int(r["valid_episodes"])
        require(n == len(e), f"{where}: valid_episodes {n} != {len(e)} episodes")
        p = as_float(r["crash_probability"])
        k = k_of(p, n, where)
        require(k == as_int(r["crash_count"]), f"{where}: crash_count != crash_probability * n")
        require(k == sum(x["crashed"] for x in e), f"{where}: crash count differs from episodes")
        require(as_int(r["recovery_count"]) == sum(bool(x["recovered"]) for x in e),
                f"{where}: recovery_count differs from episodes")
        peak = as_float(r["mean_peak_spread"])
        require(close(peak, mean([x["peak_spread"] for x in e])), f"{where}: mean_peak_spread differs from episodes")
        lo, hi, src = wilson(k, n, as_float(r["ci_lower_95"]), as_float(r["ci_upper_95"]), where)
        cells.append({
            "study": "S5", "regime": key[0], "n_mm": key[1], "intensity": key[2],
            "n": n, "k": k, "collapse_prob": p, "wilson_lo": lo, "wilson_hi": hi, "wilson_source": src,
            "max_drawdown": None, "peak_spread": peak,
            "peak_spread_sentinel": any(x["peak_spread_sentinel"] for x in e),
            **empty_cell_metrics(),
        })
    require(len(cells) == len(by), f"{S5_AGG}: {len(cells)} cells vs {len(by)} in episodes")
    common = dict(study="S5", tier="legacy", script=script,
                  seed_range=seed_range([e["seed"] for e in eps], "data"))
    caveat = "Legacy RESULT_ANALYSIS battery; its documented grid (N_MM 1-20, 2,240 episodes) differs from this file (I-01)"
    return [
        Built("s5_phase_transition_episodes", "S5 research battery phase sweep: episodes (legacy)", S.SweepEpisode,
              source=S5_EP, source_rows=len(eps), rows=eps, **common,
              unavailable=["max_drawdown", "right_censored"], caveats=[caveat, "Crash = engine crash flag only"]),
        Built("s5_phase_transition_cells", "S5 research battery phase sweep: cells (legacy)", S.SweepCell,
              source=S5_AGG, source_rows=len(cells), rows=cells, **common,
              cross_checks=[(S5_EP, "n, k, recovery count and mean peak spread recomputed from episodes")],
              unavailable=["max_drawdown", "depth_depletion", "recovery_gap_ticks", "kyle_lambda", *RECOVERY_SPLIT],
              caveats=[caveat]),
    ]


# --------------------------------------------------------------------------- telemetry


DEPTH_FIELDS = [f"{side}_depth_l{i}" for side in ("bid", "ask") for i in range(1, 6)]


def _telemetry(ctx: Ctx, rel: str) -> list[dict]:
    rows = []
    for i, r in enumerate(ctx.csv(rel)):
        where = f"{rel}:{i + 2}"
        mid = as_float(r["price"])
        spread = as_float(r["spread"])
        empty = spread >= SENTINEL_SPREAD
        row = {
            "regime": regime_of(r["scenario"], where), "tick": as_int(r["tick"]), "mid": mid,
            "bid": None if empty else mid - spread / 2, "ask": None if empty else mid + spread / 2,
            "spread": spread, "book_empty": empty,
            **{f: None for f in DEPTH_FIELDS},
            "liquidity_index": as_float(r["liquidity_index"]), "crash_flag": as_bool(r["is_crash"]),
            "volume": as_int(r["volume"]), "total_trades": as_int(r["total_trades"]),
            "inventory": as_int(r["inventory"]) if "inventory" in r else None,
            "pnl": as_float(r["pnl"]) if "pnl" in r else None,
            "action": as_int(r["action"]) if "action" in r else None,
        }
        rows.append(row)
    return rows


TELEMETRY_DERIVED = [("bid", "mid - spread/2 (null when the book is empty)"),
                     ("ask", "mid + spread/2 (null when the book is empty)"),
                     ("mid", "source column 'price', which the generating script records as env mid_price / 100")]


def build_telemetry(ctx: Ctx, s1_episodes: list[dict]) -> list[Built]:
    s1 = _telemetry(ctx, TELEM_S1)
    ep0 = {(e["regime"]): e for e in s1_episodes if e["seed"] == 3000}
    raw_eps = {r["scenario"]: r for r in ctx.csv(S1_EP) if r["seed"] == "3000"}
    for regime, ticks in group(s1, "regime").items():
        last = max(ticks, key=lambda t: t["tick"])
        src = raw_eps.get(regime[0])
        require(src is not None and ep0.get(regime[0]) is not None, f"{TELEM_S1}: no S1 seed-3000 episode for {regime[0]}")
        require(close(last["mid"], as_float(src["final_price"])),
                f"{TELEM_S1}: {regime[0]} final mid {last['mid']} != seed 3000 final_price {src['final_price']}")
        require(last["total_trades"] == as_int(src["total_trades"]),
                f"{TELEM_S1}: {regime[0]} total_trades differs from seed 3000 episode")
    unavailable = DEPTH_FIELDS + ["inventory", "pnl", "action"]
    s1_crashed = sorted(e["regime"] for e in ep0.values() if e["crashed"])
    return [
        Built("telemetry_s1_seed3000", "S1 tick telemetry, seed 3000 (illustrative)", S.TickTelemetry,
              study="S1", tier="primary", source=TELEM_S1, source_rows=len(s1), rows=s1,
              script=ctx.script(MASTER, r"if ep == 0: # Save first matched seed"),
              cross_checks=[(S1_EP, "final mid and total_trades match the seed-3000 episode in every regime")],
              seed_range={"min": 3000, "max": 3000, "count": 1, "contiguous": True,
                          "source": f"data (matched to the seed-3000 rows of {S1_EP})"},
              derived=TELEMETRY_DERIVED, unavailable=unavailable,
              caveats=[f"Seed 3000 crashed in: {', '.join(s1_crashed) if s1_crashed else 'no regime'}",
                       "Per-level book depth is not recorded in any telemetry file"]),
        Built("telemetry_legacy_i1_8", "Legacy single-run telemetry, intensity 1.8, RL agent", S.TickTelemetry,
              study=None, tier="legacy", source=TELEM_LEGACY, source_rows=count_csv_rows(ctx.root / TELEM_LEGACY),
              rows=_telemetry(ctx, TELEM_LEGACY), script=ctx.script("python/scenarios/scenario_runner.py"),
              derived=TELEMETRY_DERIVED, unavailable=DEPTH_FIELDS,
              caveats=["One run per regime (n=1); seed not recorded"]),
        Built("telemetry_fixture_i2_5", "Test fixture telemetry, intensity 2.5", S.TickTelemetry,
              study=None, tier="fixture", source=TELEM_FIXTURE, source_rows=count_csv_rows(ctx.root / TELEM_FIXTURE),
              rows=_telemetry(ctx, TELEM_FIXTURE), script=ctx.script("python/scenarios/run_test_1_0.py"),
              derived=TELEMETRY_DERIVED, unavailable=DEPTH_FIELDS,
              caveats=["Test fixture; one run per regime; seed not recorded"]),
    ]


# --------------------------------------------------------------------------- econometrics


def build_econometrics(ctx: Ctx, s1_episodes: list[dict]) -> list[Built]:
    raw = ctx.json(ECON_JSON)
    seed3000 = {e["regime"]: e for e in s1_episodes if e["seed"] == 3000}
    csv_by = {r["scenario"]: r for r in ctx.csv(ECON_CSV)}
    require(set(csv_by) == set(raw), f"{ECON_CSV}: regimes differ from {ECON_JSON}")
    rows = []
    for regime, e in raw.items():
        where = f"{ECON_JSON}#{regime}"
        regime_of(regime, where)
        dd, k, csd, sf, tr, v = (e.canonical_drawdown, e.kyles_lambda, e.critical_slowing_down,
                                 e.price_impact_surface, e.tail_risk, e.vpin)
        c = csv_by[regime]
        pairs = [
            ("max_drawdown_percent", dd.max_drawdown_percent), ("kyle_lambda", k.lambda_coeff),
            ("kyle_t_stat", k.t_statistic), ("kyle_p_val", k.p_value), ("kyle_r2", k.r_squared),
            ("amihud_ratio", e.amihud_illiquidity.amihud_ratio), ("mean_vpin", v.mean_vpin),
            ("max_vpin", v.max_vpin), ("csd_max_ar1", csd.max_ar1), ("csd_pre_shock_ar1", csd.pre_shock_max_ar1),
            ("csd_lead_time_ticks", csd.lead_time_ticks), ("surface_lambda", sf.lambda_coeff),
            ("surface_alpha", sf.alpha_power), ("surface_beta", sf.beta_power), ("surface_r2", sf.r_squared),
            ("var_95", tr.var_95), ("var_99", tr.var_99), ("cvar_95", tr.cvar_95), ("cvar_99", tr.cvar_99),
        ]
        for col, val in pairs:
            require(close(as_float(c[col]), float(val)), f"{ECON_CSV}: {regime}.{col} != {ECON_JSON}")
        require(as_bool(c["vpin_alert"]) == v.toxicity_alert and as_bool(c["csd_bifurcation_risk"]) == csd.bifurcation_risk
                and c["surface_status"] == sf.status, f"{ECON_CSV}: {regime} flags differ from {ECON_JSON}")
        ep = seed3000.get(regime)
        from_seed = ep is not None and close(ep["max_drawdown"], dd.max_drawdown_percent)
        rows.append({
            "regime": regime, "source_seed": 3000 if from_seed else None,
            "seed_crashed": ep["crashed"] if from_seed else None,
            "max_drawdown": dd.max_drawdown_percent, "drawdown_censored": dd.is_censored,
            "drawdown_series": list(dd.drawdown_series),
            "kyle_lambda": k.lambda_coeff, "kyle_se": k.standard_error, "kyle_t": k.t_statistic,
            "kyle_p": k.p_value, "kyle_r2": k.r_squared, "kyle_ci_lo": k.confidence_interval_95[0],
            "kyle_ci_hi": k.confidence_interval_95[1], "kyle_n": k.sample_size,
            "amihud_ratio": e.amihud_illiquidity.amihud_ratio, "amihud_median": e.amihud_illiquidity.median_illiq,
            "amihud_n": e.amihud_illiquidity.sample_size,
            "vpin_mean": v.mean_vpin, "vpin_max": v.max_vpin, "vpin_alert": v.toxicity_alert,
            "var_95": tr.var_95, "var_99": tr.var_99, "cvar_95": tr.cvar_95, "cvar_99": tr.cvar_99,
            "max_loss": tr.max_loss, "downside_deviation": tr.downside_deviation,
            "csd_max_ar1": csd.max_ar1, "csd_final_ar1": csd.final_ar1,
            "csd_pre_shock_max_ar1": csd.pre_shock_max_ar1, "csd_post_shock_max_ar1": csd.post_shock_max_ar1,
            "csd_lead_time_ticks": csd.lead_time_ticks, "csd_bifurcation_risk": csd.bifurcation_risk,
            "csd_early_warning_valid": csd.early_warning_valid,
            "surface_lambda": sf.lambda_coeff, "surface_alpha": sf.alpha_power, "surface_beta": sf.beta_power,
            "surface_r2": sf.r_squared, "surface_n": sf.sample_size, "surface_residual_sd": sf.residual_std,
            "surface_status": sf.status,
        })
    crashed = [r["regime"] for r in rows if r["seed_crashed"]]
    return [Built(
        "econometrics_s1_seed3000", "Econometric suite per regime (S1 telemetry, seed 3000)", S.EconometricsSummary,
        study="S1", tier="primary", source=ECON_JSON, source_rows=len(rows), rows=rows,
        script=ctx.script(MASTER, r"run_full_econometric_suite\(csv_path=telemetry_csv"),
        cross_checks=[(ECON_CSV, "flattened CSV identical to JSON"),
                      (S1_EP, "max drawdown equals the seed-3000 episode in every regime (source_seed)")],
        seed_range={"min": 3000, "max": 3000, "count": 1, "contiguous": True,
                    "source": f"data (drawdown matched to the seed-3000 rows of {S1_EP})"},
        derived=[("source_seed, seed_crashed", "matched to S1 episodes by identical max drawdown")],
        caveats=[f"Computed on a single seed that crashed in: {', '.join(crashed) if crashed else 'no regime'} (I-21)",
                 "VPIN is saturated (mean 0.94-0.97, max 1.0) in every regime including BASELINE",
                 "kyle_p of 0.0 is floating-point underflow, i.e. < 1e-15"],
    )]


# --------------------------------------------------------------------------- depth snapshots


def depth_setup(ctx: Ctx) -> tuple[str, float, int]:
    """Regime, intensity and shock tick of the depth experiment, read from its generating function."""
    code = ctx.text(MASTER)
    smap = re.search(r"SCENARIO_MAP = \{([^}]*)\}", code)
    body = code.split("def run_order_book_depth_experiment", 1)[-1].split("\ndef ", 1)[0]
    shock = re.search(r"if tick == (\d+):\s*\n\s*env\.inject_shock\(shock_type=(-?\d+), intensity=([\d.]+)\)", body)
    if not (smap and shock):
        raise SourceSchemaError(f"{MASTER}: depth experiment shock no longer parseable")
    by_code = {int(v): k for k, v in re.findall(r'"(\w+)":\s*(-?\d+)', smap.group(1))}
    shock_type = int(shock.group(2))
    if shock_type not in by_code:
        raise SourceSchemaError(f"{MASTER}: shock_type {shock_type} not in SCENARIO_MAP")
    return regime_of(by_code[shock_type], MASTER), float(shock.group(3)), int(shock.group(1))


def build_depth(ctx: Ctx) -> list[Built]:
    regime, intensity, shock_tick = depth_setup(ctx)
    rows = []
    for i, r in enumerate(ctx.csv(DEPTH_CSV)):
        where = f"{DEPTH_CSV}:{i + 2}"
        stage = r["stage"]
        if stage not in ("pre_shock", "shock_onset", "crisis_freeze", "recovery", "post_shock"):
            raise SourceSchemaError(f"{where}: unknown stage {stage!r}")
        rows.append({
            "episode": as_int(r["episode"]), "seed": as_int(r["seed"]), "tick": as_int(r["tick"]),
            "regime": regime, "intensity": intensity, "shock_tick": shock_tick,
            "stage": stage, "level": as_int(r["level"]),
            "bid_depth": as_float(r["bid_depth_level"]), "ask_depth": as_float(r["ask_depth_level"]),
            "cum_bid_depth": as_float(r["cum_bid_depth"]), "cum_ask_depth": as_float(r["cum_ask_depth"]),
            "cum_total_depth": as_float(r["cum_total_depth"]),
        })
    agg = ctx.json(DEPTH_JSON)
    by = group(rows, "stage", "level")
    require({s for s, _ in by} == set(agg), f"{DEPTH_JSON}: stages differ from CSV")
    for stage, st in agg.items():
        for lvl in range(1, 6):
            xs = [r["cum_total_depth"] for r in by[(stage, lvl)]]
            require(close(st.mean[lvl - 1], mean(xs)) and close(st.std[lvl - 1], population_sd(xs))
                    and close(st.median[lvl - 1], median(xs)),
                    f"{DEPTH_JSON}: {stage} L{lvl} aggregates differ from CSV cum_total_depth")
    return [Built(
        "depth_snapshots", f"Order-book depth L1-L5 at lifecycle stages ({regime}, intensity {intensity:g})",
        S.DepthSnapshotRow, study=None, tier="primary", source=DEPTH_CSV, source_rows=len(rows), rows=rows,
        script=ctx.script(MASTER, r"def run_order_book_depth_experiment"),
        derived=[("regime, intensity, shock_tick",
                  f"inject_shock call in run_order_book_depth_experiment, shock_type mapped via SCENARIO_MAP ({MASTER})")],
        cross_checks=[(DEPTH_JSON, "per-stage mean / population SD / median of cum_total_depth reproduced")],
        seed_range=seed_range([r["seed"] for r in rows], "data"),
        caveats=["Distribution is skewed (pre-shock L1 mean 169.5 vs median 36); prefer medians",
                 "The stage named 'recovery' (t=65) has the lowest depth of all stages (I-18)"],
    )]


# --------------------------------------------------------------------------- PPO


def _ppo_arrays(rows: list[dict]):
    ctrl = np.array([r["control_pnl"] for r in rows])
    rule = np.array([r["rule_pnl"] for r in rows])
    ppo = np.array([r["ppo_pnl"] for r in rows])
    return ctrl, rule, ppo


def _ppo_stats(rows: list[dict], ddof: int) -> dict:
    ctrl, rule, ppo = _ppo_arrays(rows)
    diff = ppo - rule
    welch = sps.ttest_ind(ppo, rule, equal_var=False)
    paired = sps.ttest_rel(ppo, rule)
    ks = sps.ks_2samp(ppo, rule)
    if np.var(ppo) == 0 and np.var(ctrl) == 0:
        vs_ctrl_t = vs_ctrl_p = None
    else:
        vc = sps.ttest_ind(ppo, ctrl, equal_var=False)
        vs_ctrl_t, vs_ctrl_p = float(vc.statistic), float(vc.pvalue)
    pooled_sd = float(np.sqrt((np.var(ppo, ddof=1) + np.var(rule, ddof=1)) / 2))
    return {
        "n": len(rows), "sd_ddof": ddof,
        "control_mean": float(ctrl.mean()), "control_sd": float(ctrl.std(ddof=ddof)),
        "rule_mean": float(rule.mean()), "rule_sd": float(rule.std(ddof=ddof)),
        "ppo_mean": float(ppo.mean()), "ppo_sd": float(ppo.std(ddof=ddof)),
        "ppo_median": float(np.median(ppo)),
        "ppo_aggregate_mean": None, "ppo_aggregate_sd": None,
        "diff_mean": float(diff.mean()),
        "welch_t": float(welch.statistic), "welch_p": float(welch.pvalue),
        "paired_t": float(paired.statistic), "paired_p": float(paired.pvalue),
        "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
        "cohens_d_paired": float(diff.mean() / diff.std(ddof=ddof)) if diff.std(ddof=ddof) > 0 else None,
        "cohens_d_pooled": float(diff.mean() / pooled_sd) if pooled_sd > 0 else None,
        "cohens_d_unspecified": None,
        "ppo_vs_control_t": vs_ctrl_t, "ppo_vs_control_p": vs_ctrl_p,
        "ppo_vs_control_p_is_upper_bound": False,
        "ppo_negative_episodes": int((ppo < 0).sum()),
    }


def _p_value(s: str, where: str) -> tuple[float, bool]:
    m = re.fullmatch(r"\s*(<)?\s*([0-9.eE+-]+)\s*", s)
    if not m:
        raise SourceSchemaError(f"{where}: unparseable p-value {s!r}")
    return float(m.group(2)), m.group(1) is not None


def build_ppo(ctx: Ctx) -> list[Built]:
    script = ctx.script(MASTER, r"seed = base_seed \+ \(ep \* 10\) \+ \(shock_type \* 100\)")
    eps = []
    for i, r in enumerate(ctx.csv(PPO_CSV)):
        where = f"{PPO_CSV}:{i + 2}"
        row = {
            "regime": regime_of(r["scenario"], where), "episode": as_int(r["episode"]), "seed": as_int(r["seed"]),
            "control_pnl": as_float(r["control_pnl"]), "control_inventory": as_int(r["control_inventory"]),
            "rule_pnl": as_float(r["rule_based_pnl"]), "rule_inventory": as_int(r["rule_based_inventory"]),
            "ppo_pnl": as_float(r["ppo_pnl"]), "ppo_inventory": as_int(r["ppo_inventory"]),
            "diff_ppo_vs_rule": as_float(r["pnl_diff_ppo_vs_rule"]),
        }
        require(abs(row["diff_ppo_vs_rule"] - (row["ppo_pnl"] - row["rule_pnl"])) < 1e-6,
                f"{where}: pnl_diff_ppo_vs_rule != ppo_pnl - rule_based_pnl")
        eps.append(row)

    f = ctx.json(PPO_SUMMARY)
    st = _ppo_stats(eps, ddof=0)
    file_vals = {
        "control_mean": f.control_mean_pnl, "control_sd": f.control_std_pnl,
        "rule_mean": f.rule_based_mean_pnl, "rule_sd": f.rule_based_std_pnl,
        "ppo_mean": f.ppo_mean_pnl, "ppo_sd": f.ppo_std_pnl, "ppo_median": f.ppo_median_pnl,
        "welch_t": f.welch_t_statistic, "welch_p": f.welch_p_value,
        "paired_t": f.paired_t_statistic, "paired_p": f.paired_p_value,
        "ks_stat": f.ks_statistic, "ks_p": f.ks_p_value, "cohens_d_paired": f.cohens_d,
    }
    require(f.sample_size == len(eps), f"{PPO_SUMMARY}: sample_size != {len(eps)} episodes")
    for key, val in file_vals.items():
        require(close(st[key], val, rel=1e-6), f"{PPO_SUMMARY}: {key}={val} but recomputation gives {st[key]}")
    summary = [{"study": "S6", "scope": "ALL", "values_from": "file", **st, **file_vals}]
    for regime in REGIMES:
        sub = [e for e in eps if e["regime"] == regime]
        if sub:
            summary.append({"study": "S6", "scope": regime, "values_from": "recomputed", **_ppo_stats(sub, ddof=0)})

    legacy = ctx.json(S5_SUMMARY)
    h = legacy.hypothesis_testing
    wp, _ = _p_value(h.welch_p_val_vs_rule_based, S5_SUMMARY)
    pp, _ = _p_value(h.paired_p_val_vs_rule_based, S5_SUMMARY)
    kp, _ = _p_value(h.ks_p_val_vs_rule_based, S5_SUMMARY)
    cp, c_bound = _p_value(h.welch_p_val_vs_no_action, S5_SUMMARY)
    legacy_row = {
        "study": "S5", "scope": "ALL", "values_from": "file", "n": h.num_eval_episodes, "sd_ddof": None,
        "control_mean": h.no_action_mean_pnl, "control_sd": h.no_action_std_pnl,
        "rule_mean": h.rule_based_mean_pnl, "rule_sd": h.rule_based_std_pnl,
        "ppo_mean": h.ppo_primary_mean_pnl, "ppo_sd": h.ppo_primary_std_pnl, "ppo_median": None,
        "ppo_aggregate_mean": h.ppo_aggregate_mean_pnl, "ppo_aggregate_sd": h.ppo_aggregate_std_pnl,
        "diff_mean": h.ppo_primary_mean_pnl - h.rule_based_mean_pnl,
        "welch_t": h.welch_t_stat_vs_rule_based, "welch_p": wp,
        "paired_t": h.paired_t_stat_vs_rule_based, "paired_p": pp,
        "ks_stat": h.ks_stat_vs_rule_based, "ks_p": kp,
        "cohens_d_paired": None, "cohens_d_pooled": None, "cohens_d_unspecified": h.cohens_d_vs_rule_based,
        "ppo_vs_control_t": h.welch_t_stat_vs_no_action, "ppo_vs_control_p": cp,
        "ppo_vs_control_p_is_upper_bound": c_bound, "ppo_negative_episodes": None,
    }
    s5_script = ctx.script(S5_SCRIPT, r"eval_seed = 90000 \+ ep")
    passive = "Control = HOLD every tick, so its PnL is 0 by construction; rule-based = alternate limit buy/sell each tick"
    s6_seeds = seed_range([e["seed"] for e in eps], "data")
    return [
        Built("ppo_s6_episodes", "S6 PPO evaluation: matched episodes", S.PPOEpisode,
              study="S6", tier="primary", source=PPO_CSV, source_rows=len(eps), rows=eps, script=script,
              seed_range=s6_seeds, caveats=[passive]),
        Built("ppo_s6_summary", "S6 PPO evaluation: summary (all + per regime)", S.PPOEvalSummary,
              study="S6", tier="primary", source=PPO_SUMMARY, source_rows=1, rows=summary, script=script,
              cross_checks=[(PPO_CSV, "every statistic in research_summary.json recomputed from episodes")],
              seed_range=s6_seeds,
              derived=[("per-regime rows", "recomputed from ppo_evaluation_results.csv with scipy (SD ddof=0, as in the file)"),
                       ("diff_mean, cohens_d_pooled, ppo_vs_control_*, ppo_negative_episodes",
                        "computed from episodes for every row"),
                       ("cohens_d_paired", "the file's cohens_d, which is the paired d_z = mean(diff) / sd(diff)")],
              caveats=[passive, "SDs use the population estimator (ddof=0), matching the source file (I-38)"]),
        Built("ppo_s5_legacy_summary", "S5 legacy research-battery PPO summary", S.PPOEvalSummary,
              study="S5", tier="legacy", source=S5_SUMMARY, source_rows=1, rows=[legacy_row], script=s5_script,
              seed_range={"min": 90000, "max": 90000 + h.num_eval_episodes - 1, "count": h.num_eval_episodes,
                          "contiguous": True, "source": f"{S5_SCRIPT} (eval_seed = 90000 + ep)"},
              derived=[("diff_mean", "ppo_primary_mean_pnl - rule_based_mean_pnl")],
              unavailable=["ppo_median", "paired d_z", "ppo_negative_episodes"],
              caveats=["No episode-level file; values cannot be recomputed",
                       "Estimator behind cohens_d is not recorded (cohens_d_unspecified)",
                       "RESULT_ANALYSIS.md reports different values for this battery (I-24)"]),
    ]


# --------------------------------------------------------------------------- compute / scaling


def build_compute(ctx: Ctx) -> list[Built]:
    gpu = ctx.json(GPU_JSON)
    same_table([b.model_dump() for b in gpu.benchmarks], ctx.csv(GPU_CSV), GPU_CSV)
    bench = [{
        "num_agents": b.num_agents, "num_market_makers": b.num_market_makers,
        "num_noise_traders": b.num_noise_traders, "num_iterations": b.num_iterations,
        "total_decisions": b.total_decisions_evaluated,
        "cpu_runtime_sec": b.cpu_total_runtime_seconds, "cpu_latency_ms": b.cpu_per_iteration_latency_ms,
        "cpu_decisions_per_sec": b.cpu_decisions_per_sec, "cpu_memory_mb": b.cpu_memory_mb,
        "gpu_runtime_sec": b.gpu_total_runtime_seconds, "gpu_latency_ms": b.gpu_per_iteration_latency_ms,
        "gpu_decisions_per_sec": b.gpu_decisions_per_sec, "gpu_memory_mb": b.gpu_memory_mb,
        "speedup": b.speedup, "gpu_execution_mode": b.gpu_execution_mode, "gpu_device": b.gpu_device,
        "cuda_available": gpu.hardware_cuda_available, "d2h_transfer_sec": b.d2h_transfer_time_sec,
        "note": b.note,
    } for b in gpu.benchmarks]
    modes = sorted({b["gpu_execution_mode"] for b in bench})

    p9 = ctx.json(P9_JSON)
    same_table([e.model_dump() for e in p9.experiments], ctx.csv(P9_CSV), P9_CSV)
    p9_rows = [{
        "study": "phase9_population", "population_size": e.population_size, "num_workers": 1,
        "num_ticks": e.num_ticks, "init_runtime_sec": e.init_time_seconds, "sim_runtime_sec": e.sim_runtime_seconds,
        "total_runtime_sec": e.total_runtime_seconds, "orders": e.total_orders, "orders_cancelled": None,
        "orders_per_sec": e.orders_per_second, "events_per_sec": e.events_per_second, "decisions_per_sec": None,
        "memory_mb": e.memory_mb, "cpu_utilization_pct": e.cpu_utilization_pct, "speedup_reported": None,
        "speedup_total_runtime": None, "parallel_efficiency_pct": None, "comm_overhead_ms": None,
    } for e in p9.experiments]

    p13 = ctx.json(P13_JSON)
    same_table([e.model_dump() for e in p13.population_scaling], ctx.csv(P13_CSV), P13_CSV)
    p13_rows = [{
        "study": "phase13_population", "population_size": e.population_size, "num_workers": 1,
        "num_ticks": e.num_ticks, "init_runtime_sec": e.init_time_sec, "sim_runtime_sec": e.sim_runtime_sec,
        "total_runtime_sec": None, "orders": e.total_orders_matched, "orders_cancelled": e.total_orders_cancelled,
        "orders_per_sec": e.orders_per_second, "events_per_sec": None,
        "decisions_per_sec": e.agent_decisions_per_second, "memory_mb": e.memory_mb,
        "cpu_utilization_pct": e.cpu_utilization_pct, "speedup_reported": None, "speedup_total_runtime": None,
        "parallel_efficiency_pct": None, "comm_overhead_ms": None,
    } for e in p13.population_scaling]

    m3 = ctx.json(M3_JSON)
    same_table([b.model_dump() for b in m3.benchmarks], ctx.csv(M3_CSV), M3_CSV)
    base = {b.num_agents: b.total_runtime_seconds for b in m3.benchmarks if b.num_workers == 1}
    m3_rows = [{
        "study": "milestone3_workers", "population_size": b.num_agents, "num_workers": b.num_workers,
        "num_ticks": b.num_ticks, "init_runtime_sec": None, "sim_runtime_sec": b.simulation_runtime_seconds,
        "total_runtime_sec": b.total_runtime_seconds, "orders": b.total_orders, "orders_cancelled": None,
        "orders_per_sec": b.orders_per_second, "events_per_sec": b.events_per_second, "decisions_per_sec": None,
        "memory_mb": b.memory_mb, "cpu_utilization_pct": b.cpu_utilization_pct, "speedup_reported": b.speedup,
        "speedup_total_runtime": base[b.num_agents] / b.total_runtime_seconds if b.num_agents in base else None,
        "parallel_efficiency_pct": b.parallel_efficiency_pct, "comm_overhead_ms": b.comm_overhead_ms,
    } for b in m3.benchmarks]

    single = [m for m in p13.execution_modes if m.workers == 1]
    require(len(single) == 1, f"{P13_JSON}: expected exactly one single-worker execution mode")
    modes_rows = [{
        "mode": m.mode, "label": m.mode.replace("_", " "), "workers": m.workers, "runtime_sec": m.runtime_sec,
        "orders_matched": m.orders_matched, "orders_per_sec": m.orders_per_sec, "speedup_reported": m.speedup,
        "efficiency_reported": m.efficiency, "efficiency_valid": 0.0 <= m.efficiency <= 1.0,
        "same_workload_as_baseline": m.orders_matched == single[0].orders_matched,
    } for m in p13.execution_modes]
    fz = p13.one_million_agent_feasibility
    feas = [{
        "agents": fz.agents, "allocation_time_sec": fz.allocation_time_sec, "buffer_memory_mb": fz.buffer_memory_mb,
        "decision_time_sec": fz.single_cycle_decision_time_sec, "decisions_per_sec": fz.decision_throughput_per_sec,
        "orders_generated": fz.orders_generated_per_cycle, "feasible": fz.is_computationally_feasible,
        "recommendation": fz.hardware_recommendation,
    }]

    p13_script = ctx.script("python/population/comprehensive_scalability_study.py")
    p13_ts = (p13.timestamp, f"{P13_JSON}#timestamp")
    p13_hw = ("Hardware recorded: " + "; ".join(f"{k}={v}" for k, v in p13.hardware_environment.items()))
    loopback = "Workers are local processes on one machine; no multi-host run exists"
    return [
        Built("compute_bench_phase7", "Phase 7 CPU vs tensor-backend decision throughput", S.ComputeBenchRow,
              study=None, tier="primary", source=GPU_JSON, source_rows=len(bench), rows=bench,
              script=ctx.script("python/compute/benchmarks.py"),
              cross_checks=[(GPU_CSV, "CSV identical to JSON benchmarks (CSV omits note, gpu_device, d2h)")],
              derived=[("cuda_available", f"top-level hardware_cuda_available in {GPU_JSON}")],
              caveats=[f"gpu_* columns ran with execution mode {', '.join(modes)} on device "
                       f"'{gpu.device}'; CUDA available = {gpu.hardware_cuda_available}",
                       "One run per population size"],
              embedded_timestamp=(gpu.timestamp, f"{GPU_JSON}#timestamp")),
        Built("scaling_phase9", "Phase 9 population scaling (10 ticks)", S.ScalingRow,
              study=None, tier="primary", source=P9_JSON, source_rows=len(p9_rows), rows=p9_rows,
              script=ctx.script("python/population/scaling_study.py"),
              cross_checks=[(P9_CSV, "CSV identical to JSON experiments")],
              embedded_timestamp=(p9.timestamp, f"{P9_JSON}#timestamp")),
        Built("scaling_phase13", "Phase 13 population scaling (15 ticks)", S.ScalingRow,
              study=None, tier="primary", source=P13_JSON, source_rows=len(p13_rows), rows=p13_rows, script=p13_script,
              cross_checks=[(P13_CSV, "CSV identical to JSON population_scaling")],
              caveats=["decisions_per_sec here is the full simulation loop, not the vectorised kernel of Phase 7 (I-27)",
                       p13_hw],
              embedded_timestamp=p13_ts),
        Built("scaling_milestone3", "Milestone 3 local multi-worker benchmark (10 ticks)", S.ScalingRow,
              study=None, tier="primary", source=M3_JSON, source_rows=len(m3_rows), rows=m3_rows,
              script=ctx.script("python/distributed/benchmark.py"),
              cross_checks=[(M3_CSV, "CSV identical to JSON benchmarks")],
              derived=[("speedup_total_runtime", "single-worker total_runtime_seconds / this row's total_runtime_seconds, same num_agents")],
              caveats=["speedup_reported uses simulation time only and excludes communication overhead (I-28)", loopback],
              embedded_timestamp=(m3.timestamp, f"{M3_JSON}#timestamp")),
        Built("execution_modes_phase13", "Phase 13 execution-mode comparison", S.ExecutionModeRow,
              study=None, tier="primary", source=P13_JSON, source_rows=len(modes_rows), rows=modes_rows, script=p13_script,
              derived=[("efficiency_valid", "0 <= efficiency_reported <= 1"),
                       ("same_workload_as_baseline", "orders_matched equals the single-process row")],
              caveats=["Batch mode processes a different workload, so its speedup is not comparable (I-26)", loopback],
              embedded_timestamp=p13_ts),
        Built("feasibility_1m_phase13", "Phase 13 one-million-agent feasibility micro-benchmark", S.FeasibilityRow,
              study=None, tier="primary", source=P13_JSON, source_rows=1, rows=feas, script=p13_script,
              caveats=["Decision kernel and allocation only; the generated orders were not matched"],
              embedded_timestamp=p13_ts),
    ]


# --------------------------------------------------------------------------- manifest assembly


STUDY_SETUPS = {
    "S1": ("Matched-seed scenario comparison", MASTER, 100, 40,
           "engine crash flag OR max drawdown >= 5%; recovery right-censored at 60 ticks"),
    "S2": ("Market-maker population sweep", MASTER, 100, 40,
           "engine crash flag OR max drawdown >= 5%; recovery right-censored at 60 ticks"),
    "S3": ("Phase 10 systematic crisis sweep", S3_SCRIPT, 350, 100,
           "engine crash flag OR (max drawdown >= 2% AND spread expansion >= 3x)"),
    "S4": ("Phase 14 systemic collapse sweep", S4_SCRIPT, 350, 100,
           "engine crash flag OR (max drawdown >= 2% AND spread expansion >= 3x)"),
    "S5": ("RESULT_ANALYSIS research battery (legacy)", S5_SCRIPT, 1000, 300, "engine crash flag only"),
    "S6": ("PPO evaluation on matched seeds", MASTER, 100, 40,
           "not applicable; control = HOLD every tick, rule-based = alternate limit buy/sell, PPO = greedy policy"),
}


def study_setups(built: dict[str, Built]) -> list[dict]:
    cells = {
        "S1": built["s1_scenario_cells"].rows, "S2": built["s2_mm_population_cells"].rows,
        "S3": built["s3_systematic_crisis_cells"].rows, "S4": built["s4_systemic_collapse_cells"].rows,
        "S5": built["s5_phase_transition_cells"].rows,
    }
    ppo = built["ppo_s6_episodes"].rows
    out = []
    for sid, (title, script, horizon, shock, crash) in STUDY_SETUPS.items():
        if sid == "S6":
            levels, intens = [5], [2.0]
            per_cell = sorted({len([e for e in ppo if e["regime"] == r]) for r in {e["regime"] for e in ppo}})
        else:
            rows = cells[sid]
            levels = sorted({c["n_mm"] for c in rows})
            intens = sorted({c["intensity"] for c in rows})
            per_cell = sorted({c["n"] for c in rows})
        out.append({
            "id": sid, "title": title, "script": script, "n_mm_levels": levels, "intensities": intens,
            "episodes_per_cell": per_cell, "horizon_ticks": horizon, "shock_tick": shock, "crash_definition": crash,
            "setup_source": "n_mm_levels, intensities, episodes_per_cell derived from the emitted data; horizon, "
                            "shock tick and crash definition transcribed from the script and pinned by "
                            "pattern checks in api/ingest.py",
        })
    return out


UNEXPORTED_RULES: list[tuple[Callable[[str], bool], str]] = [
    (lambda p: p.endswith((".png", ".html")), "pre-rendered figure; cannot be traced to numbers"),
    (lambda p: p.endswith(".pt"), "PyTorch checkpoint (binary)"),
    (lambda p: p == EXP_MANIFEST, "provenance input: supplies git_commit / generated_at for the artifacts it lists"),
    (lambda p: p == S3_MANIFEST, "provenance input: supplies the S3 seed range"),
    (lambda p: "test_cli_econometrics" in p, "fixture written by tests/test_cli.py"),
    (lambda p: "analytics_" in p, "C++ unit-test fixture written by tests/test_analytics.cpp"),
    (lambda p: p.startswith("data/results/test_1.0/"), "fixture written by python/scenarios/run_test_1_0.py"),
    (lambda p: p.endswith(("scenario_comparison.json", "market_maker_resilience_sweep.json")),
     "legacy single-run (n=1) summary; not exported"),
    (lambda p: p.endswith("econometric_analysis.json"), "legacy econometrics output; not exported"),
]


def unexported_sources(ctx: Ctx, used: set[str]) -> list[dict]:
    files = sorted(
        p.relative_to(ctx.root).as_posix()
        for d in SCANNED_DIRS for p in (ctx.root / d).rglob("*") if p.is_file()
    )
    by_sha: dict[str, str] = {}
    for rel in sorted(used):
        by_sha.setdefault(ctx.digest(rel)[0], rel)
    out = []
    for rel in files:
        if rel in used:
            continue
        sha, size = ctx.digest(rel)
        reason = next((r for match, r in UNEXPORTED_RULES if match(rel)), "not exported")
        twin = by_sha.get(sha)
        if twin:
            reason = f"byte-identical duplicate of {twin}; {reason}"
        else:
            by_sha[sha] = rel
        out.append({"path": rel, "sha256": sha, "bytes": size, "reason": reason})
    return out


def provenance(ctx: Ctx, b: Built) -> tuple[dict, dict]:
    exp = ctx.json(EXP_MANIFEST)
    listed = b.source in exp.artifacts.values()
    commit, date = ctx.git_last(b.source)
    if listed:
        git = {"value": exp.git_commit, "source": EXP_MANIFEST}
    elif commit:
        git = {"value": commit, "source": "git log: last commit touching the source file"}
    else:
        git = {"value": None, "source": None}
    if b.embedded_timestamp:
        gen = {"value": b.embedded_timestamp[0], "source": b.embedded_timestamp[1]}
    elif listed:
        gen = {"value": exp.created_at, "source": f"{EXP_MANIFEST}#created_at"}
    elif date:
        gen = {"value": date, "source": "git log: commit date of the last change to the source file (upper bound)"}
    else:
        gen = {"value": None, "source": None}
    return git, gen


# --------------------------------------------------------------------------- serialisation


def dumps_envelope(env: dict) -> str:
    head = ",".join(f"{json.dumps(k)}:{json.dumps(v)}" for k, v in env.items() if k != "rows")
    rows = ",\n".join(json.dumps(r, separators=(",", ":"), allow_nan=False) for r in env["rows"])
    return "{" + head + ',"rows":[\n' + rows + "\n]}\n"


def dumps_doc(doc: dict) -> str:
    return json.dumps(doc, indent=2, allow_nan=False) + "\n"


def _sha_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def timestamp_now() -> str:
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    now = dt.datetime.fromtimestamp(int(epoch), dt.timezone.utc) if epoch else dt.datetime.now(dt.timezone.utc)
    return now.replace(microsecond=0).isoformat()


# --------------------------------------------------------------------------- driver


def build_all(ctx: Ctx) -> dict[str, Built]:
    s1 = build_s1(ctx)
    s1_eps = s1[0].rows
    parts = [
        *s1, *build_s2(ctx), *build_s3(ctx), *build_s4(ctx), *build_s5(ctx),
        *build_telemetry(ctx, s1_eps), *build_econometrics(ctx, s1_eps), *build_depth(ctx),
        *build_ppo(ctx), *build_compute(ctx),
    ]
    out: dict[str, Built] = {}
    for b in parts:
        if b.id in out:
            raise ValueError(f"duplicate dataset id {b.id}")
        out[b.id] = b
    return out


def run(root: Path = ROOT, now: Optional[str] = None) -> dict[str, str]:
    """Build every output in memory. Returns {filename: text}. Raises on any violation."""
    from api.reconciliation import build_report

    ctx = Ctx(root)
    now = now or timestamp_now()
    built = build_all(ctx)

    files: dict[str, str] = {}
    entries = []
    used: set[str] = set()
    for b in built.values():
        validated = [b.model.model_validate(r).model_dump(mode="json") for r in b.rows]
        env = {"id": b.id, "row_schema": b.model.__name__, "contract_version": S.CONTRACT_VERSION, "rows": validated}
        S.DatasetEnvelope.model_validate(env)
        text = dumps_envelope(env)
        files[f"{b.id}.json"] = text
        sha, size = ctx.digest(b.source)
        git, gen = provenance(ctx, b)
        entries.append({
            "id": b.id, "title": b.title, "row_schema": b.model.__name__, "study": b.study, "tier": b.tier,
            "path": f"data/{b.id}.json", "row_count": len(validated), "output_sha256": _sha_text(text),
            "source": {"path": b.source, "sha256": sha, "bytes": size, "rows": b.source_rows},
            "cross_checks": [{"path": p, "sha256": ctx.digest(p)[0], "check": c, "passed": True}
                             for p, c in b.cross_checks],
            "generating_script": b.script, "git_commit": git, "generated_at": gen,
            "seed_range": b.seed_range,
            "derived_fields": [{"field": f, "method": m} for f, m in b.derived],
            "unavailable_fields": b.unavailable, "caveats": b.caveats,
        })
        used.add(b.source)
        used.update(p for p, _ in b.cross_checks)

    report = build_report(ctx, built, now)

    manifest = {
        "contract_version": S.CONTRACT_VERSION, "generated_at": now, "generator": "api/ingest.py",
        "repo_commit": _git(root, "rev-parse", "HEAD"),
        "repo_dirty": (lambda s: None if s is None else bool(s))(_git(root, "status", "--porcelain")),
        "datasets": entries, "studies": study_setups(built),
        "unexported_sources": unexported_sources(ctx, {u for u in used if u.startswith(SCANNED_DIRS)}),
    }
    S.Manifest.model_validate(manifest)
    S.ReconciliationReport.model_validate(report)
    files["manifest.json"] = dumps_doc(manifest)
    files["reconciliation.json"] = dumps_doc(report)
    files["contract.schema.json"] = dumps_doc(S.contract_json_schema())
    return files


VOLATILE_KEYS = {"generated_at", "repo_commit", "repo_dirty"}


def strip_volatile(doc: Any) -> Any:
    """Drop run-specific top-level keys so two ingests of the same inputs compare equal."""
    if isinstance(doc, dict):
        return {k: v for k, v in doc.items() if k not in VOLATILE_KEYS}
    return doc


def diff_against(out_dir: Path, files: dict[str, str]) -> list[str]:
    problems = []
    for name, text in files.items():
        path = out_dir / name
        if not path.is_file():
            problems.append(f"missing {name}")
            continue
        current = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        if name.endswith(".json") and name in ("manifest.json", "reconciliation.json"):
            if strip_volatile(json.loads(current)) != strip_volatile(json.loads(text)):
                problems.append(f"stale {name}")
        elif current != text:
            problems.append(f"stale {name}")
    known = set(files)
    for path in out_dir.glob("*.json"):
        if path.name not in known:
            problems.append(f"unexpected {path.name}")
    return problems


def write(out_dir: Path, files: dict[str, str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in out_dir.glob("*.json"):
        if path.name not in files:
            path.unlink()
    for name, text in files.items():
        with open(out_dir / name, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--check", action="store_true", help="exit 1 if --out differs from a fresh ingest")
    args = ap.parse_args(argv)
    try:
        files = run(args.root)
    except (SourceSchemaError, IntegrityError) as exc:
        print(f"ingest failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.check:
        problems = diff_against(args.out, files)
        for p in problems:
            print(p, file=sys.stderr)
        return 1 if problems else 0
    write(args.out, files)
    manifest = json.loads(files["manifest.json"])
    recon = json.loads(files["reconciliation.json"])
    print(f"wrote {len(manifest['datasets'])} datasets to {args.out}")
    print("reconciliation: " + ", ".join(f"{k}={v}" for k, v in recon["counts"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
