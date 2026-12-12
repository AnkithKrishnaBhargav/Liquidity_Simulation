"""Cross-document reconciliation report, built at ingest time.

Every fact pairs one authoritative *reference* (a data file, the code, or a static count of the
test suite) with the *claims* the prose documents make about the same quantity. Claims are found
by regex locators, so each one carries its file, line and excerpt. A claim agrees when it equals
the reference at the precision the document states it (one unit in its last printed digit);
``gte``/``lte`` claims ("exceeds X") only need the reference on the right side of X.

A locator that stops matching produces status ``extraction_failed`` instead of disappearing,
so edits to the docs surface in the test-suite rather than silently shrinking the report.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from api import schemas as S
from api.ingest import (
    GPU_JSON, M3_JSON, P9_JSON, P13_JSON, PPO_SUMMARY, S3_JSON, S4_CSV, S4_JSON, S4_SCRIPT, S5_SUMMARY,
    Built, Ctx, critical_n,
)

DOC_EXCLUDE = {"FRONTEND_PLAN.md", "DATA_CONTRACT.md"}
GPU_RNG = "python/compute/gpu_rng.py"
STATUS_ORDER = ("discrepancy", "extraction_failed", "unverified", "consistent")


# --------------------------------------------------------------------------- documents


def discover_docs(ctx: Ctx) -> list[str]:
    """Top-level and research/reports markdown, minus meta-docs and byte-identical duplicates."""
    candidates = sorted(p.name for p in ctx.root.glob("*.md")) + sorted(
        f"research/reports/{p.name}" for p in (ctx.root / "research" / "reports").glob("*.md")
    )
    seen: set[str] = set()
    docs = []
    for rel in candidates:
        if rel in DOC_EXCLUDE:
            continue
        sha = ctx.digest(rel)[0]
        if sha in seen:
            continue
        seen.add(sha)
        docs.append(rel)
    return docs


def clean(line: str) -> str:
    return line.replace("**", "").replace("`", "")


_lines_cache: dict[tuple[Path, str], list[str]] = {}


def doc_lines(ctx: Ctx, rel: str) -> list[str]:
    key = (ctx.root, rel)
    if key not in _lines_cache:
        _lines_cache[key] = ctx.text(rel).splitlines()
    return _lines_cache[key]


# --------------------------------------------------------------------------- numbers


def parse_number(text: str, scale: float = 1.0) -> tuple[float, float]:
    """(value, one unit in the last printed digit), both multiplied by ``scale``."""
    t = text.replace(",", "")
    decimals = len(t.split(".", 1)[1]) if "." in t else 0
    return float(t) * scale, 10.0 ** -decimals * scale


def fmt(v: Any) -> str:
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return str(v)
    if isinstance(v, int) or float(v).is_integer() and abs(v) >= 1:
        return f"{int(v):,}"
    a = abs(v)
    if a >= 1e4:
        return f"{v:,.1f}"
    if a != 0 and a < 1e-3:
        return f"{v:.4g}"
    return f"{v:.6g}"


NUM = r"(-?\d[\d,]*(?:\.\d+)?)"


# --------------------------------------------------------------------------- observations


def obs(role: str, value: Any, display: str, kind: str, path: str, locator: str, *,
        line: Optional[int] = None, excerpt: Optional[str] = None, comparator: str = "eq",
        note: Optional[str] = None, tol: float = 0.0) -> dict:
    return {
        "role": role, "value": value, "display": display, "comparator": comparator, "agrees": None,
        "source": {"kind": kind, "path": path, "line": line, "locator": locator,
                   "excerpt": excerpt[:240] if excerpt else None},
        "note": note, "_tol": tol,
    }


def data_ref(path: str, locator: str, value: Any, note: Optional[str] = None,
             role: str = "reference", line: Optional[int] = None) -> dict:
    return obs(role, value, fmt(value), "data", path, locator, line=line, note=note)


@dataclass
class Claim:
    path: str
    pattern: str
    scale: float = 1.0
    comparator: str = "eq"
    text: bool = False
    parse: Optional[Callable[[re.Match], tuple[float, float]]] = None
    flags: int = 0
    note: Optional[str] = None


def find_claims(ctx: Ctx, c: Claim) -> list[dict]:
    out = []
    rx = re.compile(c.pattern, c.flags)
    for i, raw in enumerate(doc_lines(ctx, c.path), start=1):
        for m in rx.finditer(clean(raw)):
            if c.text:
                value, tol = m.group(1), 0.0
            elif c.parse:
                value, tol = c.parse(m)
            else:
                value, tol = parse_number(m.group(1), c.scale)
            out.append(obs("claim", value, m.group(0).strip(), "doc", c.path, c.pattern, line=i,
                           excerpt=raw.strip(), comparator=c.comparator, note=c.note, tol=tol))
    return out


def failed_claim(path: str, pattern: str) -> dict:
    return obs("claim", None, "(not found)", "doc", path, pattern,
               note="locator matched nothing; the document changed or the locator needs updating")


# --------------------------------------------------------------------------- fact registry


class Facts:
    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        self.facts: dict[str, dict] = {}

    def add(self, fid: str, topic: str, claim: str, ref: Optional[dict], *, unit: Optional[str] = None,
            inc: Optional[str] = None, context: tuple[dict, ...] = ()) -> str:
        if fid in self.facts:
            raise ValueError(f"duplicate fact id {fid}")
        observations = ([ref] if ref else []) + [dict(c, role="context") for c in context]
        self.facts[fid] = {"id": fid, "topic": topic, "claim": claim, "unit": unit, "status": "unverified",
                           "inconsistency_ref": inc, "observations": observations}
        return fid

    def claims(self, fid: str, *claims: Claim) -> None:
        for c in claims:
            found = find_claims(self.ctx, c)
            self.facts[fid]["observations"].extend(found or [failed_claim(c.path, c.pattern)])

    def observed(self, fid: str, *items: dict) -> None:
        self.facts[fid]["observations"].extend(items)

    def finish(self) -> list[dict]:
        out = []
        for f in self.facts.values():
            refs = [o for o in f["observations"] if o["role"] == "reference"]
            claims = [o for o in f["observations"] if o["role"] == "claim"]
            seen, uniq = set(), []
            for o in f["observations"]:
                key = (o["role"], o["source"]["path"], o["source"]["line"], str(o["value"]))
                if o["role"] == "claim" and key in seen:
                    continue
                seen.add(key)
                uniq.append(o)
            f["observations"] = uniq
            claims = [o for o in uniq if o["role"] == "claim"]
            for c in claims:
                c["agrees"] = agrees(c, refs[0]) if refs and c["value"] is not None else None
            if any(c["value"] is None for c in claims) or not claims:
                f["status"] = "extraction_failed"
            elif not refs:
                f["status"] = "unverified"
            elif all(c["agrees"] for c in claims):
                f["status"] = "consistent"
            else:
                f["status"] = "discrepancy"
            for o in uniq:
                o.pop("_tol", None)
            out.append(f)
        out.sort(key=lambda f: STATUS_ORDER.index(f["status"]))
        return out


def agrees(claim: dict, ref: dict) -> bool:
    """A printed number agrees when the reference rounds *or* truncates to it at the printed
    precision: "3.84" accepts 3.8452, "133k" accepts 133,989, "62" rejects 63."""
    c, r = claim["value"], ref["value"]
    if isinstance(c, str) or isinstance(r, str) or r is None:
        return isinstance(c, str) and isinstance(r, str) and norm_text(c) == norm_text(r)
    unit = claim["_tol"]
    eps = 1e-9 * max(abs(c), abs(r), unit)
    if claim["comparator"] == "gte":
        return r >= c - eps
    if claim["comparator"] == "lte":
        return r <= c + eps
    rounds = abs(r - c) <= unit / 2 + eps
    truncates = (c <= r + eps and r < c + unit - eps) if c >= 0 else (c - unit + eps < r and r <= c + eps)
    return rounds or truncates


def norm_text(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()


# --------------------------------------------------------------------------- markdown tables


def md_table(ctx: Ctx, rel: str, heading: str) -> tuple[list[str], list[tuple[int, list[str]]]]:
    lines = doc_lines(ctx, rel)
    start = next((i for i, l in enumerate(lines) if re.search(heading, l)), None)
    if start is None:
        return [], []
    i = start + 1
    while i < len(lines) and not lines[i].lstrip().startswith("|"):
        i += 1
    if i >= len(lines):
        return [], []
    split = lambda l: [c.strip() for c in l.strip().strip("|").split("|")]  # noqa: E731
    header = [clean(c) for c in split(lines[i])]
    rows = []
    for j in range(i + 2, len(lines)):
        if not lines[j].lstrip().startswith("|"):
            break
        rows.append((j + 1, split(lines[j])))
    return header, rows


def cell_numbers(cell: str) -> list[tuple[str, float, float]]:
    out = []
    for m in re.finditer(r"-?\d[\d,]*(?:\.\d+)?", clean(cell).replace("\\times", " ")):
        v, tol = parse_number(m.group(0))
        out.append((m.group(0), v, tol))
    return out


def table_claim(rel: str, line: int, raw_row: list[str], cell: str, index: int, scale: float,
                header: str) -> dict:
    nums = cell_numbers(cell)
    if len(nums) <= index:
        return failed_claim(rel, f"table cell '{header}'")
    text, v, tol = nums[index]
    return obs("claim", v * scale, clean(cell), "doc", rel, f"table column '{header}'", line=line,
               excerpt="| " + " | ".join(raw_row) + " |", tol=tol * scale)


# --------------------------------------------------------------------------- facts: tests


def test_facts(F: Facts, docs: list[str]) -> None:
    ctx = F.ctx
    files = sorted((ctx.root / "tests").glob("test_*.py"))
    count = {f.name: len(re.findall(r"^\s*(?:async\s+)?def test_\w+", f.read_text(encoding="utf-8"), re.M))
             for f in files}
    total = sum(count.values())

    def static(path: str, locator: str, value: int) -> dict:
        return obs("reference", value, fmt(value), "static_count", path, locator)

    fid = F.add("tests.python_total", "test_count", "Number of automated Python tests in the suite",
                static("tests/test_*.py", "count of `def test_` functions (suite not executed)", total),
                unit="tests", inc="I-31")
    patterns = [
        r"(\d+)\s*/\s*\1\s+(?:automated\s+)?(?:regression\s+)?tests?\b",
        r"(\d+)\s*/\s*\1\s+passing",
        r"(\d+)\s+automated\s+(?:regression\s+)?test",
        r"ALL\s+(\d+)\s+TESTS\s+PASSED",
        r"(\d+)\s+passed\s+in\b",
    ]
    found = [o for d in docs for p in patterns for o in find_claims(ctx, Claim(d, p, flags=re.I))]
    F.observed(fid, *(found or [failed_claim("*.md", "test-count patterns")]))

    fid = F.add("tests.python_modules", "test_count", "Number of Python test modules",
                static("tests/test_*.py", "number of test_*.py files", len(files)), unit="modules", inc="I-31")
    found = [o for d in docs for o in find_claims(ctx, Claim(d, r"(\d+)\s+test\s+modules", flags=re.I))]
    F.observed(fid, *(found or [failed_claim("*.md", "N test modules")]))

    rx = re.compile(r"(\d+)\s*/\s*(\d+)\s+PASSED\s*\((test_\w+\.py)\)")
    for d in docs:
        for i, raw in enumerate(doc_lines(ctx, d), start=1):
            for m in rx.finditer(clean(raw)):
                name = m.group(3)
                fid = f"tests.module.{name}"
                if fid not in F.facts:
                    ref = static(f"tests/{name}", "count of `def test_` functions", count[name]) if name in count \
                        else obs("reference", "file not found", "file not found", "static_count",
                                 f"tests/{name}", "file existence")
                    F.add(fid, "test_count", f"Number of tests in {name}", ref, unit="tests")
                F.observed(fid, obs("claim", int(m.group(1)), m.group(0), "doc", d, rx.pattern, line=i,
                                    excerpt=raw.strip()))


# --------------------------------------------------------------------------- facts: Philox


def philox_facts(F: Facts, docs: list[str]) -> None:
    code = F.ctx.text(GPU_RNG)
    lines = code.splitlines()

    def code_ref(pattern: str, render: Callable[[re.Match], str], locator: str) -> dict:
        for i, l in enumerate(lines, start=1):
            m = re.search(pattern, l)
            if m:
                v = render(m)
                return obs("reference", v, v, "code", GPU_RNG, locator, line=i, excerpt=l.strip())
        return obs("reference", None, "(not found)", "code", GPU_RNG, locator, note="code pattern not found")

    fid = F.add("rng.philox_variant", "philox", "Philox counter-based RNG variant used by the tensor backend",
                code_ref(r"PHILOX_M(\d)x32\s*=", lambda m: f"{m.group(1)}x32",
                         "multiplier constant; the generator permutes two 32-bit counter words (c0, c1)"),
                inc="I-29")
    found = [o for d in docs for o in find_claims(F.ctx, Claim(d, r"Philox[-\s]?(\d)x32", text=True))]
    for o in found:
        o["value"] = f"{o['value']}x32"
    F.observed(fid, *(found or [failed_claim("*.md", "Philox-Nx32")]))

    fid = F.add("rng.philox_rounds", "philox", "Number of Philox rounds",
                code_ref(r"for _ in range\((\d+)\):", lambda m: m.group(1), "round loop in generate_uniform"))
    pats = [r"(\d+)-round (?:Feistel )?Philox", r"(\d+)-round Feistel"]
    found = [o for d in docs for p in pats for o in find_claims(F.ctx, Claim(d, p, text=True, flags=re.I))]
    F.observed(fid, *(found or [failed_claim("*.md", "N-round Philox")]))


# --------------------------------------------------------------------------- facts: throughput


def throughput_facts(F: Facts) -> None:
    ctx = F.ctx
    gpu = ctx.json(GPU_JSON)
    g = {b.num_agents: b for b in gpu.benchmarks}

    def gref(n: int, attr: str, note: Optional[str] = None) -> dict:
        return data_ref(GPU_JSON, f"benchmarks[num_agents={n}].{attr}", getattr(g[n], attr), note=note)

    emu = f"tensor backend ran as {g[10000].gpu_execution_mode}; CUDA available = {gpu.hardware_cuda_available}"
    F.claims(F.add("phase7.speedup_1k", "throughput", "Phase 7 tensor-backend speedup over CPU, 1,000 agents",
                   gref(1000, "speedup", emu), unit="x", inc="I-29"),
             Claim("GPU_COMPUTE.md", r"\(\$(\d[\d.]*)\\times\$ speedup\)"))
    F.claims(F.add("phase7.speedup_10k", "throughput", "Phase 7 tensor-backend speedup over CPU, 10,000 agents",
                   gref(10000, "speedup", emu), unit="x", inc="I-29"),
             Claim("GPU_COMPUTE.md", r"yielding a \$(\d[\d.]*)\\times\$ speedup"),
             Claim("IMPLEMENTATION_STATUS.md", r"10,000 agents: (\d[\d.]*)x GPU speedup"))
    F.claims(F.add("phase7.speedup_100k", "throughput", "Phase 7 tensor-backend speedup over CPU, 100,000 agents",
                   gref(100000, "speedup", emu), unit="x"),
             Claim("INDEPENDENT_VALIDATION_REPORT.md", r"achieves a \$(\d[\d.]*)\\times\$ speedup"))
    F.claims(F.add("phase7.gpu_decisions_10k", "throughput", "Phase 7 tensor-backend decisions/s, 10,000 agents",
                   gref(10000, "gpu_decisions_per_sec", emu), unit="decisions/s", inc="I-29"),
             Claim("GPU_COMPUTE.md", r"processing (\d[\d,]*) decisions/second"),
             Claim("IMPLEMENTATION_STATUS.md", r"\((\d[\d.]*)M decisions/sec\)", scale=1e6))
    F.claims(F.add("phase7.cpu_decisions_100k", "throughput", "Phase 7 CPU-backend decisions/s, 100,000 agents",
                   gref(100000, "cpu_decisions_per_sec"), unit="decisions/s", inc="I-29"),
             Claim("GPU_COMPUTE.md", r"CPU Backend: (\d[\d,]*) decisions/second"),
             Claim("IMPLEMENTATION_STATUS.md", r"Decision throughput: (\d[\d.]*)M decisions/sec", scale=1e6),
             Claim("INDEPENDENT_VALIDATION_REPORT.md", r"Throughput: (\d[\d.]*) million decisions/second", scale=1e6),
             Claim("INDEPENDENT_VALIDATION_REPORT.md", r"\\mathbf\{(\d[\d,]*) \\text\{ decisions/second\}\}"))
    F.claims(F.add("phase7.gpu_decisions_100k", "throughput", "Phase 7 tensor-backend decisions/s, 100,000 agents",
                   gref(100000, "gpu_decisions_per_sec", emu), unit="decisions/s"),
             Claim("GPU_COMPUTE.md", r"GPU Tensor Backend: (\d[\d,]*) decisions/second"))
    low = min(g[100000].cpu_decisions_per_sec, g[100000].gpu_decisions_per_sec)
    F.claims(F.add("phase7.min_backend_decisions_100k", "throughput",
                   "Phase 7 slower backend's decisions/s at 100,000 agents (claimed lower bound)",
                   data_ref(GPU_JSON, "min(cpu_decisions_per_sec, gpu_decisions_per_sec) at num_agents=100000", low),
                   unit="decisions/s"),
             Claim("IMPLEMENTATION_STATUS.md", r"exceeding (\d[\d,]*) decisions/second on both backends", comparator="gte"))
    peak = max(max(b.cpu_decisions_per_sec, b.gpu_decisions_per_sec) for b in gpu.benchmarks)
    F.claims(F.add("phase7.max_decisions", "throughput", "Phase 7 best decisions/s across all runs (claimed lower bound)",
                   data_ref(GPU_JSON, "max over benchmarks of cpu/gpu decisions_per_sec", peak), unit="decisions/s"),
             Claim("IMPLEMENTATION_STATUS.md", r"\(>(\d[\d.]*)M decisions/s\)", scale=1e6, comparator="gte"),
             Claim("IMPLEMENTATION_STATUS.md", r"\$>(\d[\d.]*)\\text\{M\}\$ decisions/sec", scale=1e6, comparator="gte"))

    p9 = {e.population_size: e for e in ctx.json(P9_JSON).experiments}[100000]
    loc = "experiments[population_size=100000]."
    F.claims(F.add("phase9.orders_per_sec_100k", "throughput", "Phase 9 matching throughput at 100,000 agents",
                   data_ref(P9_JSON, loc + "orders_per_second", p9.orders_per_second), unit="orders/s"),
             Claim("IMPLEMENTATION_STATUS.md", r"orders matched in [\d.]+s, (\d[\d,]*) orders/sec"),
             Claim("IMPLEMENTATION_STATUS.md", r"orders matched at (\d[\d,]*) orders/second"),
             Claim("IMPLEMENTATION_STATUS.md", r"at (\d[\d.]*)k orders/s, memory", scale=1e3),
             Claim("SCALABILITY_BENCHMARKS.md", r"\((\d[\d,]*) orders/second\)"))
    F.claims(F.add("phase9.orders_100k", "throughput", "Phase 9 orders matched at 100,000 agents",
                   data_ref(P9_JSON, loc + "total_orders", p9.total_orders), unit="orders"),
             Claim("IMPLEMENTATION_STATUS.md", r"(\d[\d,]*) orders matched"),
             Claim("IMPLEMENTATION_STATUS.md", r"(\d[\d.]*)k orders matched", scale=1e3),
             Claim("SCALABILITY_BENCHMARKS.md", r"matched (\d[\d,]*) orders in"))
    F.claims(F.add("phase9.runtime_100k", "throughput", "Phase 9 simulation runtime at 100,000 agents",
                   data_ref(P9_JSON, loc + "sim_runtime_seconds", p9.sim_runtime_seconds), unit="s"),
             Claim("IMPLEMENTATION_STATUS.md", r"orders matched in (\d[\d.]*)s"),
             Claim("SCALABILITY_BENCHMARKS.md", r"orders in (\d[\d.]*) seconds"))
    F.claims(F.add("phase9.memory_100k", "throughput", "Phase 9 memory at 100,000 agents",
                   data_ref(P9_JSON, loc + "memory_mb", p9.memory_mb), unit="MB"),
             Claim("IMPLEMENTATION_STATUS.md", r"memory bounded at (\d[\d.]*) MB\. \|"))

    phase13_facts(F)

    m3 = ctx.json(M3_JSON).benchmarks
    lo10k = min(b.orders_per_second for b in m3 if b.num_agents == 10000)
    F.claims(F.add("milestone3.min_orders_per_sec_10k", "throughput",
                   "Milestone 3 slowest 10,000-agent configuration (claimed lower bound)",
                   data_ref(M3_JSON, "min orders_per_second over num_agents=10000", lo10k), unit="orders/s"),
             Claim("IMPLEMENTATION_STATUS.md", r"exceeds (\d[\d,]*) orders/sec across all 10k configurations", comparator="gte"))
    hi_mp = max(b.orders_per_second for b in m3 if b.num_workers > 1)
    F.claims(F.add("milestone3.max_multiworker_orders_per_sec", "throughput",
                   "Milestone 3 best multi-worker throughput (claimed lower bound)",
                   data_ref(M3_JSON, "max orders_per_second over num_workers>1", hi_mp,
                            note="loopback multiprocessing on one machine"), unit="orders/s"),
             Claim("DISTRIBUTED_EXECUTION.md", r"\$>(\d[\d.]*)\\text\{k\}\$ orders/s", scale=1e3, comparator="gte"))

    F.claims(F.add("readme.policy_inference_actions_per_sec", "throughput",
                   "README vectorised policy-inference throughput", None, unit="actions/s", inc="I-27"),
             Claim("README.md", r"(\d[\d,]*) actions / second"))
    F.claims(F.add("readme.concurrent_market_decisions_per_sec", "throughput",
                   "README concurrent multi-market decision throughput", None, unit="decisions/s"),
             Claim("README.md", r"(\d[\d,]*) decisions / second across"))


P13_POP_COLUMNS = {
    "Simulation Runtime (s)": ("sim_runtime_sec", "s"),
    "Orders Matched in C++ LOB": ("total_orders_matched", "orders"),
    "Matching Engine Throughput (Orders/s)": ("orders_per_second", "orders/s"),
    "Agent Decision Throughput (Decisions/s)": ("agent_decisions_per_second", "decisions/s"),
    "Process Memory RSS (MB)": ("memory_mb", "MB"),
}
P13_MODE_COLUMNS = {
    "Parallel Workers": ("workers", "workers", 1.0),
    "Wall-Clock Runtime (s)": ("runtime_sec", "s", 1.0),
    "Total Orders Matched": ("orders_matched", "orders", 1.0),
    "Effective Throughput (Orders/s)": ("orders_per_sec", "orders/s", 1.0),
    "Speedup vs Single-Proc": ("speedup", "x", 1.0),
    "Parallel Efficiency": ("efficiency", "fraction", 0.01),
}
P13_MODE_KEYS = {"Single": "single_process", "Multiprocessing": "multiprocessing", "Batch": "batch"}
DOC_P13 = "COMPUTATIONAL_SCALABILITY_STUDY.md"


def phase13_facts(F: Facts) -> None:
    raw = F.ctx.json(P13_JSON)
    pops = {e.population_size: e for e in raw.population_scaling}
    header, rows = md_table(F.ctx, DOC_P13, r"Empirical Population Scaling Results Table")
    if not rows:
        F.claims(F.add("phase13.population.table", "throughput", "Phase 13 population table", None),
                 Claim(DOC_P13, r"(?!x)x"))
    for line, cells in rows:
        pop = int(cell_numbers(cells[0])[0][1])
        for col, (attr, unit) in P13_POP_COLUMNS.items():
            if col not in header or pop not in pops:
                continue
            fid = F.add(f"phase13.population.n{pop}.{attr}", "throughput",
                        f"Phase 13 {col} at {pop:,} agents",
                        data_ref(P13_JSON, f"population_scaling[population_size={pop}].{attr}",
                                 getattr(pops[pop], attr)), unit=unit, inc="I-25")
            F.observed(fid, table_claim(DOC_P13, line, cells, cells[header.index(col)], 0, 1.0, col))
    big = "phase13.population.n100000."
    F.claims(big + "total_orders_matched",
             Claim("IMPLEMENTATION_STATUS.md", r"matched (\d[\d,]*) orders in [\d.]+s"),
             Claim("IMPLEMENTATION_STATUS.md", r"\((\d[\d.]*)k orders in", scale=1e3),
             Claim(DOC_P13, r"over (\d[\d,]*) orders in", comparator="gte"))
    F.claims(big + "sim_runtime_sec",
             Claim("IMPLEMENTATION_STATUS.md", r"orders in (\d[\d.]*)s \("),
             Claim("IMPLEMENTATION_STATUS.md", r"orders in (\d[\d.]*)s at"),
             Claim(DOC_P13, r"orders in (\d[\d.]*) seconds for 100,000"))
    F.claims(big + "orders_per_second",
             Claim("IMPLEMENTATION_STATUS.md", r"\((\d[\d,]*) orders/sec\) with memory"),
             Claim("IMPLEMENTATION_STATUS.md", r"at (\d[\d.]*)k orders/s\)", scale=1e3))
    F.claims(big + "memory_mb", Claim("IMPLEMENTATION_STATUS.md", r"memory bounded at (\d[\d.]*) MB\.\s*$"))

    modes = {}
    for m in raw.execution_modes:
        key = next((v for k, v in P13_MODE_KEYS.items() if k.lower() in m.mode.lower()), None)
        if key:
            modes[key] = m
    header, rows = md_table(F.ctx, DOC_P13, r"Architectural Execution Modes Comparison")
    for line, cells in rows:
        label = clean(cells[0])
        key = next((v for k, v in P13_MODE_KEYS.items() if k.lower() in label.lower()), None)
        if key not in modes:
            continue
        for col, (attr, unit, scale) in P13_MODE_COLUMNS.items():
            if col not in header:
                continue
            val = getattr(modes[key], attr)
            note = "efficiency > 1 is not a valid parallel efficiency" if attr == "efficiency" and val > 1 else None
            fid = F.add(f"phase13.mode.{key}.{attr}", "throughput", f"Phase 13 {label}: {col}",
                        data_ref(P13_JSON, f"execution_modes[mode={modes[key].mode}].{attr}", val, note=note),
                        unit=unit, inc="I-25")
            F.observed(fid, table_claim(DOC_P13, line, cells, cells[header.index(col)], 0, scale, col))
    F.claims("phase13.mode.single_process.orders_per_sec",
             Claim("IMPLEMENTATION_STATUS.md", r"Single-Process CPU \((\d[\d.]*)k orders/s\)", scale=1e3))
    F.claims("phase13.mode.multiprocessing.orders_per_sec",
             Claim("IMPLEMENTATION_STATUS.md", r"Multiprocessing \((\d[\d.]*)k orders/s", scale=1e3))
    F.claims("phase13.mode.batch.runtime_sec",
             Claim("IMPLEMENTATION_STATUS.md", r"4 markets in (\d[\d.]*)s"),
             Claim(DOC_P13, r"achieved (\d[\d.]*) seconds for 4 markets"))
    F.claims("phase13.mode.batch.efficiency",
             Claim("IMPLEMENTATION_STATUS.md", r"(\d[\d.]*)% parallel efficiency\)", scale=0.01),
             Claim(DOC_P13, r"displaying (\d[\d.]*)% parallel efficiency", scale=0.01))

    fz = raw.one_million_agent_feasibility
    loc = "one_million_agent_feasibility."
    F.claims(F.add("phase13.1m.decisions_per_sec", "throughput", "1M-agent decision-kernel throughput",
                   data_ref(P13_JSON, loc + "decision_throughput_per_sec", fz.decision_throughput_per_sec),
                   unit="decisions/s", inc="I-25"),
             Claim(DOC_P13, r"Agent Decision Throughput: (\d[\d,]*) decisions/second"),
             Claim("IMPLEMENTATION_STATUS.md", r"buffer, (\d[\d.]*)M decisions/s\)", scale=1e6),
             Claim("IMPLEMENTATION_STATUS.md", r"\((\d[\d.]*) million decisions/sec\)", scale=1e6))
    F.claims(F.add("phase13.1m.decision_time_sec", "throughput", "1M-agent single decision-cycle time",
                   data_ref(P13_JSON, loc + "single_cycle_decision_time_sec", fz.single_cycle_decision_time_sec),
                   unit="s", inc="I-25"),
             Claim(DOC_P13, r"Single Decision Cycle Runtime: (\d[\d.]*) seconds"),
             Claim("IMPLEMENTATION_STATUS.md", r"decision round in (\d[\d.]*) ms", scale=1e-3))
    F.claims(F.add("phase13.1m.allocation_time_sec", "throughput", "1M-agent buffer allocation time",
                   data_ref(P13_JSON, loc + "allocation_time_sec", fz.allocation_time_sec), unit="s", inc="I-25"),
             Claim(DOC_P13, r"Buffer Allocation Latency: (\d[\d.]*) seconds"),
             Claim("IMPLEMENTATION_STATUS.md", r"state vectors in (\d[\d.]*) ms", scale=1e-3))
    F.claims(F.add("phase13.1m.orders_generated", "throughput", "1M-agent orders generated in one round",
                   data_ref(P13_JSON, loc + "orders_generated_per_cycle", fz.orders_generated_per_cycle),
                   unit="orders", inc="I-25"),
             Claim(DOC_P13, r"Orders Generated in One Round: (\d[\d,]*)"))
    F.claims(F.add("phase13.1m.buffer_memory_mb", "throughput", "1M-agent state buffer memory",
                   data_ref(P13_JSON, loc + "buffer_memory_mb", fz.buffer_memory_mb), unit="MB"),
             Claim(DOC_P13, r"Memory Footprint: (\d[\d.]*) MB"),
             Claim("IMPLEMENTATION_STATUS.md", r"\((\d[\d.]*) MB buffer"))


# --------------------------------------------------------------------------- facts: thresholds


DOC_SYSTEMIC = "SYSTEMIC_LIQUIDITY_COLLAPSE_STUDY.md"
NCRIT = r"\$N_\{\\text\{crit\}\} = (\d+)\$"
NMM = r"\$N_\{\\text\{MM\}\}"


def _cells(built: dict[str, Built], did: str) -> list[dict]:
    return built[did].rows


def _ncrit(cells: list[dict], regime: str, intensity: float) -> Optional[int]:
    pts = [(c["n_mm"], c["collapse_prob"]) for c in cells if c["regime"] == regime and c["intensity"] == intensity]
    return critical_n(pts) if pts else None


def _cell(cells: list[dict], regime: str, n_mm: int, intensity: float) -> Optional[dict]:
    return next((c for c in cells if c["regime"] == regime and c["n_mm"] == n_mm and c["intensity"] == intensity), None)


def threshold_facts(F: Facts, built: dict[str, Built]) -> None:
    ctx = F.ctx
    s2, s3, s4, s5 = (_cells(built, d) for d in ("s2_mm_population_cells", "s3_systematic_crisis_cells",
                                                   "s4_systemic_collapse_cells", "s5_phase_transition_cells"))
    raw3 = ctx.json(S3_JSON).critical_thresholds
    rule = "first N_MM (ascending) with collapse_prob <= 0.10, the Phase 10 rule"
    s2_ctx = data_ref("research/results/market_maker_population_results.csv",
                      f"S2 SELL_SHOCK at intensity 2.0 (n=20 per cell): {rule}", _ncrit(s2, "SELL_SHOCK", 2.0),
                      role="context", note="different setup: 100-tick horizon, intensity 2.0, drawdown >= 5% crash rule")

    def s3_ref(key: str) -> dict:
        return data_ref(S3_JSON, f"critical_thresholds.{key}.critical_mm_threshold", raw3[key].critical_mm_threshold)

    F.claims(F.add("threshold.ncrit.sell_shock_2_5.phase10", "threshold",
                   "Critical market-maker count N_crit for SELL_SHOCK at intensity 2.5 (Phase 10 / S3, n=5 per cell)",
                   s3_ref("SELL_SHOCK_int_2.5"), unit="market makers", inc="I-02", context=(s2_ctx,)),
             Claim("EXPERIMENTS.md", r"Sell Shock \(Intensity 2\.5\): " + NCRIT),
             Claim("IMPLEMENTATION_STATUS.md", NCRIT + r" for Sell Shock at Intensity 2\.5"))
    F.claims(F.add("threshold.ncrit.sell_shock_1_0.phase10", "threshold",
                   "N_crit for SELL_SHOCK at intensity 1.0 (Phase 10 / S3)", s3_ref("SELL_SHOCK_int_1.0"),
                   unit="market makers"),
             Claim("EXPERIMENTS.md", r"Sell Shock \(Intensity 1\.0\): " + NCRIT))
    F.claims(F.add("threshold.ncrit.sell_shock_2_5.phase14", "threshold",
                   "N_crit for SELL_SHOCK at intensity 2.5 in the Phase 14 study the SYSTEMIC report presents",
                   data_ref(S4_CSV, f"SELL_SHOCK, shock_intensity=2.5: {rule}", _ncrit(s4, "SELL_SHOCK", 2.5)),
                   unit="market makers", inc="I-02",
                   context=(data_ref(S3_JSON, "critical_thresholds.SELL_SHOCK_int_2.5 (Phase 10)",
                                     raw3["SELL_SHOCK_int_2.5"].critical_mm_threshold, role="context"), s2_ctx)),
             Claim(DOC_SYSTEMIC, r"threshold at " + NCRIT))

    def s4_prob(regime: str, n_mm: int) -> dict:
        c = _cell(s4, regime, n_mm, 2.5)
        return data_ref(S4_CSV, f"{regime}, num_market_makers={n_mm}, shock_intensity=2.5: collapse_prob",
                        c["collapse_prob"] if c else "cell not in data",
                        note=f"k={c['k']}/{c['n']}, Wilson [{c['wilson_lo']:.3f}, {c['wilson_hi']:.3f}]" if c else None)

    F.claims(F.add("threshold.phase14.sell_shock_n1", "threshold",
                   "Phase 14 SELL_SHOCK collapse probability at N_MM=1, intensity 2.5", s4_prob("SELL_SHOCK", 1),
                   unit="probability", inc="I-10"),
             Claim(DOC_SYSTEMIC, r"drops from (\d[\d.]*)% at " + NMM + r" = 1\$", scale=0.01))
    F.claims(F.add("threshold.phase14.freeze_n8", "threshold",
                   "Phase 14 LIQUIDITY_FREEZE collapse probability at N_MM=8, intensity 2.5",
                   s4_prob("LIQUIDITY_FREEZE", 8), unit="probability"),
             Claim(DOC_SYSTEMIC, r"at " + NMM + r" = 8\$ was (\d[\d.]*)%", scale=0.01))
    F.claims(F.add("threshold.phase14.freeze_n12", "threshold",
                   "Phase 14 LIQUIDITY_FREEZE collapse probability at N_MM=12, intensity 2.5",
                   s4_prob("LIQUIDITY_FREEZE", 12), unit="probability"),
             Claim(DOC_SYSTEMIC, r"rose to (\d[\d.]*)% at " + NMM + r" = 12\$", scale=0.01))
    F.claims(F.add("threshold.phase14.panic_n8", "threshold",
                   "Phase 14 MARKET_PANIC collapse probability at N_MM=8, intensity 2.5",
                   s4_prob("MARKET_PANIC", 8), unit="probability", inc="I-10"),
             Claim(DOC_SYSTEMIC, r"up to " + NMM + r" = 8\$ \(collapse probability (\d[\d.]*)%\)", scale=0.01))
    F.claims(F.add("threshold.phase14.panic_n16", "threshold",
                   "Phase 14 MARKET_PANIC collapse probability at N_MM=16, intensity 2.5",
                   s4_prob("MARKET_PANIC", 16), unit="probability", inc="I-10"),
             Claim(DOC_SYSTEMIC, r"crash probability down to (\d[\d.]*)%", scale=0.01))

    s5_levels = sorted({c["n_mm"] for c in s5})
    s5_csv = "data/results/research/phase_transition_surface.csv"
    F.claims(F.add("threshold.s5.grid_levels", "threshold", "N_MM levels in the RESULT_ANALYSIS sweep",
                   data_ref(s5_csv, "distinct market_makers", ", ".join(map(str, s5_levels))), inc="I-01"),
             Claim("RESULT_ANALYSIS.md", NMM + r" \\in \\\{([\d, ]+)\\\}", text=True))
    F.claims(F.add("threshold.s5.episodes", "threshold", "Episodes in the RESULT_ANALYSIS phase sweep",
                   data_ref("data/results/research/phase_transition_raw_episodes.csv", "data rows",
                            len(built["s5_phase_transition_episodes"].rows)), unit="episodes", inc="I-01"),
             Claim("RESULT_ANALYSIS.md", r"= (\d[\d,]*)\$ episodes"))
    F.claims(F.add("threshold.s5.configurations", "threshold", "Configurations in the phase-transition CSV",
                   data_ref(s5_csv, "data rows", len(s5)), unit="configurations", inc="I-01"),
             Claim("RESULT_ANALYSIS.md", r"all (\d[\d,]*) parameter configurations"))
    nmax = max(s5_levels)
    free = next((n for n in s5_levels if all(c["k"] == 0 for c in s5 if c["n_mm"] >= n)), None)
    F.claims(F.add("threshold.s5.crash_free_n", "threshold",
                   "Smallest N_MM from which no crash occurs at any regime or intensity (RESULT_ANALYSIS sweep)",
                   data_ref(s5_csv, "smallest N_MM with crash_count = 0 in every cell at that N_MM or above",
                            free if free is not None else f"none up to N_MM={nmax}"), inc="I-01"),
             Claim("RESULT_ANALYSIS.md", r"\| " + NMM + r" \\ge (\d+)\$ Market Makers \| [^|]*\| Completely eliminates"))
    F.claims(F.add("threshold.s5.minimum_density", "threshold",
                   "Minimum market-maker density RESULT_ANALYSIS reports as the bifurcation threshold",
                   data_ref(s5_csv, "distinct market_makers",
                            "5" if 5 in s5_levels else f"N_MM=5 was not simulated (grid {', '.join(map(str, s5_levels))})"),
                   inc="I-01"),
             Claim("RESULT_ANALYSIS.md", r"\| " + NMM + r" \\ge (\d+)\$ Market Makers \| [^|]*\| A minimum density",
                   text=True))


# --------------------------------------------------------------------------- facts: SYSTEMIC tables


SYSTEMIC_COLUMNS = [
    ("Collapse Probability", "collapse_prob", "collapse_prob", 0, 0.01, "probability"),
    ("Wilson 95% CI", "wilson_lo", "collapse_ci_lower", 0, 1.0, "probability"),
    ("Wilson 95% CI", "wilson_hi", "collapse_ci_upper", 1, 1.0, "probability"),
    ("Mean Max Drawdown (%)", "max_drawdown", "mean_drawdown_pct", 0, 1.0, "%"),
    ("Peak Spread ($)", "peak_spread", "mean_peak_spread", 0, 1.0, "$"),
    ("Depth Depletion (%)", "depth_depletion", "mean_depth_depletion_pct", 0, 1.0, "%"),
    ("Recovery Gap (Ticks)", "recovery_gap_ticks", "mean_recovery_divergence_gap", 0, 1.0, "ticks"),
    ("Kyle's Lambda ($\\lambda$)", "kyle_lambda", "mean_kyles_lambda", 0, 1.0, None),
]
ABLATION_COLUMNS = [
    ("Market Makers ($N_{\\text{MM}}$)", "n_mm", "mm", 1.0),
    ("Institutional Sellers ($N_{\\text{inst}}$)", "n_institutional", "inst", 1.0),
    ("Momentum Traders ($N_{\\text{mom}}$)", "n_momentum", "mom", 1.0),
    ("Collapse Probability", "collapse_prob", "collapse_prob", 0.01),
    ("Mean Max Drawdown (%)", "max_drawdown", "mean_drawdown_pct", 1.0),
    ("L1–L5 Depth Depletion (%)", "depth_depletion", "mean_depth_depletion_pct", 1.0),
]


def study_table_facts(F: Facts, built: dict[str, Built]) -> None:
    ctx = F.ctx
    s4 = _cells(built, "s4_systemic_collapse_cells")
    csv_rows = ctx.csv(S4_CSV)
    header, rows = md_table(ctx, DOC_SYSTEMIC, r"Empirical Phase Transition Table \(Severe Shock: Intensity = 2\.5\)")
    if not rows:
        F.claims(F.add("phase14.table_i2_5", "study_table", "SYSTEMIC intensity-2.5 table", None),
                 Claim(DOC_SYSTEMIC, r"(?!x)x"))
    for line, cells in rows:
        regime = clean(cells[0]).strip()
        n_mm = int(cell_numbers(cells[1])[0][1])
        cell = _cell(s4, regime, n_mm, 2.5)
        idx = next((i for i, r in enumerate(csv_rows) if r["scenario"] == regime
                    and r["num_market_makers"] == str(n_mm) and r["shock_intensity"] == "2.5"), None)
        for col, field, raw_col, index, scale, unit in SYSTEMIC_COLUMNS:
            if col not in header:
                continue
            val = cell[field] if cell else "row not in data"
            note = None
            if field == "peak_spread" and cell and cell["peak_spread_sentinel"]:
                note = "mean includes the 999999 empty-book sentinel"
            fid = F.add(f"phase14.table_i2_5.{regime}.n{n_mm}.{field}", "study_table",
                        f"SYSTEMIC table, {regime} N_MM={n_mm}, intensity 2.5: {col}",
                        data_ref(S4_CSV, f"row {regime}/N={n_mm}/2.5, column {raw_col}", val, note=note,
                                 line=idx + 2 if idx is not None else None),
                        unit=unit, inc="I-10")
            F.observed(fid, table_claim(DOC_SYSTEMIC, line, cells, cells[header.index(col)], index, scale, col))

    abl = {r["label"].lower(): r for r in built["s4_ablation"].rows}
    code_lines = ctx.text(S4_SCRIPT).splitlines()
    header, rows = md_table(ctx, DOC_SYSTEMIC, r"^## 3\. Scientific Ablation Study")
    for line, cells in rows:
        label = re.sub(r"^\d+\.\s*", "", clean(cells[0])).strip()
        row = abl.get(label.lower())
        if row is None:
            continue
        code_line = next((i for i, l in enumerate(code_lines, start=1) if f'"{row["config"]}": {{' in l), None)
        for col, field, raw_key, scale in ABLATION_COLUMNS:
            if col not in header:
                continue
            if raw_key in ("mm", "inst", "mom"):
                ref = obs("reference", row[field], fmt(row[field]), "code", S4_SCRIPT,
                          f'ablations["{row["config"]}"]["{raw_key}"]', line=code_line,
                          excerpt=code_lines[code_line - 1].strip() if code_line else None)
            else:
                ref = data_ref(S4_JSON, f"ablation_study.{row['config']}.{raw_key}", row[field])
            fid = F.add(f"phase14.ablation.{row['config']}.{field}", "study_table",
                        f"SYSTEMIC ablation table, {label}: {col}", ref, inc="I-13")
            F.observed(fid, table_claim(DOC_SYSTEMIC, line, cells, cells[header.index(col)], 0, scale, col))


# --------------------------------------------------------------------------- facts: PPO / econometrics


def _sci(m: re.Match) -> tuple[float, float]:
    mant, exp = m.group(1), int(m.group(2))
    v, tol = parse_number(mant)
    return v * 10.0 ** exp, tol * 10.0 ** exp


def ppo_facts(F: Facts, built: dict[str, Built]) -> None:
    leg = F.ctx.json(S5_SUMMARY)
    h = leg.hypothesis_testing
    RA = "RESULT_ANALYSIS.md"
    F.claims(F.add("ppo.legacy.seeds", "ppo", "PPO seeds trained in the RESULT_ANALYSIS battery",
                   data_ref(S5_SUMMARY, "rl_seeds_trained", leg.rl_seeds_trained), unit="seeds", inc="I-24"),
             Claim(RA, r"(\d+) / \d+ Seeds Converged"), Claim(RA, r"Number of Seeds: (\d+) independent seeds"),
             Claim(RA, r"across all (\d+) seeds"), Claim(RA, r"bands across (\d+) seeds"))
    F.claims(F.add("ppo.legacy.eval_episodes", "ppo", "Out-of-sample evaluation episodes in the RESULT_ANALYSIS battery",
                   data_ref(S5_SUMMARY, "hypothesis_testing.num_eval_episodes", h.num_eval_episodes),
                   unit="episodes", inc="I-24"),
             Claim(RA, r"evaluated across (\d+) unseen"), Claim(RA, r"\(\$N = (\d[\d,]*)\$ evaluation episodes\)"))
    F.claims(F.add("ppo.legacy.aggregate_mean_pnl", "ppo", "PPO aggregate mean PnL in the RESULT_ANALYSIS battery",
                   data_ref(S5_SUMMARY, "hypothesis_testing.ppo_aggregate_mean_pnl", h.ppo_aggregate_mean_pnl),
                   unit="PnL", inc="I-24",
                   context=(data_ref(S5_SUMMARY, "hypothesis_testing.ppo_primary_mean_pnl",
                                     h.ppo_primary_mean_pnl, role="context"),)),
             Claim(RA, r"PPO Aggregate Mean PnL \| \$(-?\d[\d.]*)"))
    F.claims(F.add("ppo.legacy.welch_t", "ppo", "Welch t (PPO vs rule-based) in the RESULT_ANALYSIS battery",
                   data_ref(S5_SUMMARY, "hypothesis_testing.welch_t_stat_vs_rule_based", h.welch_t_stat_vs_rule_based),
                   inc="I-24"),
             Claim(RA, r"\| \$t = (-?\d[\d.]*)\$ \|"), Claim(RA, r"Welch's \$t\$-Statistic \| \$(-?\d[\d.]*)\$"))
    F.claims(F.add("ppo.legacy.ks_d", "ppo", "KS statistic (PPO vs rule-based) in the RESULT_ANALYSIS battery",
                   data_ref(S5_SUMMARY, "hypothesis_testing.ks_stat_vs_rule_based", h.ks_stat_vs_rule_based),
                   inc="I-24"),
             Claim(RA, r"\$D = (\d[\d.]*)\$"), Claim(RA, r"Kolmogorov-Smirnov \$D\$ \| \$(\d[\d.]*)\$"))

    s6 = next(r for r in built["ppo_s6_summary"].rows if r["scope"] == "ALL")
    F.claims(F.add("ppo.s6.welch_p", "ppo", "Welch p-value, PPO vs rule-based (S6, n=200)",
                   data_ref(PPO_SUMMARY, "welch_p_value", s6["welch_p"]), inc="I-24b"),
             Claim("IMPLEMENTATION_STATUS.md", r"\(\$p = (\d[\d.]*) \\times 10\^\{(-?\d+)\}\$", parse=_sci))
    F.claims(F.add("ppo.s6.cohens_d", "ppo", "Effect size reported for PPO vs rule-based (S6)",
                   data_ref(PPO_SUMMARY, "cohens_d", s6["cohens_d_paired"],
                            note="the file's cohens_d is the paired d_z, not the pooled Cohen's d"),
                   inc="I-24b",
                   context=(data_ref(PPO_CSV_PATH, "pooled Cohen's d recomputed from episodes",
                                     s6["cohens_d_pooled"], role="context"),)),
             Claim("IMPLEMENTATION_STATUS.md", r"Cohen's \$d = (\d[\d.]*)\$"))


PPO_CSV_PATH = "research/results/ppo_evaluation_results.csv"


def econometrics_facts(F: Facts) -> None:
    e = F.ctx.json(S5_SUMMARY).econometrics
    RA = "RESULT_ANALYSIS.md"
    F.claims(F.add("econ.legacy.vpin_max", "econometrics", "Peak VPIN in the RESULT_ANALYSIS battery",
                   data_ref(S5_SUMMARY, "econometrics.vpin_max", e.vpin_max), inc="I-22"),
             Claim(RA, r"\\text\{VPIN\}_\{\\max\} = (\d[\d.]*)"), Claim(RA, r"VPIN spikes to \$(\d[\d.]*)\$"))
    F.claims(F.add("econ.legacy.surface_alpha", "econometrics", "Price-impact surface order-size exponent alpha",
                   data_ref(S5_SUMMARY, "econometrics.surface_fit.alpha_power", e.surface_fit.alpha_power), inc="I-23"),
             Claim(RA, r"\\alpha = (\d[\d.]*), \\beta"), Claim(RA, r"Order Size Exponent \$\\alpha\$: \$(\d[\d.]*)\$"))
    F.claims(F.add("econ.legacy.surface_r2", "econometrics", "Price-impact surface R^2",
                   data_ref(S5_SUMMARY, "econometrics.surface_fit.r_squared", e.surface_fit.r_squared), inc="I-23"),
             Claim(RA, r"\| \$R\^2 = (\d[\d.]*)\$ \|"), Claim(RA, r"Coefficient of Determination \$R\^2\$: \$(\d[\d.]*)\$"))
    F.claims(F.add("econ.legacy.cvar_99", "econometrics", "CVaR 99%",
                   data_ref(S5_SUMMARY, "econometrics.tail_risk.cvar_99", e.tail_risk.cvar_99), inc="I-23"),
             Claim(RA, r"\\text\{CVaR\}_\{0\.99\} = (\d[\d.]*)"),
             Claim(RA, r"\(\$\\text\{CVaR\}_\{0\.99\}\$\): \$(\d[\d.]*)\$"))
    F.claims(F.add("econ.legacy.max_ar1", "econometrics", "Maximum AR(1) (critical slowing down)",
                   data_ref(S5_SUMMARY, "econometrics.csd_summary.max_ar1", float(e.csd_summary["max_ar1"])),
                   inc="I-23"),
             Claim(RA, r"up to \$(\d[\d.]*)\$"))
    F.claims(F.add("econ.legacy.runtime_sec", "econometrics", "Battery wall-clock runtime",
                   data_ref(S5_SUMMARY, "total_execution_seconds", F.ctx.json(S5_SUMMARY).total_execution_seconds),
                   unit="s", inc="I-23"),
             Claim(RA, r"Execution Horizon:\s*(\d[\d,.]*) seconds"))


# --------------------------------------------------------------------------- entry point


def build_report(ctx: Ctx, built: dict[str, Built], now: str) -> dict:
    _lines_cache.clear()
    docs = discover_docs(ctx)
    F = Facts(ctx)
    test_facts(F, docs)
    philox_facts(F, docs)
    throughput_facts(F)
    threshold_facts(F, built)
    study_table_facts(F, built)
    ppo_facts(F, built)
    econometrics_facts(F)
    facts = F.finish()

    def counts(fs: list[dict]) -> dict:
        return {s: sum(f["status"] == s for f in fs) for s in ("discrepancy", "consistent", "unverified",
                                                                "extraction_failed")}

    topics = sorted({f["topic"] for f in facts})
    return {
        "contract_version": S.CONTRACT_VERSION,
        "generated_at": now,
        "documents_scanned": docs,
        "counts": counts(facts),
        "counts_by_topic": {t: counts([f for f in facts if f["topic"] == t]) for t in topics},
        "facts": facts,
    }
