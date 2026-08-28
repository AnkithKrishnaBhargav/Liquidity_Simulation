"""CLI: build an HTML report from existing run data (no re-simulation)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.analytics import AnalyticsEngine, ReportGenerator  # noqa: E402

_DEFAULT_OUTPUT = _REPO_ROOT / "data" / "runs"


def _resolve_run_dir(output_root: Path, run_id: str) -> Path:
    direct = Path(run_id)
    if direct.is_dir() and (direct / "ticks.csv").is_file():
        return direct
    candidate = output_root / run_id
    if candidate.is_dir():
        return candidate
    raise FileNotFoundError(f"run directory not found: {run_id}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate an HTML analytics report from existing tick logs."
    )
    parser.add_argument(
        "--run-id",
        action="append",
        required=True,
        dest="run_ids",
        help="Run directory name under --output-root (repeatable for cross-run)",
    )
    parser.add_argument(
        "--output-root",
        default=str(_DEFAULT_OUTPUT),
        help="Root that contains run directories (default: data/runs)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to write report.html (default: the first run directory)",
    )
    parser.add_argument(
        "--format",
        default="html",
        help="Report format (only html is supported)",
    )
    args = parser.parse_args(argv)

    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = (_REPO_ROOT / output_root).resolve()

    run_dirs: list[Path] = []
    for run_id in args.run_ids:
        try:
            run_dirs.append(_resolve_run_dir(output_root, run_id))
        except FileNotFoundError as exc:
            parser.error(str(exc))

    engine = AnalyticsEngine()
    analysis = engine.perform_analysis(run_dirs if len(run_dirs) > 1 else run_dirs[0])
    dest = Path(args.output_dir) if args.output_dir else run_dirs[0]
    generator = ReportGenerator(output_dir=dest)
    report_path = generator.generate_report(analysis, format=args.format)
    print(f"run_id={','.join(args.run_ids)}")
    print(f"wrote {report_path}")
    print(f"analysis {dest / 'analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
