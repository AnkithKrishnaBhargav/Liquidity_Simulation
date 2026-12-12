#!/usr/bin/env python3
"""
Scalable Multi-Agent Limit Order Book & Liquidity Crisis Simulation Framework
Command-Line Interface (CLI) Entrypoint
"""

import sys
import os

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from python.cli.commands import (
    build_cli_parser,
    execute_run,
    execute_scale_bench,
    execute_batch,
    execute_train,
    execute_analyze,
    execute_report
)

def main():
    parser = build_cli_parser()
    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args()

    handlers = {
        "run": execute_run,
        "scale-bench": execute_scale_bench,
        "batch": execute_batch,
        "train": execute_train,
        "analyze": execute_analyze,
        "report": execute_report
    }

    handler = handlers.get(args.command)
    if handler:
        sys.exit(handler(args))
    else:
        parser.print_help()
        sys.exit(1)

if __name__ == "__main__":
    main()
