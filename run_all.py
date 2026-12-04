"""End-to-end runner for the Week 12 HELOC XAI Evaluation suite.

Executes all four experiments, disagreement hypothesis testing, and PDF report generation
in sequence. Individual experiments can also be run directly via `python3 experiments/<script>.py`.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
os.chdir(ROOT_DIR)

from experiments.agreement import run_agreement
from experiments.disagreement_analysis import run_disagreement_analysis
from experiments.faithfulness import run_faithfulness
from experiments.generate_report import generate_report
from experiments.sanity_checks import run_sanity_checks
from experiments.stability import run_stability


def main() -> None:
    print("=== Step 1/5: Experiment 1 - Sanity Checks ===")
    run_sanity_checks()

    print("\n=== Step 2/5: Experiment 2 - Faithfulness Evaluation ===")
    run_faithfulness()

    print("\n=== Step 3/5: Experiment 3 - Stability Evaluation ===")
    run_stability()

    print("\n=== Step 4/5: Experiment 4 - Agreement & Disagreement Analysis ===")
    run_agreement()
    run_disagreement_analysis()

    print("\n=== Step 5/5: Generating 5-Page Academic PDF Report ===")
    generate_report()
    print("\nAll experiments and report generation completed successfully.")


if __name__ == "__main__":
    main()

