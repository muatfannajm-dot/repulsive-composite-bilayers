"""
One-Command Verification & Reproduction Harness for:
  "Breaking the High-Tc Phase-Coherence Bottleneck in Repulsive Composite Bilayers"

Usage:
  python reproduce_all.py --verify    # Fast machine-precision test suite + MBE & FormalGen screening
  python reproduce_all.py --figures   # Regenerate all 6 PDF/PNG figures from checkpoints/
  python reproduce_all.py --all       # Run both --verify and --figures
"""

import argparse
import os
import subprocess
import sys
import time


VERIFY_COMMANDS = [
    ("1/6 Monolayer Peierls ED Ward Identity & C4 Suite", [sys.executable, "hubbard_vmc/test_stiffness_ed.py"]),
    ("2/6 Complex128 Parlett-Reid, SR Gradient & Holon-Doublon Fock Check", [sys.executable, "hubbard_vmc/test_complex_pfaffian.py"]),
    ("3/6 4-Channel Kubo-Backflow Exact 3x2x2 ED Benchmark (32.6% -> 92.9%)", [sys.executable, "hubbard_vmc/test_4ch_kubo_ed.py"]),
    ("4/6 4-Channel Kubo VMC Fock Algebra (1.8e-16) & ED Match", [sys.executable, "hubbard_vmc/test_kubo_4ch_vmc.py"]),
    ("5/6 Quantitative Oxide Heterostructure MBE Screening Matrix", [sys.executable, "hubbard_vmc/materials_screening.py"]),
    ("6/7 Phase 2 FormalGen 750-Chain Compositional Pruner (93.33% Reduction)", [sys.executable, "hubbard_vmc/formalgen_supercond.py"]),
    ("7/7 Phase 3 Exact SOC & 2-Orbital Slater-Kanamori ED Unit Tests (1e-16)", [sys.executable, "hubbard_vmc/soc_multiorb_ed.py"]),
]


def run_step(title: str, cmd: list):
    print(f"\n{'=' * 78}\n>>> {title}\n{'=' * 78}", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, check=False)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        print(f"!!! FAILED ({res.returncode}) after {dt:.1f}s: {' '.join(cmd)}", flush=True)
        sys.exit(res.returncode)
    print(f"--- PASSED in {dt:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Verify engines and regenerate publication figures.")
    parser.add_argument("--verify", action="store_true", help="Run all machine-precision unit tests & screening.")
    parser.add_argument("--figures", action="store_true", help="Regenerate all 7 PDF/PNG publication figures.")
    parser.add_argument("--all", action="store_true", help="Run both verification and figure generation.")
    args = parser.parse_args()

    if not (args.verify or args.figures or args.all):
        args.all = True

    t_start = time.perf_counter()
    if args.verify or args.all:
        for title, cmd in VERIFY_COMMANDS:
            run_step(title, cmd)

    if args.figures or args.all:
        run_step("Generate Publication Figures 1-5 (PDF + 300 DPI PNG)", [sys.executable, "paper/generate_figures.py"])
        run_step("Generate Phase 2 Publication Figure 6 (PDF + 300 DPI PNG)", [sys.executable, "paper/generate_phase2_figure.py"])
        run_step("Generate Phase 3 Publication Figure 7 (PDF + 300 DPI PNG)", [sys.executable, "paper/generate_phase3_figure.py"])

    print(f"\nALL REQUESTED STEPS PASSED in {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
