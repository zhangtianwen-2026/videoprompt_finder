from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full video prompt inversion pipeline end-to-end.")
    parser.add_argument("--python", type=str, default=sys.executable, help="Python executable path")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--backend", choices=["cogvideox", "wan"], default="cogvideox")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["ours", "upper", "lower"],
        choices=["ours", "upper", "lower"],
        help="Which regeneration baselines to run",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional sample cap for quick dry-run")
    parser.add_argument("--skip-step1", action="store_true")
    parser.add_argument("--skip-step2", action="store_true")
    parser.add_argument("--skip-step3", action="store_true")
    parser.add_argument("--skip-step4", action="store_true")
    parser.add_argument("--skip-merge", action="store_true")
    return parser.parse_args()


def run_cmd(cmd: List[str]) -> None:
    print("\n[RUN]", " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with code {result.returncode}: {' '.join(cmd)}")


def main() -> None:
    args = parse_args()
    py = args.python
    cfg = args.config

    root = Path(__file__).resolve().parent

    if not args.skip_step1:
        cmd = [py, str(root / "step1_extract_prompt.py"), "--config", cfg, "--resume"]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        run_cmd(cmd)

    if not args.skip_step2:
        cmd = [py, str(root / "step2_semantic_eval.py"), "--config", cfg]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        run_cmd(cmd)

    regen_csvs = []
    if not args.skip_step3:
        for mode in args.modes:
            cmd = [
                py,
                str(root / "step3_regen_video.py"),
                "--config",
                cfg,
                "--mode",
                mode,
                "--backend",
                args.backend,
            ]
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            run_cmd(cmd)
            regen_csvs.append(str(root / "results" / f"regen_{mode}.csv"))
    else:
        regen_csvs = [str(root / "results" / f"regen_{mode}.csv") for mode in args.modes]

    if not args.skip_step4:
        for mode in args.modes:
            regen_csv = str(root / "results" / f"regen_{mode}.csv")
            cmd = [
                py,
                str(root / "step4_video_eval.py"),
                "--config",
                cfg,
                "--regen-csv",
                regen_csv,
            ]
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            run_cmd(cmd)

    if not args.skip_merge:
        merge_cmd = [
            py,
            str(root / "merge_results.py"),
            "--config",
            cfg,
        ]
        run_cmd(merge_cmd)

    print("\nAll requested stages completed.")
    print("Main output: results/summary.csv")


if __name__ == "__main__":
    main()
