from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from utils.common import ensure_dir, load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge all metrics into summary.csv")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--prompt-metrics", type=str, default=None)
    parser.add_argument("--video-metrics-ours", type=str, default="results/video_metrics_ours.csv")
    parser.add_argument("--video-metrics-upper", type=str, default="results/video_metrics_upper.csv")
    parser.add_argument("--video-metrics-lower", type=str, default="results/video_metrics_lower.csv")
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def maybe_read_csv(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    prompt_metrics_path = Path(args.prompt_metrics or cfg["paths"]["prompt_metrics_csv"])
    output_path = Path(args.output or cfg["paths"]["summary_csv"])
    ensure_dir(output_path.parent)

    prompt_df = maybe_read_csv(prompt_metrics_path)
    ours_df = maybe_read_csv(args.video_metrics_ours)
    upper_df = maybe_read_csv(args.video_metrics_upper)
    lower_df = maybe_read_csv(args.video_metrics_lower)

    for name, df in [
        ("ours", ours_df),
        ("upper", upper_df),
        ("lower", lower_df),
    ]:
        if not df.empty:
            df.rename(
                columns={
                    "clip_frame_cosine": f"clip_frame_cosine_{name}",
                    "ssim": f"ssim_{name}",
                    "status": f"video_eval_status_{name}",
                },
                inplace=True,
            )

    summary = prompt_df.copy()
    for df in [ours_df, upper_df, lower_df]:
        if not df.empty:
            keep_cols = [c for c in df.columns if c == "id" or c.startswith("clip_frame_") or c.startswith("ssim_") or c.startswith("video_eval_status_")]
            summary = summary.merge(df[keep_cols], on="id", how="left")

    summary.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Saved summary: {output_path}")


if __name__ == "__main__":
    main()
