from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from utils.common import ensure_dir, load_yaml, set_seed
from utils.io_utils import write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare minimal prompt-video manifest (e.g., 50 samples).")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--metadata", type=str, required=True, help="Source metadata csv/json/jsonl path")
    parser.add_argument("--videos-dir", type=str, required=True, help="Directory containing all videos")
    parser.add_argument("--video-col", type=str, default="video")
    parser.add_argument("--prompt-col", type=str, default="prompt")
    parser.add_argument("--id-col", type=str, default="id")
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--output-manifest", type=str, default=None)
    return parser.parse_args()


def load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    raise ValueError(f"Unsupported metadata format: {suffix}")


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    seed = int(cfg["experiment"].get("seed", 42))
    set_seed(seed)

    df = load_table(Path(args.metadata))
    sample_size = args.sample_size or int(cfg["experiment"].get("sample_size", 50))
    if sample_size > len(df):
        sample_size = len(df)

    rows = df.sample(n=sample_size, random_state=seed).reset_index(drop=True)
    videos_dir = Path(args.videos_dir)

    output_manifest = Path(args.output_manifest or cfg["paths"]["manifest_jsonl"])
    ensure_dir(output_manifest.parent)

    records = []
    for idx, row in rows.iterrows():
        sample_id = str(row[args.id_col]) if args.id_col in row and pd.notna(row[args.id_col]) else str(idx)
        rel_video_path = str(row[args.video_col])
        full_video_path = videos_dir / rel_video_path
        if not full_video_path.exists():
            continue
        records.append(
            {
                "id": sample_id,
                "video_path": str(full_video_path.as_posix()),
                "original_prompt": str(row[args.prompt_col]),
            }
        )

    random.shuffle(records)
    write_jsonl(output_manifest, records)
    print(f"Saved {len(records)} samples to: {output_manifest}")


if __name__ == "__main__":
    main()
