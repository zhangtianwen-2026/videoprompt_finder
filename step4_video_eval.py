from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

from utils.common import detect_device, ensure_dir, load_yaml
from utils.metrics import clip_frame_similarity, frame_ssim
from utils.video_utils import sample_frames_np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step4: Video-level similarity evaluation.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--regen-csv", type=str, required=True, help="results/regen_*.csv")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    df = pd.read_csv(args.regen_csv)
    if args.limit:
        df = df.head(args.limit)

    mode = Path(args.regen_csv).stem.replace("regen_", "")
    output_path = Path(args.output or f"results/video_metrics_{mode}.csv")
    ensure_dir(output_path.parent)

    device = detect_device()
    clip_model = CLIPModel.from_pretrained(cfg["models"]["clip_model_id"]).to(device)
    clip_processor = CLIPProcessor.from_pretrained(cfg["models"]["clip_model_id"])
    clip_model.eval()

    eval_frames = int(cfg["video_eval"]["eval_frames"])
    rows = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Video eval ({mode})"):
        if str(row.get("status", "")).startswith("error"):
            continue
        orig = Path(str(row["original_video_path"]))
        gen = Path(str(row["generated_video_path"]))

        if not orig.exists() or not gen.exists():
            rows.append(
                {
                    "id": row["id"],
                    "mode": row["mode"],
                    "clip_frame_cosine": float("nan"),
                    "ssim": float("nan"),
                    "status": "missing_video",
                }
            )
            continue

        orig_frames = sample_frames_np(orig, eval_frames)
        gen_frames = sample_frames_np(gen, eval_frames)

        clip_sim = clip_frame_similarity(clip_model, clip_processor, orig_frames, gen_frames, device)
        ssim_val = frame_ssim(orig_frames, gen_frames)

        rows.append(
            {
                "id": row["id"],
                "mode": row["mode"],
                "clip_frame_cosine": clip_sim,
                "ssim": ssim_val,
                "status": "ok",
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Saved video metrics: {output_path}")


if __name__ == "__main__":
    main()
