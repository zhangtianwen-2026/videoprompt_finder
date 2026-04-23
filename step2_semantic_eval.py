from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

from utils.common import detect_device, ensure_dir, load_yaml
from utils.io_utils import load_jsonl
from utils.metrics import clip_text_cosine, clipscore_text_video, sbert_cosine
from utils.video_utils import sample_frames_np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step2: Prompt semantic evaluation.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--input", type=str, default=None, help="inverted_prompts.jsonl")
    parser.add_argument("--output", type=str, default=None, help="prompt_metrics.csv")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    input_path = Path(args.input or cfg["paths"]["inverted_prompts_jsonl"])
    output_path = Path(args.output or cfg["paths"]["prompt_metrics_csv"])
    ensure_dir(output_path.parent)

    records = load_jsonl(input_path)
    if args.limit:
        records = records[: args.limit]

    device = detect_device()
    sbert = SentenceTransformer(cfg["models"]["sbert_model_id"], device=device)
    clip_model = CLIPModel.from_pretrained(cfg["models"]["clip_model_id"]).to(device)
    clip_processor = CLIPProcessor.from_pretrained(cfg["models"]["clip_model_id"])
    clip_model.eval()

    clipscore_frames = int(cfg["semantic_eval"]["clipscore_frames"])

    rows = []
    for rec in tqdm(records, desc="Semantic eval"):
        if rec.get("status") != "ok":
            continue
        original_prompt = str(rec["original_prompt"]).strip()
        inverted_prompt = str(rec["inverted_prompt"]).strip()
        video_path = Path(rec["video_path"])

        if not original_prompt or not inverted_prompt:
            continue

        sbert_sim = sbert_cosine(sbert, original_prompt, inverted_prompt)
        clip_text_sim = clip_text_cosine(clip_model, clip_processor, original_prompt, inverted_prompt, device)

        if video_path.exists():
            frames = sample_frames_np(video_path, clipscore_frames)
            clipscore = clipscore_text_video(clip_model, clip_processor, inverted_prompt, frames, device) if frames else float("nan")
        else:
            clipscore = float("nan")

        rows.append(
            {
                "id": rec["id"],
                "video_path": str(video_path),
                "original_prompt": original_prompt,
                "inverted_prompt": inverted_prompt,
                "sbert_cosine": sbert_sim,
                "clip_text_cosine": clip_text_sim,
                "clipscore_invprompt_vs_video": clipscore,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Saved semantic metrics to: {output_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
