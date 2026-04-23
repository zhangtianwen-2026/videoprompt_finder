from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from diffusers import CogVideoXPipeline, DiffusionPipeline
from tqdm import tqdm

from utils.common import detect_device, ensure_dir, load_yaml, set_seed
from utils.io_utils import load_jsonl
from utils.video_utils import write_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step3: Regenerate videos from prompts.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--input", type=str, default=None, help="inverted_prompts.jsonl")
    parser.add_argument("--output-dir", type=str, default="results/regenerated")
    parser.add_argument("--mode", choices=["ours", "upper", "lower"], default="ours")
    parser.add_argument("--backend", choices=["cogvideox", "wan"], default=None)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def load_backend_pipeline(backend: str, model_id: str, device: str, dtype: torch.dtype):
    if backend == "cogvideox":
        pipe = CogVideoXPipeline.from_pretrained(model_id, torch_dtype=dtype)
    elif backend == "wan":
        pipe = DiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    if device == "cuda":
        pipe = pipe.to("cuda")
    return pipe


def choose_prompt(mode: str, rec: Dict, random_pool: List[str]) -> str:
    if mode == "ours":
        return str(rec["inverted_prompt"])
    if mode == "upper":
        return str(rec["original_prompt"])
    if mode == "lower":
        candidates = [p for p in random_pool if p != str(rec["original_prompt"])]
        return random.choice(candidates if candidates else random_pool)
    raise ValueError(f"Invalid mode: {mode}")


def extract_frames_from_pipeline_output(out) -> List[np.ndarray]:
    if hasattr(out, "frames"):
        frames = out.frames[0]
    elif hasattr(out, "videos"):
        video_tensor = out.videos[0]
        if hasattr(video_tensor, "detach"):
            video_tensor = video_tensor.detach().cpu().float().numpy()
        if video_tensor.shape[0] in (3, 4):
            video_tensor = np.transpose(video_tensor[:3], (1, 2, 3, 0))
        frames = (np.clip(video_tensor, 0, 1) * 255).astype(np.uint8)
    else:
        raise RuntimeError("Pipeline output has neither 'frames' nor 'videos'.")

    if isinstance(frames, list):
        return [np.asarray(f).astype(np.uint8) for f in frames]
    return [frames[i].astype(np.uint8) for i in range(frames.shape[0])]


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    set_seed(int(cfg["experiment"]["seed"]))

    input_path = Path(args.input or cfg["paths"]["inverted_prompts_jsonl"])
    records = [r for r in load_jsonl(input_path) if r.get("status") == "ok"]
    if args.limit:
        records = records[: args.limit]
    if not records:
        raise RuntimeError("No valid records found in input.")

    backend = args.backend or cfg["regen"]["backend"]
    model_id = (
        cfg["models"]["t2v_model_id_cogvideox"]
        if backend == "cogvideox"
        else cfg["models"]["t2v_model_id_wan"]
    )

    device = detect_device()
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    pipe = load_backend_pipeline(backend, model_id, device, dtype)

    num_inference_steps = int(cfg["regen"]["num_inference_steps"])
    num_frames = int(cfg["regen"]["num_frames"])
    fps = int(cfg["regen"]["fps"])
    guidance_scale = float(cfg["regen"].get("guidance_scale", 6.0))

    root_out = Path(args.output_dir) / args.mode
    ensure_dir(root_out)
    rows = []

    prompt_pool = [str(r["original_prompt"]) for r in records]
    for rec in tqdm(records, desc=f"Regenerate ({args.mode})"):
        prompt = choose_prompt(args.mode, rec, prompt_pool)
        sample_id = str(rec["id"])
        output_video_path = root_out / f"{sample_id}.mp4"

        try:
            generator = torch.Generator(device="cuda" if device == "cuda" else "cpu").manual_seed(
                int(cfg["experiment"]["seed"])
            )
            out = pipe(
                prompt=prompt,
                num_inference_steps=num_inference_steps,
                num_frames=num_frames,
                guidance_scale=guidance_scale,
                generator=generator,
            )
            frames = extract_frames_from_pipeline_output(out)
            write_video(frames, output_video_path, fps=fps)
            status = "ok"
        except Exception as ex:
            status = f"error: {ex}"

        rows.append(
            {
                "id": sample_id,
                "mode": args.mode,
                "backend": backend,
                "model_id": model_id,
                "prompt_used": prompt,
                "original_video_path": rec["video_path"],
                "generated_video_path": str(output_video_path.as_posix()),
                "status": status,
            }
        )

    out_csv = Path("results") / f"regen_{args.mode}.csv"
    ensure_dir(out_csv.parent)
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved regeneration log: {out_csv}")


if __name__ == "__main__":
    main()
