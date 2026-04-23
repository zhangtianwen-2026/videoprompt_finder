from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from utils.common import detect_device, ensure_dir, load_yaml, set_seed
from utils.io_utils import append_jsonl, load_jsonl
from utils.video_utils import sample_frames_pil


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step1: Extract prompts from videos via Qwen2-VL.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def build_messages(system_prompt: str, sampled_frames, user_query: str):
    user_content = [{"type": "image", "image": frame} for frame in sampled_frames]
    user_content.append({"type": "text", "text": user_query})
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": user_content},
    ]


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    set_seed(int(cfg["experiment"]["seed"]))

    manifest_path = Path(args.manifest or cfg["paths"]["manifest_jsonl"])
    output_path = Path(args.output or cfg["paths"]["inverted_prompts_jsonl"])
    ensure_dir(output_path.parent)

    records = load_jsonl(manifest_path)
    if args.limit:
        records = records[: args.limit]

    done_ids = set()
    if args.resume and output_path.exists():
        for item in load_jsonl(output_path):
            done_ids.add(str(item["id"]))

    device = detect_device()
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model_id = cfg["models"]["extractor_model_id"]

    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
    )
    if device != "cuda":
        model = model.to(device)
    model.eval()

    frames_per_video = int(cfg["extract"]["frames_per_video"])
    max_new_tokens = int(cfg["extract"]["max_new_tokens"])
    temperature = float(cfg["extract"]["temperature"])
    top_p = float(cfg["extract"]["top_p"])
    system_prompt = cfg["extract"]["system_prompt"]
    user_query = "What prompt was used to generate this video?"

    for rec in tqdm(records, desc="Extracting prompts"):
        sample_id = str(rec["id"])
        if sample_id in done_ids:
            continue

        video_path = Path(rec["video_path"])
        if not video_path.exists():
            append_jsonl(
                output_path,
                {
                    "id": sample_id,
                    "video_path": str(video_path),
                    "original_prompt": rec["original_prompt"],
                    "inverted_prompt": "",
                    "status": "video_not_found",
                },
            )
            continue

        frames = sample_frames_pil(video_path, num_frames=frames_per_video)
        if not frames:
            append_jsonl(
                output_path,
                {
                    "id": sample_id,
                    "video_path": str(video_path),
                    "original_prompt": rec["original_prompt"],
                    "inverted_prompt": "",
                    "status": "empty_video",
                },
            )
            continue

        messages = build_messages(system_prompt, frames, user_query)
        chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[chat_text], images=frames, return_tensors="pt")
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
            )
        prompt_ids = generated[:, inputs["input_ids"].shape[1] :]
        inverted_prompt = processor.batch_decode(prompt_ids, skip_special_tokens=True)[0].strip()

        append_jsonl(
            output_path,
            {
                "id": sample_id,
                "video_path": str(video_path),
                "original_prompt": rec["original_prompt"],
                "inverted_prompt": inverted_prompt,
                "status": "ok",
            },
        )

    print(f"Done. Saved extraction results to: {output_path}")


if __name__ == "__main__":
    main()
