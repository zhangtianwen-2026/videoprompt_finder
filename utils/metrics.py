from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sentence_transformers import SentenceTransformer, util
from skimage.metrics import structural_similarity as ssim
from transformers import CLIPModel, CLIPProcessor


def sbert_cosine(model: SentenceTransformer, text_a: str, text_b: str) -> float:
    emb_a = model.encode(text_a, convert_to_tensor=True)
    emb_b = model.encode(text_b, convert_to_tensor=True)
    return float(util.cos_sim(emb_a, emb_b).item())


def clip_text_cosine(
    model: CLIPModel,
    processor: CLIPProcessor,
    text_a: str,
    text_b: str,
    device: str,
) -> float:
    with torch.no_grad():
        inputs = processor(text=[text_a, text_b], return_tensors="pt", padding=True).to(device)
        text_features = model.get_text_features(**inputs)
        text_features = F.normalize(text_features, dim=-1)
        sim = (text_features[0] * text_features[1]).sum().item()
    return float(sim)


def clipscore_text_video(
    model: CLIPModel,
    processor: CLIPProcessor,
    text: str,
    video_frames_rgb: List[np.ndarray],
    device: str,
) -> float:
    images = [Image.fromarray(fr) for fr in video_frames_rgb]
    with torch.no_grad():
        text_inputs = processor(text=[text], return_tensors="pt", padding=True).to(device)
        txt = model.get_text_features(**text_inputs)
        txt = F.normalize(txt, dim=-1)

        img_inputs = processor(images=images, return_tensors="pt").to(device)
        img = model.get_image_features(**img_inputs)
        img = F.normalize(img, dim=-1)
        sims = (img @ txt.T).squeeze(-1)
    return float(sims.mean().item())


def clip_frame_similarity(
    model: CLIPModel,
    processor: CLIPProcessor,
    frames_a_rgb: List[np.ndarray],
    frames_b_rgb: List[np.ndarray],
    device: str,
) -> float:
    n = min(len(frames_a_rgb), len(frames_b_rgb))
    if n == 0:
        return float("nan")
    images_a = [Image.fromarray(frames_a_rgb[i]) for i in range(n)]
    images_b = [Image.fromarray(frames_b_rgb[i]) for i in range(n)]

    with torch.no_grad():
        inputs_a = processor(images=images_a, return_tensors="pt").to(device)
        inputs_b = processor(images=images_b, return_tensors="pt").to(device)
        feat_a = F.normalize(model.get_image_features(**inputs_a), dim=-1)
        feat_b = F.normalize(model.get_image_features(**inputs_b), dim=-1)
        sims = (feat_a * feat_b).sum(dim=-1)
    return float(sims.mean().item())


def frame_ssim(frames_a_rgb: List[np.ndarray], frames_b_rgb: List[np.ndarray]) -> float:
    n = min(len(frames_a_rgb), len(frames_b_rgb))
    if n == 0:
        return float("nan")
    vals = []
    for i in range(n):
        gray_a = _rgb2gray(frames_a_rgb[i])
        gray_b = _rgb2gray(frames_b_rgb[i])
        vals.append(ssim(gray_a, gray_b, data_range=255))
    return float(np.mean(vals))


def _rgb2gray(frame_rgb: np.ndarray) -> np.ndarray:
    return np.dot(frame_rgb[..., :3], np.array([0.299, 0.587, 0.114])).astype(np.uint8)
