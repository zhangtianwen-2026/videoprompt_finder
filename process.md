## 验证性实验方案：视频 Prompt 逆向提取

------

### 整体流程

```
原始 Prompt 集-T2V 生成视频 → [VLM 提取 Prompt] → [语义对比]
                                                        ↓
                                              [T2V 重新生成视频] → [视频相似度对比]
```

------

### 一、数据集选择（极小规模，50 条）

**推荐直接使用 EvalCrafter 数据集**，原因：

- 已有 700 条 prompt + 对应生成视频，可直接 sample 50 条
- prompt 覆盖多类型（动作/场景/风格），有代表性
- 无需自己生成视频，节省算力

```bash
# EvalCrafter 数据集
https://github.com/EvalCrafter/EvalCrafter
# 或从 HuggingFace 拉取
huggingface-cli download EvalCrafter/evalcrafter --repo-type dataset
```

如果想自建数据（更干净可控），也可以从 **VBench prompt suite** 中随机抽 50 条，用 CogVideoX 本地生成，这样 prompt-video 对完全可控。

------

### 二、模型选型（单卡可行）

| 模块                       | 模型                 | VRAM 占用            | 说明                         |
| -------------------------- | -------------------- | -------------------- | ---------------------------- |
| **视频理解 / Prompt 提取** | Qwen2-VL-7B-Instruct | ~18GB (4090可跑)     | 原生支持视频输入，理解能力强 |
| **备选提取模型**           | InternVL2.5-8B       | ~20GB                | 中文友好，视频理解较强       |
| **视频生成**               | CogVideoX-5B         | ~24GB (需A800或量化) | 开源最强T2V之一，生成质量高  |
| **备选生成模型**           | Wan2.1-T2V-1.3B      | ~12GB                | 轻量，4090可跑，效果仍不错   |

> **4090 推荐组合**：Qwen2-VL-7B + Wan2.1-1.3B（分步跑，不同时加载） **A800 推荐组合**：Qwen2-VL-7B + CogVideoX-5B

------

### 三、实验步骤

#### Step 1：视频采帧 + Prompt 提取

从每个视频中均匀采 8 帧，送入 Qwen2-VL，用以下 Prompt 模板提取：

```python
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

system_prompt = """You are an expert at reverse-engineering AI video generation prompts. 
Given frames from an AI-generated video, reconstruct the most likely text prompt 
that was used to generate it. Be specific about: visual style, subjects, actions, 
camera movement, lighting, and mood. Output only the prompt, no explanation."""

user_message = {
    "role": "user",
    "content": [
        {"type": "video", "video": frame_list, "fps": 2},
        {"type": "text", "text": "What prompt was used to generate this video?"}
    ]
}
```

#### Step 2：语义相似度评估

```python
from sentence_transformers import SentenceTransformer, util
import clip

# 方法1：SBERT 语义相似度（主要指标）
sbert = SentenceTransformer('all-MiniLM-L6-v2')
emb_orig = sbert.encode(original_prompt)
emb_inv  = sbert.encode(inverted_prompt)
sbert_sim = util.cos_sim(emb_orig, emb_inv).item()

# 方法2：CLIP Text Embedding 相似度
clip_model, preprocess = clip.load("ViT-L/14")
tok_orig = clip.tokenize([original_prompt])
tok_inv  = clip.tokenize([inverted_prompt])
clip_sim = F.cosine_similarity(
    clip_model.encode_text(tok_orig),
    clip_model.encode_text(tok_inv)
).item()

# 方法3：CLIPScore（提取的prompt 对 原始视频帧 的对齐度）
# 衡量提取的prompt能否描述原始视频
```

#### Step 3：用提取的 Prompt 重新生成视频

```python
# CogVideoX 示例
from diffusers import CogVideoXPipeline

pipe = CogVideoXPipeline.from_pretrained(
    "THUDM/CogVideoX-5b",
    torch_dtype=torch.bfloat16
).to("cuda")

video_reconstructed = pipe(
    prompt=inverted_prompt,
    num_inference_steps=50,
    num_frames=49,
).frames[0]
```

#### Step 4：视频相似度评估

```python
import torch
import clip
from torchvision import transforms

def frame_clip_similarity(video_orig_frames, video_regen_frames):
    """逐帧 CLIP 特征余弦相似度，取均值"""
    model, preprocess = clip.load("ViT-L/14")
    sims = []
    for f1, f2 in zip(video_orig_frames, video_regen_frames):
        feat1 = model.encode_image(preprocess(f1).unsqueeze(0).cuda())
        feat2 = model.encode_image(preprocess(f2).unsqueeze(0).cuda())
        sims.append(F.cosine_similarity(feat1, feat2).item())
    return np.mean(sims)
```

------

### 四、Baseline 设计（关键，让结果有说服力）

| 条件            | 说明                                   | 预期效果                 |
| --------------- | -------------------------------------- | ------------------------ |
| **Lower bound** | 随机 prompt → 生成视频 vs 原始视频     | 最低相似度               |
| **Upper bound** | 原始 prompt → 重新生成视频 vs 原始视频 | 体现模型本身的随机性上界 |
| **Ours**        | 提取 prompt → 重新生成视频 vs 原始视频 | 希望接近 Upper bound     |

------

### 五、评估指标汇总

```
Prompt Level:
  - SBERT Cosine Similarity（主）
  - CLIP Text Similarity
  - CLIPScore (inverted_prompt ↔ original_video)

Video Level:
  - Frame-level CLIP Similarity（主）
  - SSIM（参考，帧级）
  - DINO feature similarity（可选，语义更鲁棒）
```

------

### 六、实验规模估算

| 阶段                               | 时间估算（4090） |
| ---------------------------------- | ---------------- |
| 50 视频采帧 + Qwen2-VL 提取 prompt | ~1.5 小时        |
| 语义指标计算                       | ~10 分钟         |
| 50 条 Wan2.1-1.3B 重新生成视频     | ~2-3 小时        |
| 视频相似度计算                     | ~15 分钟         |
| **总计**                           | **~5 小时**      |

------

### 七、代码结构建议

```
video_inversion_pilot/
├── data/
│   └── evalcrafter_50/        # 50条视频 + 原始prompt.json
├── step1_extract_prompt.py    # Qwen2-VL推理，输出inverted_prompts.json
├── step2_semantic_eval.py     # SBERT + CLIP text 相似度
├── step3_regen_video.py       # CogVideoX / Wan2.1 生成
├── step4_video_eval.py        # CLIP frame similarity
└── results/
    └── summary.csv            # 50条样本所有指标汇总
```

------

### 八、预期产出与意义

这个 pilot 实验能给你：

1. **验证可行性**：VLM 提取的 prompt 在语义上有多接近原始 prompt（SBERT sim 参考值：随机≈0.2，好结果≈0.6+）
2. **量化 semantic gap**：提取 prompt 重生成视频 vs upper bound 的差距，确定论文要攻克的核心 gap
3. **快速迭代 prompt 模板**：不同 extraction instruction 对结果影响很大，可以在 50 条上快速消融

这 50 条的结果将直接指导后续大规模实验的设计（多模态 reference 恢复、multi-shot program 恢复等）。