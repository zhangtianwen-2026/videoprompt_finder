# Video Prompt Inversion Pilot (最小验证版)

这是一个按 `process.md` 实现的端到端验证实验代码，目标：

1. 从 prompt-video 数据集中抽样（默认 50）
2. 用视频理解模型反推 prompt
3. 做 prompt 语义指标对比
4. 用反推 prompt 重新生成视频
5. 做视频相似度指标对比并汇总

> 默认只提供代码，不会自动下载模型。你可在 AutoDL 上按需执行。

## 目录结构

```
.
├── configs/
│   └── experiment.yaml
├── data/
│   └── evalcrafter_50/
│       ├── videos/
│       └── manifest.jsonl
├── utils/
│   ├── common.py
│   ├── io_utils.py
│   ├── metrics.py
│   └── video_utils.py
├── prepare_dataset.py
├── step1_extract_prompt.py
├── step2_semantic_eval.py
├── step3_regen_video.py
├── step4_video_eval.py
├── merge_results.py
└── requirements.txt
```

## 1) 环境安装

```bash
pip install -r requirements.txt
```

## 2) 数据准备

你需要先整理一个 metadata（CSV/JSON/JSONL），包含至少这些列：

- `id`
- `video`（视频相对路径）
- `prompt`（原始 prompt）

然后生成 50 条 manifest：

```bash
python prepare_dataset.py \
  --metadata /path/to/metadata.csv \
  --videos-dir /path/to/all_videos \
  --video-col video \
  --prompt-col prompt \
  --id-col id
```

输出：`data/evalcrafter_50/manifest.jsonl`

每行格式示例：

```json
{"id":"123","video_path":"/abs/path/123.mp4","original_prompt":"..."}
```

## 3) Step1: 反推 Prompt

```bash
python step1_extract_prompt.py --resume
```

输出：`results/inverted_prompts.jsonl`

## 4) Step2: Prompt 语义评估

```bash
python step2_semantic_eval.py
```

输出：`results/prompt_metrics.csv`

指标：

- `sbert_cosine`
- `clip_text_cosine`
- `clipscore_invprompt_vs_video`

## 5) Step3: 视频重生成

### Ours（反推 prompt）

```bash
python step3_regen_video.py --mode ours --backend cogvideox
```

### Upper bound（原始 prompt）

```bash
python step3_regen_video.py --mode upper --backend cogvideox
```

### Lower bound（随机 prompt）

```bash
python step3_regen_video.py --mode lower --backend cogvideox
```

可选 `--backend wan`（请确保对应模型在 `diffusers` 中可正常加载）。

输出：

- `results/regenerated/{mode}/*.mp4`
- `results/regen_{mode}.csv`

## 6) Step4: 视频相似度评估

```bash
python step4_video_eval.py --regen-csv results/regen_ours.csv
python step4_video_eval.py --regen-csv results/regen_upper.csv
python step4_video_eval.py --regen-csv results/regen_lower.csv
```

输出：

- `results/video_metrics_ours.csv`
- `results/video_metrics_upper.csv`
- `results/video_metrics_lower.csv`

指标：

- `clip_frame_cosine`
- `ssim`

## 7) 汇总结果

```bash
python merge_results.py
```

输出：`results/summary.csv`

## 7.1) 一键串行运行（推荐）

如果你希望一条命令跑完整流程（Step1→Step2→Step3→Step4→Merge）：

```bash
python run_all.py --backend cogvideox
```

快速小样本冒烟：

```bash
python run_all.py --backend wan --limit 5
```

只跑 ours + upper：

```bash
python run_all.py --backend cogvideox --modes ours upper
```

从 Step3 开始继续（跳过前两步）：

```bash
python run_all.py --skip-step1 --skip-step2 --backend cogvideox
```

## 8) A800 / 4090 建议

- 4090：`Qwen2-VL-7B` + `Wan2.1-1.3B`（分步运行）
- A800：`Qwen2-VL-7B` + `CogVideoX-5B`
- 不要同时加载提取模型与生成模型

## 9) 常见问题

- 显存不足：减小 `configs/experiment.yaml` 中 `num_frames` / `num_inference_steps`
- 断点继续：Step1 支持 `--resume`
- 先小测：各步骤都可加 `--limit 5`
