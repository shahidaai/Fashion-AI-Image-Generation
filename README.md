# EA-F-001 HANA KIM — Character Consistency & LoRA Production Workflow
## High-Fashion Editorial Model Pipeline | Author: Gowni Ushasree

---

[![Base Model: FLUX.1-dev](https://img.shields.io/badge/Base_Model-FLUX.1--dev-blue?style=for-the-badge&logo=huggingface)](https://huggingface.co/black-forest-labs/FLUX.1-dev)
[![Compute: Vast.ai](https://img.shields.io/badge/Compute-Vast.ai-orange?style=for-the-badge)](https://vast.ai/)
[![Orchestration: ComfyUI](https://img.shields.io/badge/Orchestration-ComfyUI-brightgreen?style=for-the-badge)](https://github.com/comfyanonymous/ComfyUI)
[![Trainer: Kohya_ss](https://img.shields.io/badge/Trainer-Kohya__ss-red?style=for-the-badge)](https://github.com/bmaltais/kohya_ss)

This repository contains the complete production-grade generative AI character consistency pipeline for fashion model character **EA-F-001 (Hana Kim)**. Using a small-dataset-optimized training strategy, this workflow combines a customized FLUX.1-dev LoRA model, IPAdapter FaceID visual anchors, and ControlNet DWPose structure controls inside a reusable ComfyUI orchestrator.

---

## ⚡ Quick Start (Vast.ai GPU Run)

Follow these steps to train the model on a remote Vast.ai instance (RTX 4090 / A100 recommended, ~45 minutes):

```bash
# 1. Upload the project folder from your local machine to Vast.ai
scp -P <port> -r hana_character_project root@<instance-ip>:/workspace/

# 2. Run the automated setup script on the Vast.ai instance
# (This installs kohya_ss, PyTorch, accelerate, and automatically moves the 19 dataset files)
bash /workspace/hana_character_project/training_config/vastai_setup.sh

# 3. Download the FLUX.1-dev base checkpoint
# (Requires huggingface-cli login for gated repository access)
huggingface-cli login
huggingface-cli download black-forest-labs/FLUX.1-dev flux1-dev.safetensors --local-dir /workspace/models/flux

# 4. Launch the training run (2000 steps)
bash /workspace/train_hana.sh

# 5. Download your finished LoRA model:
# Located at: /workspace/hana_training/output/hana_kim_flux_lora_v1.safetensors
```

---

## 📁 Repository Structure

```
hana_character_project/
│
├── character_id/
│   ├── identity_anchors/    ← 3 photographic reference images for IPAdapter
│   ├── train/               ← 16 high-resolution training source images
│   ├── captions/            ← 22 precise .txt captions (anchors + train + val)
│   ├── validation/          ← 3 held-out validation images for visual QC
│   │
│   ├── identity.yaml        ← Complete demographics & face geometry spec (DNA)
│   ├── config.json          ← LoRA training settings template
│   ├── master_prompt.txt    ← Base generation structure and tokens
│   └── negative_prompt.txt  ← Master negative prompt templates
│
├── comfyui_workflows/
│   └── hana_complete_workflow.json  ← Drag-and-drop ComfyUI workflow JSON
│
├── prompts/
│   └── all_15_generation_prompts.txt  ← 15 complete generation prompts
│
├── training_config/
│   └── vastai_setup.sh      ← Automated script for setting up Vast.ai
│
├── technical_report/
│   └── technical_report.md  ← Full technical submission report
│
└── README.md                ← This document
```

---

## 🧬 Character DNA (EA-F-001 Hana Kim)

| Attribute | Value / Specification | Role in Prompts |
|---|---|---|
| **Trigger Token** | `ea_f_001_hana_kim` | Primary activation token |
| **Demographics** | 28-year-old South Korean high-fashion model | Context and proportions |
| **Face Geometry** | Balanced oval face, elegant high cheekbones, soft jawline | Weight constraint anchor |
| **Eyes** | Deep brown almond shape with warm amber flecks | Gaze consistency |
| **Hair** | Dark chestnut, mid-back length, luxury blowout sheen | Styling lock |
| **Skin** | Light beige tone, neutral warm undertone, natural pores | Realism preservation |
| **Identity Mark** | **Beauty mark below left jawline** | **Primary visual anchor lock** |

---

## 🛠️ LoRA Training Configurations

Optimized for small datasets (19 images) to prevent overfitting while capturing fine textures:

| Parameter | Configuration Value | Rationale |
|---|---|---|
| **Base Model** | FLUX.1-dev | DiT architecture allows stronger semantic binding |
| **Network Dimensions** | Rank 64 / Alpha 32 | Captures facial structure without memorizing frames |
| **Training Steps** | 2000 steps (Batch size 1, grad accumulation 4) | Deep integration of unique features |
| **Learning Rate** | 1e-4 | Prevents catastrophic forgetting of base model |
| **LR Scheduler** | `cosine_with_restarts` (3 cycles) | Avoids local minima during training |
| **Noise Schedules** | Min-SNR Gamma = 5.0 | Prioritizes macro face features |
| **Noise Offsets** | Multi-resolution noise (6 iterations, 0.3 discount) | Resolves skin pores and fabric grain |
| **Caption Dropout** | 5% | Builds trigger token recall robustness |

---

## 🛡️ Three-Layer Consistency Architecture

Production character consistency operates through three independent, redundant layers to prevent identity drift under complex compositions:

```
┌─────────────────────────────────────────────────────────────┐
│                 Layer 1: Weight Encoding                    │
│  LoRA Model Weights (Rank 64 / Alpha 32)                    │
│  - Locks structural face geometry, skin tone, and hair type │
└──────────────────────────────┬──────────────────────────────┘
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                 Layer 2: Visual Anchoring                   │
│  IPAdapter FaceID (Weight 0.65 / 0.9 Face)                  │
│  - Guides active generation toward photographic anchors     │
└──────────────────────────────┬──────────────────────────────┘
                               ▼
┌─────────────────────────────────────────────────────────────┐
│               Layer 3: Semantic Reinforcement               │
│  Explicit Caption Prompts (Oval face, beauty mark, etc.)     │
│  - Reinforces details if weight activation is incomplete     │
└─────────────────────────────────────────────────────────────┘
```

---

## 📊 Evaluation Matrix (15 Editorial Prompts)

All 15 ready-to-run prompts combine the 5 poses, 5 outfits, and 3 locations:

| Pose | Studio (Backdrop) | Hotel Lobby (Opulent) | City Street (Urban) |
|---|---|---|---|
| **Front Portrait** | `GEN_01` (Ivory Silk) | `GEN_06` (White Blazer) | `GEN_11` (Black Turtleneck) |
| **3/4 Left** | `GEN_02` (Camel Coat) | `GEN_07` (Ivory Silk) | `GEN_12` (Cashmere Knit) |
| **3/4 Right** | `GEN_03` (White Blazer) | `GEN_14` (Camel Coat) | `GEN_10` (Cashmere Knit) |
| **Walking** | `GEN_04` (Black Turtleneck) | — | `GEN_09` (Camel) / `GEN_13` (Ivory) |
| **Over Shoulder** | `GEN_05` (Cashmere) / `GEN_15` (Black) | `GEN_08` (Camel Coat) | — |

---

## 🎛️ ComfyUI Production Workflow

The workflow JSON is located at `comfyui_workflows/hana_complete_workflow.json`.

### How to Load:
1. Open ComfyUI (version `0.3.x+` recommended).
2. Drag and drop `hana_complete_workflow.json` onto the canvas (or click **Load**).
3. Ensure the following custom nodes are installed via the ComfyUI Manager:
   * `ComfyUI-FLUX`
   * `ComfyUI-IPAdapter-plus`
   * `ComfyUI-ControlNet-Aux` (for DWPose preprocessor)
   * `ComfyUI-Advanced-ControlNet`

### Model Requirements:
*   **Checkpoint:** `flux1-dev.safetensors`
*   **LoRA:** `hana_kim_flux_lora_v1.safetensors` (loaded at `0.85` strength)
*   **IPAdapter:** `ip-adapter_flux_vitl.bin` (Face weight: `0.9`, global: `0.65`)
*   **ControlNet:** `control_v11p_sd15_openpose.pth` (loaded at `0.55` strength)
*   **Clip Vision:** `clip-vit-large-patch14.bin`
*   **VAE:** `ae.safetensors`
