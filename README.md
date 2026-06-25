# EA-F-001 HANA KIM — Character Foundation Project
## Production FLUX LoRA Workflow | Author: Gowni Indra Reddy

---

## Quick Start

```bash
# 1. Upload the project folder to Vast.ai
scp -r hana_character_project/ user@vast_ai:/workspace/

# 2. Run the automated setup script on the Vast.ai instance
# (This installs dependencies, configures accelerate, and copies all 19 training/anchor images & captions)
bash /workspace/hana_character_project/training_config/vastai_setup.sh

# 3. Download FLUX.1-dev checkpoint to /workspace/models/flux/
# (Requires huggingface-cli login if black-forest-labs/FLUX.1-dev is gated)
huggingface-cli download black-forest-labs/FLUX.1-dev flux1-dev.safetensors --local-dir /workspace/models/flux

# 4. Train the LoRA model (2000 steps)
bash /workspace/train_hana.sh

# 5. Download the final LoRA model from:
# /workspace/hana_training/output/hana_kim_flux_lora_v1.safetensors

# 6. Import the workflow into ComfyUI
# Load: comfyui_workflows/hana_complete_workflow.json

# 7. Generate images
# Use prompts from: prompts/all_15_generation_prompts.txt
```

---

## Project Structure

```
hana_character_project/
│
├── character_id/
│   ├── identity_anchors/          ← 3 master reference images (use for IPAdapter)
│   │   ├── 01_front_neutral.jpg
│   │   ├── 02_three_quarter_left.jpg
│   │   └── 03_full_body_editorial.jpg
│   │
│   ├── train/                     ← 16 training images (1024x1024, cropped)
│   │   ├── 001_front_clean.jpg
│   │   ├── 002_front_editorial.jpg
│   │   ├── 003_three_quarter_right.jpg
│   │   ├── 004_half_body_neutral.jpg
│   │   ├── 005_half_body_side.jpg
│   │   ├── 006_waist_up_editorial.jpg
│   │   ├── 007_full_body_luxury.jpg
│   │   ├── 008_full_body_casual.jpg
│   │   ├── 009_campaign_front.jpg
│   │   ├── 010_campaign_three_quarter.jpg
│   │   ├── 011_campaign_waist_up.jpg
│   │   ├── 012_campaign_full_body.jpg
│   │   ├── 013_ecommerce_front.jpg
│   │   ├── 014_ecommerce_side.jpg
│   │   ├── 015_ecommerce_three_quarter.jpg
│   │   └── 016_ecommerce_full_body.jpg
│   │
│   ├── captions/                  ← 19 .txt caption files (train + anchors + val)
│   ├── validation/                ← 3 held-out validation images
│   ├── rejects/                   ← (empty — all 19 images passed QC)
│   │
│   ├── identity.yaml              ← CHARACTER DNA — complete identity spec
│   ├── config.json                ← LoRA training configuration
│   ├── master_prompt.txt          ← All pose/outfit/location tokens
│   └── negative_prompt.txt        ← Master negative prompt
│
├── comfyui_workflows/
│   └── hana_complete_workflow.json  ← Full FLUX + LoRA + IPAdapter + ControlNet workflow
│
├── prompts/
│   └── all_15_generation_prompts.txt  ← 15 complete generation prompts (ready to use)
│
├── training_config/
│   └── vastai_setup.sh            ← One-click Vast.ai training setup
│
├── technical_report/
│   └── technical_report.md        ← Full technical explanation (submission-ready)
│
└── README.md                      ← This file
```

---

## Character Identity — EA-F-001 Hana Kim

| Attribute | Value |
|---|---|
| Trigger token | `ea_f_001_hana_kim` |
| Age | 28 |
| Ethnicity | South Korean |
| Face | Balanced oval, elegant high cheekbones |
| Eyes | Deep brown almond, warm amber flecks |
| Hair | Dark chestnut, mid-back, luxury blowout |
| Skin | Light beige, neutral warm undertone, visible pores |
| Identity mark | **Beauty mark below left jawline** |
| Archetype | Vogue editorial luxury fashion model |

---

## Training Configuration Summary

| Parameter | Value |
|---|---|
| Base model | FLUX1-dev |
| LoRA rank | 64 |
| LoRA alpha | 32 |
| Training steps | 2000 |
| Learning rate | 1e-4 |
| Repeats per image | 12 |
| Effective training samples | 228 (19 × 12) |
| Resolution | 1024×1024 |
| GPU | RTX 4090 (24GB) |
| Estimated time | 40-60 min |
| Cost on Vast.ai | ~$0.40-0.50 USD |

---

## Generation Matrix — 15 Prompts Ready

| Pose | Studio | Hotel | Street |
|---|---|---|---|
| Front Portrait | ✅ GEN_01 | ✅ GEN_06 | ✅ GEN_11 |
| 3/4 Left | ✅ GEN_02 | ✅ GEN_07 | ✅ GEN_12 |
| 3/4 Right | ✅ GEN_03 | ✅ GEN_14 | ✅ GEN_10 |
| Walking | ✅ GEN_04 | — | ✅ GEN_09 |
| Over Shoulder | ✅ GEN_05 | ✅ GEN_08 | — |

---

## ComfyUI Workflow — Node Summary

| Node | Purpose |
|---|---|
| CheckpointLoaderSimple | Load FLUX1-dev |
| LoraLoader | Load Hana LoRA @ 0.85 strength |
| IPAdapterFaceID | Face identity lock from anchor image |
| DWPreprocessor | Extract pose skeleton from reference |
| ControlNetApplyAdvanced | Apply pose control @ 0.45-0.60 |
| KSampler | Generate (euler, sgm_uniform, 28 steps, CFG 3.5) |
| VAEDecode + SaveImage | Decode and save |

---

## Key Technical Decisions

**Why FLUX over SDXL?** FLUX's DiT architecture and T5-XXL text encoder bind identity tokens more strongly from fewer training images. Rectified flow trajectories produce cleaner gradient signals during LoRA training.

**Why LoRA rank 64?** Captures full facial identity without memorizing specific images. Rank 128 would overfit at 19 images.

**Why IPAdapter + LoRA (not one or the other)?** LoRA encodes structural identity in weights. IPAdapter provides per-generation visual anchoring. Together they create a robust two-layer identity system that catches drift that either alone would miss.

**Why ControlNet at 0.55 (not 1.0)?** Fashion editorial poses require organic variation. Maximum ControlNet strength produces stiff catalogue poses without the natural body language that makes editorial images feel authentic.

---

*EA-F-001 Hana Kim Character Foundation | Gowni Indra Reddy | Production Workflow v1.0*
