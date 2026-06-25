#!/bin/bash
##############################################################
#  VAST.AI TRAINING SETUP SCRIPT — EA-F-001 HANA KIM
#  Run this ONCE after spinning up your Vast.ai instance
#  GPU: RTX 4090 (24GB) or A100
#  Estimated training time: 40-60 minutes
##############################################################

set -e
echo "============================================"
echo "  HANA KIM FLUX LoRA — Vast.ai Setup"
echo "============================================"

# ── 1. SYSTEM SETUP ──────────────────────────────────────
echo "[1/8] Installing system dependencies..."
apt-get update -qq
apt-get install -y git python3-pip python3-venv wget unzip curl aria2 -qq

# ── 2. CLONE KOHYA-SS (FLUX LORA TRAINING) ───────────────
echo "[2/8] Cloning kohya_ss..."
cd /workspace
if [ ! -d "kohya_ss" ]; then
    git clone https://github.com/bmaltais/kohya_ss.git
fi
cd kohya_ss
pip install -r requirements.txt --quiet
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 --quiet

# ── 3. DOWNLOAD FLUX1-DEV ────────────────────────────────
echo "[3/8] Downloading FLUX1-dev (12GB — be patient)..."
mkdir -p /workspace/models/flux
# If you have HuggingFace token:
# huggingface-cli download black-forest-labs/FLUX.1-dev --local-dir /workspace/models/flux
# OR use aria2c for direct URL (replace with your actual CDN/HF URL):
echo "  -> Please manually download flux1-dev.safetensors to /workspace/models/flux/"
echo "  -> Run: huggingface-cli download black-forest-labs/FLUX.1-dev flux1-dev.safetensors --local-dir /workspace/models/flux"

# ── 4. SETUP PROJECT STRUCTURE ───────────────────────────
echo "[4/8] Setting up project structure..."
mkdir -p /workspace/hana_training/{dataset,output,logs,validation}
mkdir -p /workspace/hana_training/dataset/10_ea_f_001_hana_kim

if [ -d "/workspace/hana_character_project" ]; then
    echo "  -> Found project files at /workspace/hana_character_project."
    echo "  -> Copying 16 training images and 3 anchor images..."
    cp -r /workspace/hana_character_project/character_id/train/* /workspace/hana_training/dataset/10_ea_f_001_hana_kim/
    cp -r /workspace/hana_character_project/character_id/identity_anchors/* /workspace/hana_training/dataset/10_ea_f_001_hana_kim/
    
    echo "  -> Copying matching caption files..."
    for img in /workspace/hana_training/dataset/10_ea_f_001_hana_kim/*.jpg; do
        base=$(basename "$img" .jpg)
        if [ -f "/workspace/hana_character_project/character_id/captions/${base}.txt" ]; then
            cp "/workspace/hana_character_project/character_id/captions/${base}.txt" "/workspace/hana_training/dataset/10_ea_f_001_hana_kim/"
        fi
    done
    
    echo "  -> Copying validation files..."
    cp -r /workspace/hana_character_project/character_id/validation/* /workspace/hana_training/validation/
    for img in /workspace/hana_training/validation/*.jpg; do
        base=$(basename "$img" .jpg)
        if [ -f "/workspace/hana_character_project/character_id/captions/${base}.txt" ]; then
            cp "/workspace/hana_character_project/character_id/captions/${base}.txt" "/workspace/hana_training/validation/"
        fi
    done
    
    echo "  -> Done! Auto-populated dataset with \$(ls /workspace/hana_training/dataset/10_ea_f_001_hana_kim/*.jpg | wc -l) images and \$(ls /workspace/hana_training/dataset/10_ea_f_001_hana_kim/*.txt | wc -l) captions."
else
    echo "  -> Project directory not found at /workspace/hana_character_project."
    echo "  -> Please manually upload images and captions to: /workspace/hana_training/dataset/10_ea_f_001_hana_kim/"
    echo "  -> Upload train/* and identity_anchors/* as your 19 training images, and captions/*.txt for matching captions."
fi

# ── 5. ACCELERATE CONFIG ─────────────────────────────────
echo "[5/8] Configuring accelerate..."
cat > /workspace/accelerate_config.yaml << 'ACCEL'
compute_environment: LOCAL_MACHINE
debug: false
distributed_type: 'NO'
downcast_bf16: 'no'
gpu_ids: '0'
machine_rank: 0
main_training_function: main
mixed_precision: bf16
num_machines: 1
num_processes: 1
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
ACCEL

# ── 6. TRAINING CONFIG (SDXL_LORA FORMAT FOR FLUX) ──────
echo "[6/8] Writing training config..."
cat > /workspace/hana_training_config.toml << 'TOML'
[general]
enable_bucket = true
min_bucket_reso = 512
max_bucket_reso = 1024
bucket_reso_steps = 64

[[datasets]]
resolution = 1024
batch_size = 1

  [[datasets.subsets]]
  image_dir = "/workspace/hana_training/dataset/10_ea_f_001_hana_kim"
  caption_extension = ".txt"
  num_repeats = 12
TOML

# ── 7. WRITE TRAINING LAUNCH SCRIPT ──────────────────────
echo "[7/8] Writing launch script..."
cat > /workspace/train_hana.sh << 'TRAINSCRIPT'
#!/bin/bash
cd /workspace/kohya_ss

accelerate launch \
  --config_file /workspace/accelerate_config.yaml \
  flux_train_network.py \
  --pretrained_model_name_or_path="/workspace/models/flux/flux1-dev.safetensors" \
  --dataset_config="/workspace/hana_training_config.toml" \
  --output_dir="/workspace/hana_training/output" \
  --output_name="hana_kim_flux_lora_v1" \
  --save_model_as=safetensors \
  --network_module=networks.lora_flux \
  --network_dim=64 \
  --network_alpha=32 \
  --network_dropout=0.1 \
  --learning_rate=1e-4 \
  --lr_scheduler="cosine_with_restarts" \
  --lr_scheduler_num_cycles=3 \
  --lr_warmup_steps=100 \
  --max_train_steps=2000 \
  --save_every_n_steps=500 \
  --mixed_precision="bf16" \
  --gradient_checkpointing \
  --gradient_accumulation_steps=4 \
  --optimizer_type="AdamW8bit" \
  --noise_offset=0.05 \
  --multires_noise_iterations=6 \
  --multires_noise_discount=0.3 \
  --min_snr_gamma=5 \
  --loss_type=huber \
  --seed=42 \
  --max_token_length=225 \
  --logging_dir="/workspace/hana_training/logs" \
  --log_with=tensorboard \
  --log_prefix="hana_kim" \
  --cache_latents \
  --cache_latents_to_disk \
  --apply_t5_attn_mask
TRAINSCRIPT
chmod +x /workspace/train_hana.sh

# ── 8. INSTRUCTIONS ──────────────────────────────────────
echo ""
echo "============================================"
echo "  SETUP COMPLETE"
echo "============================================"
echo ""
echo "NEXT STEPS:"
echo ""
echo "  1. Verify your training dataset contains all 19 images (16 train + 3 anchors):"
echo "     Check: ls -l /workspace/hana_training/dataset/10_ea_f_001_hana_kim/"
echo "     If you didn't upload the folder structure, upload them manually using scp:"
echo "       scp -r character_id/train/* user@vastai:/workspace/hana_training/dataset/10_ea_f_001_hana_kim/"
echo "       scp -r character_id/identity_anchors/* user@vastai:/workspace/hana_training/dataset/10_ea_f_001_hana_kim/"
echo "       scp -r character_id/captions/*.txt user@vastai:/workspace/hana_training/dataset/10_ea_f_001_hana_kim/"
echo ""
echo "  2. Download FLUX1-dev:"
echo "     huggingface-cli download black-forest-labs/FLUX.1-dev flux1-dev.safetensors \\"
echo "       --local-dir /workspace/models/flux"
echo ""
echo "  3. Launch training:"
echo "     bash /workspace/train_hana.sh"
echo ""
echo "  4. Monitor training:"
echo "     tensorboard --logdir /workspace/hana_training/logs --port 6006"
echo ""
echo "  5. Download your LoRA when done:"
echo "     /workspace/hana_training/output/hana_kim_flux_lora_v1.safetensors"
echo ""
echo "  Estimated time: 40-60 min on RTX 4090"
echo "  Checkpoint saves: steps 500, 1000, 1500, 2000"
echo ""
