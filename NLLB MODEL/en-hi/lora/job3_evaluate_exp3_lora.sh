#!/bin/bash
#SBATCH --job-name=exp3_lora_ev_fx
#SBATCH --output=/scratch/m142402010-swapnilh/nllb_project/logs/exp3_lora_ev_fx_%j.out
#SBATCH --error=/scratch/m142402010-swapnilh/nllb_project/logs/exp3_lora_ev_fx_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --cpus-per-task=4

PROJECT=/scratch/m142402010-swapnilh/nllb_project
cd $PROJECT

source activate nllb_env

TRAIN_CSV="$PROJECT/nllb_enhn/train_enhn.csv"
VAL_CSV="$PROJECT/nllb_enhn/valid_enhn.csv"
TEST_CSV="$PROJECT/nllb_enhn/test_enhn.csv"
EXT_TEST_CSV="$PROJECT/nllb_enhn/external_test_enhi.csv"

LORA_A_DIR="$PROJECT/nllb_exp3_lora_routing_fixed/lora_A_en_to_hindi"
LORA_B_DIR="$PROJECT/nllb_exp3_lora_routing_fixed/lora_B_hindi_to_en"

echo "======================================================"
echo " JOB 3 — LoRA Routing Evaluation (EN→HI and HI→EN)"
echo " Job ID : $SLURM_JOB_ID  |  Node: $SLURMD_NODENAME"
echo " Start  : $(date)"
echo "======================================================"

# ── Verify both LoRA checkpoints exist before evaluating ─────────────────────
if [ ! -d "$LORA_A_DIR" ]; then
    echo "ERROR: LoRA-A checkpoint not found at $LORA_A_DIR"
    echo "Make sure Job 1 completed successfully."
    exit 1
fi

if [ ! -d "$LORA_B_DIR" ]; then
    echo "ERROR: LoRA-B checkpoint not found at $LORA_B_DIR"
    echo "Make sure Job 2 completed successfully."
    exit 1
fi

echo "LoRA-A checkpoint found: $LORA_A_DIR"
echo "LoRA-B checkpoint found: $LORA_B_DIR"

python nllb_exp3_lora_routing_enhi_fixed.py \
    --mode evaluate \
    --train_csv    "$TRAIN_CSV" \
    --val_csv      "$VAL_CSV" \
    --test_csv     "$TEST_CSV" \
    --ext_test_csv "$EXT_TEST_CSV" \
    --src_col      en \
    --tgt_col      hindi \
    --lora_a_dir   "$LORA_A_DIR" \
    --lora_b_dir   "$LORA_B_DIR"

EXIT_CODE=$?
echo "Job 3 exit code : $EXIT_CODE"
echo "Finished at     : $(date)"

echo ""
echo "======================================================"
echo " Results saved in: $PROJECT/results_exp3_lora_routing_fixed/"
ls $PROJECT/results_exp3_lora_routing_fixed/ 2>/dev/null || echo "  (directory not found)"
echo "======================================================"
