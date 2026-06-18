#!/bin/bash
#SBATCH --job-name=exp3_lora_A_fx
#SBATCH --output=/scratch/m142402010-swapnilh/nllb_project/logs/exp3_lora_A_fx_%j.out
#SBATCH --error=/scratch/m142402010-swapnilh/nllb_project/logs/exp3_lora_A_fx_%j.err
#SBATCH --time=11:30:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --cpus-per-task=4

PROJECT=/scratch/m142402010-swapnilh/nllb_project
cd $PROJECT
mkdir -p logs

source activate nllb_env

TRAIN_CSV="$PROJECT/nllb_enhn/train_enhn.csv"
VAL_CSV="$PROJECT/nllb_enhn/valid_enhn.csv"
TEST_CSV="$PROJECT/nllb_enhn/test_enhn.csv"
EXT_TEST_CSV="$PROJECT/nllb_enhn/external_test_enhi.csv"

echo "======================================================"
echo " JOB 1 — LoRA-A Training (EN→Hindi only)"
echo " Job ID : $SLURM_JOB_ID  |  Node: $SLURMD_NODENAME"
echo " Start  : $(date)"
echo " LoRA r=32, alpha=64, target: q/k/v/out_proj"
echo " Base model frozen — only LoRA-A weights trained"
echo "======================================================"

python nllb_exp3_lora_routing_enhi_fixed.py \
    --mode finetune_A \
    --train_csv    "$TRAIN_CSV" \
    --val_csv      "$VAL_CSV" \
    --test_csv     "$TEST_CSV" \
    --ext_test_csv "$EXT_TEST_CSV" \
    --src_col      en \
    --tgt_col      hindi

EXIT_CODE=$?
echo "Job 1 (LoRA-A) exit code : $EXIT_CODE"
echo "Finished at              : $(date)"

# ── Auto-submit Job 3 (evaluate) only after BOTH Job 1 and Job 2 finish ──────
# Job 3 is submitted by job2 after it completes — see job2 script.
# If you want to run Job 3 manually after both finish, use:
#   sbatch job3_evaluate_exp3_lora.sh
