#!/bin/bash
#SBATCH --job-name=exp3_lora_D
#SBATCH --output=/scratch/m142402010-swapnilh/nllb_project/logs/exp3_lora_D_%j.out
#SBATCH --error=/scratch/m142402010-swapnilh/nllb_project/logs/exp3_lora_D_%j.err
#SBATCH --time=11:30:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --cpus-per-task=4

PROJECT=/scratch/m142402010-swapnilh/nllb_project
cd $PROJECT
mkdir -p logs

source activate nllb_env

TRAIN_CSV="$PROJECT/anuvaad/train.csv"
VAL_CSV="$PROJECT/anuvaad/valid.csv"
TEST_CSV="$PROJECT/anuvaad/test.csv"
EXT_TEST_CSV="$PROJECT/anuvaad/external_test_enmar.csv"

echo "======================================================"
echo " JOB 2 — LoRA-D Training (Marathi→EN only)"
echo " Job ID : $SLURM_JOB_ID  |  Node: $SLURMD_NODENAME"
echo " Start  : $(date)"
echo " LoRA r=32, alpha=64, target: q/k/v/out_proj"
echo " Base model frozen — only LoRA-D weights trained"
echo " Output: nllb_exp3_lora_routing_enmr/ (no overwrite of EN-HI)"
echo "======================================================"

python nllb_exp3_lora_routing_enmr.py \
    --mode finetune_D \
    --train_csv    "$TRAIN_CSV" \
    --val_csv      "$VAL_CSV" \
    --test_csv     "$TEST_CSV" \
    --ext_test_csv "$EXT_TEST_CSV" \
    --src_col      en \
    --tgt_col      mr

EXIT_CODE=$?
echo "Job 2 (LoRA-D) exit code : $EXIT_CODE"
echo "Finished at              : $(date)"

echo ""
echo "Both LoRA-C and LoRA-D should now be trained."
echo "Submit evaluation job:"
echo "  sbatch job3_evaluate_exp3_lora_enmr.sh"
