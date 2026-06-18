#!/bin/bash
#SBATCH --job-name=exp3_lora_ev_mr
#SBATCH --output=/scratch/m142402010-swapnilh/nllb_project/logs/exp3_lora_ev_mr_%j.out
#SBATCH --error=/scratch/m142402010-swapnilh/nllb_project/logs/exp3_lora_ev_mr_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --cpus-per-task=4

PROJECT=/scratch/m142402010-swapnilh/nllb_project
cd $PROJECT

source activate nllb_env

TRAIN_CSV="$PROJECT/anuvaad/train.csv"
VAL_CSV="$PROJECT/anuvaad/valid.csv"
TEST_CSV="$PROJECT/anuvaad/test.csv"
EXT_TEST_CSV="$PROJECT/anuvaad/external_test_enmar.csv"

LORA_C_DIR="$PROJECT/nllb_exp3_lora_routing_enmr/lora_C_en_to_marathi"
LORA_D_DIR="$PROJECT/nllb_exp3_lora_routing_enmr/lora_D_marathi_to_en"

echo "======================================================"
echo " JOB 3 — LoRA Routing Evaluation (EN→MR and MR→EN)"
echo " Job ID : $SLURM_JOB_ID  |  Node: $SLURMD_NODENAME"
echo " Start  : $(date)"
echo " Results → results_exp3_lora_routing_enmr/ (no overwrite of EN-HI)"
echo "======================================================"

if [ ! -d "$LORA_C_DIR" ]; then
    echo "ERROR: LoRA-C checkpoint not found at $LORA_C_DIR"
    echo "Make sure Job 1 completed successfully."
    exit 1
fi

if [ ! -d "$LORA_D_DIR" ]; then
    echo "ERROR: LoRA-D checkpoint not found at $LORA_D_DIR"
    echo "Make sure Job 2 completed successfully."
    exit 1
fi

echo "LoRA-C checkpoint found: $LORA_C_DIR"
echo "LoRA-D checkpoint found: $LORA_D_DIR"

python nllb_exp3_lora_routing_enmr.py \
    --mode evaluate \
    --train_csv    "$TRAIN_CSV" \
    --val_csv      "$VAL_CSV" \
    --test_csv     "$TEST_CSV" \
    --ext_test_csv "$EXT_TEST_CSV" \
    --src_col      en \
    --tgt_col      mr \
    --lora_c_dir   "$LORA_C_DIR" \
    --lora_d_dir   "$LORA_D_DIR"

EXIT_CODE=$?
echo "Job 3 exit code : $EXIT_CODE"
echo "Finished at     : $(date)"

echo ""
echo "======================================================"
echo " Results saved in: $PROJECT/results_exp3_lora_routing_enmr/"
ls $PROJECT/results_exp3_lora_routing_enmr/ 2>/dev/null || echo "  (directory not found)"
echo "======================================================"
