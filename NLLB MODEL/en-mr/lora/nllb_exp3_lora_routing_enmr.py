"""
NLLB LoRA Routing — Experiment 3 (MoE-Inspired Architecture Novelty)
Supports : English ↔ Marathi  (en-mr and mr-en)
Evaluates: BLEU, chrF++, TER, BERTScore, COMET

CLUSTER-SAFE FEATURES (11-hour runtime limit):
──────────────────────────────────────────────────────────────────────
1. Checkpoint saved after EVERY epoch (not just best)
   → If job dies mid-training, resume from last epoch

2. Resume support via --resume flag
   → Automatically detects last saved epoch and continues

3. Time budget tracking
   → Warns if remaining time is insufficient
   → Skips evaluation if training used too much time

4. Separate SLURM job commands provided for each stage

ARCHITECTURE — LoRA Routing (MoE-Inspired):
──────────────────────────────────────────────────────────────────────
Base NLLB-600M: completely FROZEN
LoRA-C (r=32) : trained ONLY on EN→Marathi
LoRA-D (r=32) : trained ONLY on Marathi→EN

At inference: source language detected → correct LoRA activated
──────────────────────────────────────────────────────────────────────

SLURM COMMANDS:
──────────────────────────────────────────────────────────────────────
# Step 1: Train LoRA-C only (EN→Marathi)
python nllb_exp3_lora_routing_enmr.py \
    --train_csv /path/to/train.csv \
    --val_csv   /path/to/val.csv \
    --test_csv  /path/to/test.csv \
    --ext_test_csv /path/to/external_test.csv \
    --mode finetune_C

# Step 2: Train LoRA-D only (Marathi→EN)  — submit as separate job
python nllb_exp3_lora_routing_enmr.py \
    --train_csv /path/to/train.csv \
    --val_csv   /path/to/val.csv \
    --test_csv  /path/to/test.csv \
    --ext_test_csv /path/to/external_test.csv \
    --mode finetune_D

# Step 3: Evaluate both LoRAs  — submit after both above complete
python nllb_exp3_lora_routing_enmr.py \
    --train_csv /path/to/train.csv \
    --val_csv   /path/to/val.csv \
    --test_csv  /path/to/test.csv \
    --ext_test_csv /path/to/external_test.csv \
    --mode evaluate

# Resume if job was killed (example for LoRA-C)
python nllb_exp3_lora_routing_enmr.py \
    --train_csv /path/to/train.csv \
    --val_csv   /path/to/val.csv \
    --test_csv  /path/to/test.csv \
    --mode finetune_C \
    --resume

# Run everything in one job (only if dataset is small enough for 11hrs)
python nllb_exp3_lora_routing_enmr.py \
    --train_csv /path/to/train.csv \
    --val_csv   /path/to/val.csv \
    --test_csv  /path/to/test.csv \
    --ext_test_csv /path/to/external_test.csv \
    --mode both
──────────────────────────────────────────────────────────────────────
"""

import os
import json
import time
import argparse
import warnings
import logging

import torch
import pandas as pd
from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    get_linear_schedule_with_warmup,
)
from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel,
    TaskType,
)
from torch.utils.data import DataLoader
from datasets import Dataset, DatasetDict
from sacrebleu.metrics import BLEU, CHRF, TER
from bert_score import score as bert_score
from comet import load_from_checkpoint

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

MODEL_NAME = "/scratch/m142402010-swapnilh/nllb_project/nllb_hf"

LANG_PAIRS = {
    "en-mr": {
        "src_lang": "eng_Latn",
        "tgt_lang": "mar_Deva",
        "tgt_str":  "hi",
        "label":    "EN→Marathi",
        "lora":     "A",
    },
    "mr-en": {
        "src_lang": "mar_Deva",
        "tgt_lang": "eng_Latn",
        "tgt_str":  "en",
        "label":    "Marathi→EN",
        "lora":     "B",
    },
}

MAX_SOURCE_LENGTH = 128
MAX_TARGET_LENGTH = 128
BATCH_SIZE_TRAIN  = 12       # same as fixed LoRA EN-HI
BATCH_SIZE_EVAL   = 4
LEARNING_RATE     = 2e-5     # same as fixed LoRA EN-HI (was 3e-4)
NUM_EPOCHS        = 5
WARMUP_STEPS      = 500      # same as fixed LoRA EN-HI (was 200)
WEIGHT_DECAY      = 0.01

# ── LoRA Configuration ────────────────────────────────────────────────────────
LORA_R              = 32
LORA_ALPHA          = 64
LORA_DROPOUT        = 0.1
LORA_TARGET_MODULES = ["q_proj", "v_proj", "k_proj", "out_proj"]
# ─────────────────────────────────────────────────────────────────────────────

# ── Cluster time budget (seconds) ─────────────────────────────────────────────
MAX_RUNTIME_SEC       = 11 * 3600        # 11 hours total
EVAL_TIME_BUFFER_SEC  = 1.5 * 3600      # reserve 1.5 hours for evaluation
TRAINING_BUDGET_SEC   = MAX_RUNTIME_SEC - EVAL_TIME_BUFFER_SEC  # 9.5 hours
# When mode=both, split training budget between LoRA-C and LoRA-D
LORA_C_BUDGET_SEC     = TRAINING_BUDGET_SEC / 2   # 4.75 hours each
LORA_D_BUDGET_SEC     = TRAINING_BUDGET_SEC / 2
# ─────────────────────────────────────────────────────────────────────────────

OUTPUT_DIR  = "./nllb_exp3_lora_routing_enmr"
RESULTS_DIR = "./results_exp3_lora_routing_enmr"
COMET_PATH  = "/scratch/m142402010-swapnilh/nllb_project/comet_model/models--Unbabel--wmt22-comet-da/snapshots/2760a223ac957f30acfb18c8aa649b01cf1d75f2/checkpoints/model.ckpt"

LORA_C_DIR = os.path.join(OUTPUT_DIR, "lora_C_en_to_marathi")
LORA_D_DIR = os.path.join(OUTPUT_DIR, "lora_D_marathi_to_en")

for d in [OUTPUT_DIR, RESULTS_DIR, LORA_C_DIR, LORA_D_DIR]:
    os.makedirs(d, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def _read_csv(path, src_col, tgt_col, direction) -> Dataset:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"CSV not found: {path}")
    df = pd.read_csv(path).dropna(subset=[src_col, tgt_col])
    for col in (src_col, tgt_col):
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found in {path}. "
                f"Available: {list(df.columns)}")
    if direction == "en-mr":
        df = df.rename(columns={src_col: "source", tgt_col: "target"})
    else:
        df = df.rename(columns={tgt_col: "source", src_col: "target"})
    df = df[["source", "target"]].reset_index(drop=True)
    logger.info(f"  [{direction}] {os.path.basename(path)} — "
                f"{len(df):,} rows | "
                f"source[0]: '{str(df['source'].iloc[0])[:50]}' | "
                f"target[0]: '{str(df['target'].iloc[0])[:50]}'")
    return Dataset.from_pandas(df, preserve_index=False)


def load_split_csvs(train_csv, val_csv, test_csv,
                    src_col, tgt_col, ext_test_csv=None) -> dict:
    logger.info(f"\nLoading data | src_col='{src_col}' | tgt_col='{tgt_col}'")
    result = {}
    for direction in ["en-mr", "mr-en"]:
        logger.info(f"\n  Building [{direction}] dataset...")
        splits = {
            "train":      _read_csv(train_csv, src_col, tgt_col, direction),
            "validation": _read_csv(val_csv,   src_col, tgt_col, direction),
            "test":       _read_csv(test_csv,  src_col, tgt_col, direction),
        }
        if ext_test_csv and os.path.isfile(ext_test_csv):
            splits["external_test"] = _read_csv(
                ext_test_csv, src_col, tgt_col, direction)
        result[direction] = DatasetDict(splits)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 3. TOKENIZATION
# ─────────────────────────────────────────────────────────────────────────────

def tokenize_for_direction(dataset, tokenizer, src_lang, tgt_lang,
                            label) -> Dataset:
    def tokenize_fn(examples):
        tokenizer.src_lang = src_lang
        model_inputs = tokenizer(
            examples["source"], max_length=MAX_SOURCE_LENGTH,
            truncation=True, padding=False)
        tokenizer.src_lang = tgt_lang
        labels = tokenizer(
            examples["target"], max_length=MAX_TARGET_LENGTH,
            truncation=True, padding=False)
        model_inputs["labels"] = labels["input_ids"]
        tokenizer.src_lang = src_lang
        return model_inputs
    return dataset.map(
        tokenize_fn, batched=True,
        remove_columns=["source", "target"],
        desc=f"Tokenizing [{label}]")


# ─────────────────────────────────────────────────────────────────────────────
# 4. CHECKPOINT HELPERS — cluster-safe save/resume
# ─────────────────────────────────────────────────────────────────────────────

def save_epoch_checkpoint(lora_model, tokenizer, save_dir,
                           epoch, train_loss, val_loss,
                           is_best, lora_name):
    """
    Save checkpoint after every epoch.
    Keeps: epoch_N/ folder + best_model/ folder + training_state.json
    """
    # Save every-epoch checkpoint
    epoch_dir = os.path.join(save_dir, f"epoch_{epoch}")
    os.makedirs(epoch_dir, exist_ok=True)
    lora_model.save_pretrained(epoch_dir)
    tokenizer.save_pretrained(epoch_dir)

    # Save best checkpoint separately
    if is_best:
        best_dir = os.path.join(save_dir, "best_model")
        os.makedirs(best_dir, exist_ok=True)
        lora_model.save_pretrained(best_dir)
        tokenizer.save_pretrained(best_dir)
        logger.info(f"  ✓ [{lora_name}] Best model saved → {best_dir}")

    # Save training state for resume
    state_path = os.path.join(save_dir, "training_state.json")
    state = {
        "lora_name":        lora_name,
        "last_epoch":       epoch,
        "best_val_loss":    val_loss if is_best else None,
        "train_loss":       train_loss,
        "val_loss":         val_loss,
        "timestamp":        time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    # Load existing state to preserve best_val_loss across epochs
    if os.path.exists(state_path):
        with open(state_path) as f:
            prev = json.load(f)
        if not is_best:
            state["best_val_loss"] = prev.get("best_val_loss")
    with open(state_path, "w") as f:
        json.dump(state, f, indent=2)

    logger.info(f"  [{lora_name}] Epoch {epoch} checkpoint saved → {epoch_dir}")


def get_resume_epoch(save_dir) -> tuple:
    """
    Check if a previous training state exists.
    Returns (last_epoch, best_val_loss) or (0, inf) if no checkpoint.
    """
    state_path = os.path.join(save_dir, "training_state.json")
    if not os.path.exists(state_path):
        return 0, float("inf")
    with open(state_path) as f:
        state = json.load(f)
    last_epoch    = state.get("last_epoch", 0)
    best_val_loss = state.get("best_val_loss") or float("inf")
    logger.info(f"  Resume detected: last_epoch={last_epoch}, "
                f"best_val_loss={best_val_loss:.4f}")
    return last_epoch, best_val_loss


def load_latest_lora(base_model, save_dir, lora_name) -> PeftModel:
    """Load the most recently saved LoRA checkpoint for resuming."""
    # Find highest epoch_N directory
    epoch_dirs = [
        d for d in os.listdir(save_dir)
        if d.startswith("epoch_") and
        os.path.isdir(os.path.join(save_dir, d))
    ]
    if not epoch_dirs:
        raise FileNotFoundError(
            f"No epoch checkpoints found in {save_dir}")

    latest = sorted(epoch_dirs,
                    key=lambda x: int(x.split("_")[1]))[-1]
    ckpt_path = os.path.join(save_dir, latest)
    logger.info(f"  [{lora_name}] Resuming from: {ckpt_path}")
    return PeftModel.from_pretrained(base_model, ckpt_path)


# ─────────────────────────────────────────────────────────────────────────────
# 5. LORA MODEL BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_lora_model(base_model, lora_name):
    config = LoraConfig(
        task_type      = TaskType.SEQ_2_SEQ_LM,
        r              = LORA_R,
        lora_alpha     = LORA_ALPHA,
        target_modules = LORA_TARGET_MODULES,
        lora_dropout   = LORA_DROPOUT,
        bias           = "none",
    )
    lora_model = get_peft_model(base_model, config)
    trainable, total = lora_model.get_nb_trainable_parameters()
    logger.info(f"  [{lora_name}] Trainable: {trainable:,} / {total:,} "
                f"({100 * trainable / total:.3f}%) | "
                f"Base: FROZEN")
    return lora_model


# ─────────────────────────────────────────────────────────────────────────────
# 6. TRAIN ONE LORA — with cluster-safe checkpointing
# ─────────────────────────────────────────────────────────────────────────────

def train_one_lora(
    lora_model,
    train_dataset,
    val_dataset,
    tokenizer,
    save_dir,
    lora_name,
    direction,
    resume,
    time_budget_sec = None,   # None = no limit
) -> str:
    """
    Train one LoRA module on one direction.
    Saves checkpoint every epoch. Supports resume.
    Stops early if time_budget_sec is exceeded.
    """
    device = next(lora_model.parameters()).device
    job_start = time.time()

    collator = DataCollatorForSeq2Seq(
        tokenizer, model=lora_model,
        padding=True, label_pad_token_id=-100)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE_TRAIN,
        shuffle=True, collate_fn=collator)
    val_loader   = DataLoader(
        val_dataset,   batch_size=BATCH_SIZE_EVAL,
        shuffle=False, collate_fn=collator)

    # ── Resume logic ──────────────────────────────────────────────────────────
    start_epoch   = 1
    best_val_loss = float("inf")
    patience_counter = 0

    if resume:
        last_epoch, saved_best = get_resume_epoch(save_dir)
        if last_epoch > 0:
            start_epoch   = last_epoch + 1
            best_val_loss = saved_best
            logger.info(f"  [{lora_name}] Resuming from epoch {start_epoch}")
        else:
            logger.info(f"  [{lora_name}] No checkpoint found — starting fresh")

    if start_epoch > NUM_EPOCHS:
        logger.info(f"  [{lora_name}] Already completed {NUM_EPOCHS} epochs. "
                    "Skipping training.")
        return os.path.join(save_dir, "best_model")

    # ── Optimizer ─────────────────────────────────────────────────────────────
    trainable_params = [p for p in lora_model.parameters() if p.requires_grad]
    remaining_epochs = NUM_EPOCHS - start_epoch + 1
    total_steps      = len(train_loader) * remaining_epochs

    optimizer = torch.optim.AdamW(
        trainable_params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(WARMUP_STEPS, total_steps // 10),
        num_training_steps=total_steps)

    # ── Loss log ──────────────────────────────────────────────────────────────
    log_path  = os.path.join(save_dir, "loss_log.csv")
    log_exists = os.path.exists(log_path)
    with open(log_path, "a" if (resume and log_exists) else "w") as f:
        if not (resume and log_exists):
            f.write("lora_module,direction,epoch,train_loss,val_loss\n")

    patience = 2

    logger.info(f"\n{'='*60}")
    logger.info(f"  Training   : {lora_name}")
    logger.info(f"  Direction  : {LANG_PAIRS[direction]['label']}")
    logger.info(f"  Epochs     : {start_epoch} → {NUM_EPOCHS}")
    logger.info(f"  Train size : {len(train_dataset):,}")
    logger.info(f"  Val size   : {len(val_dataset):,}")
    logger.info(f"  LoRA r={LORA_R}, alpha={LORA_ALPHA}")
    if time_budget_sec:
        logger.info(f"  Time budget: {time_budget_sec/3600:.1f} hours")
    logger.info(f"{'='*60}")

    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        epoch_start = time.time()

        # ── Time budget check ─────────────────────────────────────────────────
        if time_budget_sec:
            elapsed = time.time() - job_start
            remaining = time_budget_sec - elapsed
            logger.info(f"  Time elapsed: {elapsed/3600:.2f}h | "
                        f"Remaining budget: {remaining/3600:.2f}h")
            if remaining < 1800:   # less than 30 min left
                logger.warning(
                    f"  Less than 30 min remaining in time budget. "
                    f"Stopping {lora_name} at epoch {epoch - 1}.")
                break

        # ── Train ─────────────────────────────────────────────────────────────
        lora_model.train()
        total_train = 0.0
        # ── fp16 mixed precision — ~2x faster training ────────────────────────
        scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
        progress = tqdm(train_loader,
                        desc=f"  [{lora_name}] Epoch {epoch}/{NUM_EPOCHS} TRAIN")
        for batch in progress:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                loss = lora_model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_train += loss.item()
            progress.set_postfix({"loss": f"{loss.item():.4f}"})
        avg_train = total_train / len(train_loader)

        # ── Validate ──────────────────────────────────────────────────────────
        lora_model.eval()
        total_val = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader,
                              desc=f"  [{lora_name}] Epoch {epoch} VAL"):
                batch = {k: v.to(device) for k, v in batch.items()}
                total_val += lora_model(**batch).loss.item()
        avg_val = total_val / len(val_loader)

        epoch_time = time.time() - epoch_start
        logger.info(f"  [{lora_name}] Epoch {epoch} → "
                    f"Train: {avg_train:.4f} | Val: {avg_val:.4f} | "
                    f"Time: {epoch_time/60:.1f}min")

        # Save loss log
        with open(log_path, "a") as f:
            f.write(f"{lora_name},{direction},{epoch},"
                    f"{avg_train:.6f},{avg_val:.6f}\n")

        # Determine if best
        is_best = avg_val < best_val_loss
        if is_best:
            best_val_loss    = avg_val
            patience_counter = 0
        else:
            patience_counter += 1

        # ── Save checkpoint every epoch ───────────────────────────────────────
        save_epoch_checkpoint(
            lora_model, tokenizer, save_dir,
            epoch, avg_train, avg_val,
            is_best, lora_name)

        # Early stopping
        if patience_counter >= patience:
            logger.info(f"  [{lora_name}] Early stopping at epoch {epoch}.")
            break

    best_dir = os.path.join(save_dir, "best_model")
    logger.info(f"\n[{lora_name}] Training complete. "
                f"Best val: {best_val_loss:.4f} → {best_dir}")
    return best_dir


# ─────────────────────────────────────────────────────────────────────────────
# 7. MAIN FINE-TUNING FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def finetune_lora_C(all_datasets, tokenizer, resume,
                     time_budget=None):
    """Train LoRA-C on EN→Marathi only."""
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg       = LANG_PAIRS["en-mr"]

    logger.info("\nTokenizing EN→Marathi data for LoRA-C...")
    tok_train = tokenize_for_direction(
        all_datasets["en-mr"]["train"], tokenizer,
        cfg["src_lang"], cfg["tgt_lang"], "EN→Marathi train")
    tok_val = tokenize_for_direction(
        all_datasets["en-mr"]["validation"], tokenizer,
        cfg["src_lang"], cfg["tgt_lang"], "EN→Marathi val")

    logger.info("\nLoading base model for LoRA-C...")
    base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)

    if resume and os.path.exists(
            os.path.join(LORA_C_DIR, "training_state.json")):
        logger.info("Resuming LoRA-C from checkpoint...")
        lora_C = load_latest_lora(base_model, LORA_C_DIR, "LoRA-C")
    else:
        logger.info("Building fresh LoRA-C...")
        lora_C = build_lora_model(base_model, "LoRA-C")

    train_one_lora(
        lora_model      = lora_C,
        train_dataset   = tok_train,
        val_dataset     = tok_val,
        tokenizer       = tokenizer,
        save_dir        = LORA_C_DIR,
        lora_name       = "LoRA-C",
        direction       = "en-mr",
        resume          = resume,
        time_budget_sec = time_budget,
    )
    del lora_C, base_model
    torch.cuda.empty_cache()
    logger.info("LoRA-C done. GPU memory freed.")


def finetune_lora_D(all_datasets, tokenizer, resume,
                     time_budget=None):
    """Train LoRA-D on Marathi→EN only."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg    = LANG_PAIRS["mr-en"]

    logger.info("\nTokenizing Marathi→EN data for LoRA-D...")
    tok_train = tokenize_for_direction(
        all_datasets["mr-en"]["train"], tokenizer,
        cfg["src_lang"], cfg["tgt_lang"], "Marathi→EN train")
    tok_val = tokenize_for_direction(
        all_datasets["mr-en"]["validation"], tokenizer,
        cfg["src_lang"], cfg["tgt_lang"], "Marathi→EN val")

    logger.info("\nLoading base model for LoRA-D...")
    base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)

    if resume and os.path.exists(
            os.path.join(LORA_D_DIR, "training_state.json")):
        logger.info("Resuming LoRA-D from checkpoint...")
        lora_D = load_latest_lora(base_model, LORA_D_DIR, "LoRA-D")
    else:
        logger.info("Building fresh LoRA-D...")
        lora_D = build_lora_model(base_model, "LoRA-D")

    train_one_lora(
        lora_model      = lora_D,
        train_dataset   = tok_train,
        val_dataset     = tok_val,
        tokenizer       = tokenizer,
        save_dir        = LORA_D_DIR,
        lora_name       = "LoRA-D",
        direction       = "mr-en",
        resume          = resume,
        time_budget_sec = time_budget,
    )
    del lora_D, base_model
    torch.cuda.empty_cache()
    logger.info("LoRA-D done. GPU memory freed.")


# ─────────────────────────────────────────────────────────────────────────────
# 8. LORA ROUTER
# ─────────────────────────────────────────────────────────────────────────────

class LoRARouter:
    """Routes input to LoRA-C (EN→Marathi) or LoRA-D (Marathi→EN)."""

    def __init__(self, lora_c_dir, lora_d_dir, device):
        self.device = device

        # Use best_model if available, else latest epoch
        def _get_ckpt(lora_dir, name):
            best = os.path.join(lora_dir, "best_model")
            if os.path.isdir(best):
                logger.info(f"  [{name}] Loading best_model from {best}")
                return best
            # fallback to latest epoch
            epoch_dirs = sorted([
                d for d in os.listdir(lora_dir)
                if d.startswith("epoch_")],
                key=lambda x: int(x.split("_")[1]))
            if epoch_dirs:
                path = os.path.join(lora_dir, epoch_dirs[-1])
                logger.info(f"  [{name}] Loading latest epoch: {path}")
                return path
            raise FileNotFoundError(
                f"No checkpoint found in {lora_dir}")

        ckpt_A = _get_ckpt(lora_c_dir, "LoRA-C")
        ckpt_B = _get_ckpt(lora_d_dir, "LoRA-D")

        logger.info("\nLoading LoRA Router...")
        self.lora_C = PeftModel.from_pretrained(
            AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME),
            ckpt_A).to(device)
        self.lora_D = PeftModel.from_pretrained(
            AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME),
            ckpt_B).to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(ckpt_A)

        self.lora_C.eval()
        self.lora_D.eval()
        logger.info("  Router ready.")

    def route(self, src_lang):
        """English source → LoRA-C | Hindi source → LoRA-D"""
        return self.lora_C if src_lang == "eng_Latn" else self.lora_D

    def translate(self, sentences, src_lang, tgt_lang,
                  batch_size=BATCH_SIZE_EVAL) -> tuple:
        model      = self.route(src_lang)
        tokenizer  = self.tokenizer
        forced_bos = tokenizer.lang_code_to_id[tgt_lang]
        tokenizer.src_lang = src_lang

        translations = []
        start = time.time()
        for i in tqdm(range(0, len(sentences), batch_size),
                      desc=f"  Translating [{src_lang}→{tgt_lang}]"):
            batch  = sentences[i: i + batch_size]
            inputs = tokenizer(
                batch, return_tensors="pt", padding=True,
                truncation=True, max_length=MAX_SOURCE_LENGTH,
            ).to(self.device)
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    forced_bos_token_id=forced_bos,
                    max_length=MAX_TARGET_LENGTH,
                    num_beams=4, early_stopping=True)
            translations.extend(
                tokenizer.batch_decode(generated, skip_special_tokens=True))
        return translations, time.time() - start


# ─────────────────────────────────────────────────────────────────────────────
# 9. BASELINE TRANSLATION
# ─────────────────────────────────────────────────────────────────────────────

def translate_batch(sentences, model, tokenizer, src_lang, tgt_lang,
                    batch_size=BATCH_SIZE_EVAL) -> tuple:
    device = next(model.parameters()).device
    model.eval()
    tokenizer.src_lang = src_lang
    forced_bos = tokenizer.lang_code_to_id[tgt_lang]
    translations = []
    start = time.time()
    for i in tqdm(range(0, len(sentences), batch_size),
                  desc="  Translating [baseline]"):
        batch  = sentences[i: i + batch_size]
        inputs = tokenizer(
            batch, return_tensors="pt", padding=True,
            truncation=True, max_length=MAX_SOURCE_LENGTH,
        ).to(device)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                forced_bos_token_id=forced_bos,
                max_length=MAX_TARGET_LENGTH,
                num_beams=4, early_stopping=True)
        translations.extend(
            tokenizer.batch_decode(generated, skip_special_tokens=True))
    return translations, time.time() - start


# ─────────────────────────────────────────────────────────────────────────────
# 10. METRICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_sacrebleu(hyps, refs) -> dict:
    bleu = BLEU(tokenize="flores200")
    chrf = CHRF(word_order=2)
    ter  = TER()
    return {
        "BLEU":    round(bleu.corpus_score(hyps, [refs]).score, 4),
        "chrF++":  round(chrf.corpus_score(hyps, [refs]).score, 4),
        "TER":     round(ter.corpus_score(hyps,  [refs]).score,  4),
        "BLEU_bp": round(bleu.corpus_score(hyps, [refs]).bp,     4),
    }


def compute_bertscore(hyps, refs, lang="hi") -> dict:
    logger.info("  Computing BERTScore...")
    P, R, F1 = bert_score(
        list(hyps), list(refs), lang=lang,
        model_type="bert-base-multilingual-cased",
        verbose=False, all_layers=False)
    return {
        "BERTScore_P":  round(P.mean().item(),  4),
        "BERTScore_R":  round(R.mean().item(),  4),
        "BERTScore_F1": round(F1.mean().item(), 4),
    }


def compute_comet(sources, hyps, refs) -> dict:
    logger.info("  Computing COMET...")
    try:
        cm = load_from_checkpoint(COMET_PATH)
        data = [{"src": s, "mt": h, "ref": r}
                for s, h, r in zip(sources, hyps, refs)]
        out  = cm.predict(data, batch_size=32,
                          gpus=1 if torch.cuda.is_available() else 0)
        return {"COMET": round(out.system_score, 4)}
    except Exception as e:
        logger.warning(f"  COMET failed: {e}")
        return {"COMET": None}


# ─────────────────────────────────────────────────────────────────────────────
# 11. EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_one(model_label, direction, test_dataset,
                  translate_fn, skip_comet=False) -> dict:
    cfg        = LANG_PAIRS[direction]
    sources    = list(test_dataset["source"])
    references = list(test_dataset["target"])

    logger.info(f"\n{'='*60}")
    logger.info(f"  Model      : {model_label}")
    logger.info(f"  Direction  : {direction} ({cfg['label']})")
    logger.info(f"  src_lang   : {cfg['src_lang']}")
    logger.info(f"  tgt_lang   : {cfg['tgt_lang']}")
    logger.info(f"  Samples    : {len(sources):,}")
    logger.info(f"  source[0]  : {sources[0][:80]}")
    logger.info(f"{'='*60}")

    hyps, elapsed = translate_fn(sources, cfg["src_lang"], cfg["tgt_lang"])
    throughput    = len(sources) / elapsed if elapsed > 0 else 0

    logger.info(f"  Done in {elapsed:.1f}s ({throughput:.1f} sent/s)")
    logger.info(f"  hyp[0]: {hyps[0][:80]}")

    results = {
        "model":                   model_label,
        "direction":               direction,
        "direction_label":         cfg["label"],
        "lora_module": (f"LoRA-{cfg['lora']}"
                        if model_label != "base" else "none"),
        "n_sentences":             len(sources),
        "time_seconds":            round(elapsed, 2),
        "throughput_sent_per_sec": round(throughput, 2),
    }

    logger.info("  Computing BLEU / chrF++ / TER...")
    results.update(compute_sacrebleu(hyps, references))
    results.update(compute_bertscore(hyps, references, lang=cfg["tgt_str"]))
    results.update(
        compute_comet(sources, hyps, references)
        if not skip_comet else {"COMET": None})

    # Save translations
    trans_path = os.path.join(
        RESULTS_DIR, f"translations_{model_label}_{direction}.csv")
    pd.DataFrame({
        "source": sources, "reference": references, "hypothesis": hyps
    }).to_csv(trans_path, index=False, encoding="utf-8")
    logger.info(f"  Translations → {trans_path}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 12. LOSS CURVE PLOT
# ─────────────────────────────────────────────────────────────────────────────

def plot_loss_curves():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Experiment 3 — LoRA Routing Loss Curves  (r={LORA_R})\n"
        "LoRA-C: EN→Marathi  |  LoRA-D: Marathi→EN",
        fontsize=13, fontweight="bold")

    configs = [
        (axes[0][0], LORA_C_DIR, "LoRA-C (EN→Marathi)", "train_loss",
         "#e74c3c", "-",  "Training Loss"),
        (axes[0][1], LORA_C_DIR, "LoRA-C (EN→Marathi)", "val_loss",
         "#e74c3c", "--", "Validation Loss"),
        (axes[1][0], LORA_D_DIR, "LoRA-D (Marathi→EN)", "train_loss",
         "#3498db", "-",  "Training Loss"),
        (axes[1][1], LORA_D_DIR, "LoRA-D (Marathi→EN)", "val_loss",
         "#3498db", "--", "Validation Loss"),
    ]

    for ax, lora_dir, name, col, color, ls, ylabel in configs:
        log_path = os.path.join(lora_dir, "loss_log.csv")
        if not os.path.exists(log_path):
            ax.set_title(f"{name} — log not found")
            continue
        df     = pd.read_csv(log_path)
        epochs = df["epoch"].tolist()
        ax.plot(epochs, df[col].tolist(),
                marker="o", color=color, linewidth=2, linestyle=ls)
        ax.set_title(f"{name} — {ylabel}", fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_xticks(epochs)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "loss_curves_exp3_lora_routing_enmr.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Loss curves saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# 13. RESULTS REPORTING
# ─────────────────────────────────────────────────────────────────────────────

def print_results_table(all_results):
    df   = pd.DataFrame(all_results)
    cols = ["model", "direction", "direction_label", "lora_module",
            "n_sentences", "BLEU", "chrF++", "TER",
            "BERTScore_F1", "COMET",
            "time_seconds", "throughput_sent_per_sec"]
    df = df[[c for c in cols if c in df.columns]]

    print("\n" + "="*120)
    print("EXPERIMENT 3 — LORA ROUTING (MoE-Inspired): RESULTS")
    print("="*120)
    print(df.to_string(index=False))
    print("="*120)

    for direction in ["en-mr", "mr-en"]:
        sub       = df[df["direction"] == direction]
        base_rows = sub[sub["model"] == "base"]
        ft_rows   = sub[sub["model"] == "lora-routing-mr"]
        if base_rows.empty or ft_rows.empty:
            continue
        cfg      = LANG_PAIRS[direction]
        base_row = base_rows.iloc[0]
        ft_row   = ft_rows.iloc[0]
        print(f"\n[{cfg['label']}] Improvement "
              f"(LoRA-{cfg['lora']} vs base):")
        for metric in ["BLEU", "chrF++", "BERTScore_F1", "COMET"]:
            if metric in df.columns:
                b = base_row.get(metric)
                f = ft_row.get(metric)
                if b is not None and f is not None:
                    delta = f - b
                    sign  = "+" if delta >= 0 else ""
                    print(f"   {metric:<18}: {b:.4f} → {f:.4f}  "
                          f"({sign}{delta:.4f})")


def save_results(all_results):
    # ── changed filename as requested ─────────────────────────────────────────
    json_path = os.path.join(RESULTS_DIR, "all_results_exp3_lora_enmr.json")
    csv_path  = os.path.join(RESULTS_DIR, "all_results_exp3_lora_enmr.csv")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    pd.DataFrame(all_results).to_csv(csv_path, index=False)
    logger.info(f"Results saved → {json_path} and {csv_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 14. ARGUMENT PARSING
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Experiment 3 — LoRA Routing for NLLB en↔mr",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["finetune_C", "finetune_D", "finetune", "evaluate", "both"],
        default="both",
        help=(
            "finetune_C  : train LoRA-C only (EN→Marathi)  ← separate SLURM job\n"
            "finetune_D  : train LoRA-D only (Marathi→EN)  ← separate SLURM job\n"
            "finetune    : train both LoRA-C then LoRA-D  in one job\n"
            "evaluate    : evaluate only (both LoRAs must be trained)\n"
            "both        : train both + evaluate in one job\n"
        ),
    )
    parser.add_argument("--train_csv",     type=str, required=True)
    parser.add_argument("--val_csv",       type=str, required=True)
    parser.add_argument("--test_csv",      type=str, required=True)
    parser.add_argument("--ext_test_csv",  type=str, default=None)
    parser.add_argument("--src_col",       type=str, default="en",
                        help="English column name (default: Source)")
    parser.add_argument("--tgt_col",       type=str, default="mr",
                        help="Hindi column name (default: Reference)")
    parser.add_argument("--lora_c_dir",    type=str, default=LORA_C_DIR)
    parser.add_argument("--lora_d_dir",    type=str, default=LORA_D_DIR)
    parser.add_argument("--skip_comet",    action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from last saved epoch checkpoint")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# 15. MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args       = parse_args()
    job_start  = time.time()

    logger.info(f"Device      : {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    logger.info(f"Model       : {MODEL_NAME}")
    logger.info(f"Mode        : {args.mode}")
    logger.info(f"LoRA r      : {LORA_R}  |  alpha: {LORA_ALPHA}")
    logger.info(f"Resume      : {args.resume}")
    logger.info(f"Output dir  : {OUTPUT_DIR}")
    logger.info(f"Results dir : {RESULTS_DIR}")
    logger.info(f"src_col     : {args.src_col}")
    logger.info(f"tgt_col     : {args.tgt_col}")
    if args.mode == "both":
        logger.info(f"Time budget : {MAX_RUNTIME_SEC/3600:.1f}h total | "
                    f"LoRA-C: {LORA_C_BUDGET_SEC/3600:.1f}h | "
                    f"LoRA-D: {LORA_D_BUDGET_SEC/3600:.1f}h | "
                    f"Eval: {EVAL_TIME_BUFFER_SEC/3600:.1f}h")

    for label, path in [("train", args.train_csv),
                         ("val",   args.val_csv),
                         ("test",  args.test_csv)]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{label} CSV not found: {path}")

    tokenizer    = AutoTokenizer.from_pretrained(MODEL_NAME)
    all_datasets = load_split_csvs(
        train_csv    = args.train_csv,
        val_csv      = args.val_csv,
        test_csv     = args.test_csv,
        src_col      = args.src_col,
        tgt_col      = args.tgt_col,
        ext_test_csv = args.ext_test_csv,
    )

    # ── Training modes ────────────────────────────────────────────────────────
    if args.mode in ("finetune_C", "finetune", "both"):
        budget = LORA_C_BUDGET_SEC if args.mode == "both" else None
        finetune_lora_C(all_datasets, tokenizer, args.resume, budget)

    if args.mode in ("finetune_D", "finetune", "both"):
        budget = LORA_D_BUDGET_SEC if args.mode == "both" else None
        finetune_lora_D(all_datasets, tokenizer, args.resume, budget)

    if args.mode in ("finetune_C", "finetune_D", "finetune"):
        plot_loss_curves()
        logger.info("Training complete. Submit evaluate job to get results.")
        return

    # ── Evaluation ────────────────────────────────────────────────────────────
    all_results = []
    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Check time remaining for mode=both
    if args.mode == "both":
        elapsed   = time.time() - job_start
        remaining = MAX_RUNTIME_SEC - elapsed
        logger.info(f"\nTime remaining for evaluation: {remaining/3600:.2f}h")
        if remaining < EVAL_TIME_BUFFER_SEC * 0.5:
            logger.warning(
                "Less than 50% of evaluation budget remaining. "
                "Consider running --mode evaluate as a separate job.")

    # Baseline
    if args.mode in ("evaluate", "both"):
        logger.info("\nLoading base model for baseline evaluation...")
        base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
        base_tok   = AutoTokenizer.from_pretrained(MODEL_NAME)

        for direction in ["en-mr", "mr-en"]:
            all_results.append(evaluate_one(
                "base", direction,
                all_datasets[direction]["test"],
                lambda s, src, tgt: translate_batch(
                    s, base_model, base_tok, src, tgt),
                args.skip_comet))
            if "external_test" in all_datasets[direction]:
                all_results.append(evaluate_one(
                    "base_ext", direction,
                    all_datasets[direction]["external_test"],
                    lambda s, src, tgt: translate_batch(
                        s, base_model, base_tok, src, tgt),
                    args.skip_comet))

        del base_model
        torch.cuda.empty_cache()

    # LoRA Router
    lora_c_ckpt = args.lora_c_dir
    lora_d_ckpt = args.lora_d_dir

    a_ok = os.path.isdir(os.path.join(lora_c_ckpt, "best_model")) or \
           any(d.startswith("epoch_")
               for d in os.listdir(lora_c_ckpt)
               if os.path.isdir(os.path.join(lora_c_ckpt, d)))
    b_ok = os.path.isdir(os.path.join(lora_d_ckpt, "best_model")) or \
           any(d.startswith("epoch_")
               for d in os.listdir(lora_d_ckpt)
               if os.path.isdir(os.path.join(lora_d_ckpt, d)))

    if not a_ok or not b_ok:
        logger.warning(
            f"LoRA checkpoints not found.\n"
            f"  LoRA-C: {lora_c_ckpt} (found={a_ok})\n"
            f"  LoRA-D: {lora_d_ckpt} (found={b_ok})\n"
            "Skipping LoRA routing evaluation.")
    else:
        router = LoRARouter(lora_c_ckpt, lora_d_ckpt, device)

        for direction in ["en-mr", "mr-en"]:
            all_results.append(evaluate_one(
                "lora-routing-mr", direction,
                all_datasets[direction]["test"],
                router.translate, args.skip_comet))
            if "external_test" in all_datasets[direction]:
                all_results.append(evaluate_one(
                    "lora-routing-mr_ext", direction,
                    all_datasets[direction]["external_test"],
                    router.translate, args.skip_comet))

    if all_results:
        plot_loss_curves()
        print_results_table(all_results)
        save_results(all_results)

    total = time.time() - job_start
    logger.info(f"\nTotal job time: {total/3600:.2f} hours")


if __name__ == "__main__":
    main()
