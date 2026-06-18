"""
NLLB Fine-tuning & Evaluation Script
Supports: English ↔ Marathi (en-mr and mr-en)
Evaluates: BLEU, chrF, TER, BERTScore, COMET (base and fine-tuned models)
Data input: three pre-split CSV files (train / val / test)
"""

import os
import json
import time
import argparse
import warnings
import logging

import torch
import pandas as pd
import numpy as np
from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
)
from datasets import Dataset, DatasetDict
from sacrebleu.metrics import BLEU, CHRF, TER
from bert_score import score as bert_score
from comet import download_model, load_from_checkpoint

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

MODEL_NAME = "/scratch/m142402010-swapnilh/nllb_project/nllb_hf"   # swap to 1.3B / 3.3B as needed

LANG_PAIRS = {
    "en-mr": {"src_lang": "eng_Latn", "tgt_lang": "mar_Deva"},
    "mr-en": {"src_lang": "mar_Deva", "tgt_lang": "eng_Latn"},
}

MAX_SOURCE_LENGTH = 128
MAX_TARGET_LENGTH = 128
BATCH_SIZE_TRAIN  = 12        # reduce to 4 if OOM
BATCH_SIZE_EVAL   = 4
LEARNING_RATE     = 2e-5
NUM_EPOCHS        = 5
WARMUP_STEPS      = 500
WEIGHT_DECAY      = 0.01
OUTPUT_DIR        = "./nllb_finetuned"
RESULTS_DIR       = "./evaluation_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA LOADING  (pre-split CSV files only)
# ─────────────────────────────────────────────────────────────────────────────

def load_split_csvs(
    train_csv: str,
    val_csv: str,
    test_csv: str,
    src_col: str,
    tgt_col: str,
    direction: str = "en-mr",
) -> DatasetDict:
    """
    Load pre-split train / validation / test CSV files directly.

    Each CSV must contain at least two columns whose names match
    --src_col and --tgt_col (defaults: "english" and "marathi").

    For direction "en-mr":  source = src_col (English), target = tgt_col (Marathi)
    For direction "mr-en":  source = tgt_col (Marathi), target = src_col (English)
      → columns are swapped automatically so the SAME three CSVs work
        for both directions without any manual changes.

    Args:
        train_csv:  Path to the training CSV file.
        val_csv:    Path to the validation CSV file.
        test_csv:   Path to the test CSV file.
        src_col:    Column name for English text  (e.g. "english").
        tgt_col:    Column name for Marathi text  (e.g. "marathi").
        direction:  "en-mr" or "mr-en".

    Returns:
        DatasetDict with "train", "validation", "test" splits.
    """
    logger.info(
        f"Loading pre-split CSVs [{direction}]:\n"
        f"  train → {train_csv}\n"
        f"  val   → {val_csv}\n"
        f"  test  → {test_csv}"
    )

    def _read(path: str) -> Dataset:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"CSV file not found: {path}")

        df = pd.read_csv(path).dropna(subset=[src_col, tgt_col])

        for col in (src_col, tgt_col):
            if col not in df.columns:
                raise ValueError(
                    f"Column '{col}' not found in {path}. "
                    f"Available columns: {list(df.columns)}"
                )

        # Assign source / target according to direction
        if direction == "en-mr":
            # English → Marathi
            df = df.rename(columns={src_col: "source", tgt_col: "target"})
        elif direction == "mr-en":
            # Marathi → English  (flip the two columns)
            df = df.rename(columns={tgt_col: "source", src_col: "target"})
        else:
            raise ValueError(f"Unknown direction '{direction}'. Use 'en-mr' or 'mr-en'.")

        df = df[["source", "target"]].reset_index(drop=True)
        return Dataset.from_pandas(df, preserve_index=False)

    train_ds = _read(train_csv)
    val_ds   = _read(val_csv)
    test_ds  = _read(test_csv)

    logger.info(
        f"Splits → train: {len(train_ds)}, "
        f"validation: {len(val_ds)}, "
        f"test: {len(test_ds)}"
    )

    return DatasetDict({
        "train":      train_ds,
        "validation": val_ds,
        "test":       test_ds,
    })


# ─────────────────────────────────────────────────────────────────────────────
# 3. TOKENIZATION
# ─────────────────────────────────────────────────────────────────────────────

def build_tokenize_fn(tokenizer, src_lang: str, tgt_lang: str):
    def tokenize_fn(examples):
        tokenizer.src_lang = src_lang
        model_inputs = tokenizer(
            examples["source"],
            max_length=MAX_SOURCE_LENGTH,
            truncation=True,
            padding=False,
        )
        tokenizer.src_lang = tgt_lang
        labels = tokenizer(
            examples["target"],
            max_length=MAX_TARGET_LENGTH,
            truncation=True,
            padding=False,
        )
        model_inputs["labels"] = labels["input_ids"]
        tokenizer.src_lang = src_lang
        return model_inputs
    return tokenize_fn


def tokenize_dataset(dataset: DatasetDict, tokenizer, src_lang: str, tgt_lang: str) -> DatasetDict:
    tokenize_fn = build_tokenize_fn(tokenizer, src_lang, tgt_lang)
    return dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=["source", "target"],
        desc="Tokenizing",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 4. FINE-TUNING
# ─────────────────────────────────────────────────────────────────────────────

def fine_tune(dataset: DatasetDict, direction: str, tokenizer, base_model):
    """Fine-tune the NLLB model and return the path to saved checkpoint."""
    cfg = LANG_PAIRS[direction]
    save_path = os.path.join(OUTPUT_DIR, direction)

    tok_dataset = tokenize_dataset(dataset, tokenizer, cfg["src_lang"], cfg["tgt_lang"])

    data_collator = DataCollatorForSeq2Seq(
        tokenizer, model=base_model, padding=True, label_pad_token_id=-100
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=save_path,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE_TRAIN,
        per_device_eval_batch_size=BATCH_SIZE_EVAL,
        num_train_epochs=NUM_EPOCHS,
        warmup_steps=WARMUP_STEPS,
        weight_decay=WEIGHT_DECAY,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_total_limit=2,
        logging_steps=50,
        report_to="none",
        generation_max_length=MAX_TARGET_LENGTH,
    )

    trainer = Seq2SeqTrainer(
        model=base_model,
        args=training_args,
        train_dataset=tok_dataset["train"],
        eval_dataset=tok_dataset["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    logger.info(f"Starting fine-tuning for {direction} …")
    trainer.train()
    trainer.save_model(save_path)
    tokenizer.save_pretrained(save_path)
    logger.info(f"Fine-tuned model saved to {save_path}")
    return save_path


# ─────────────────────────────────────────────────────────────────────────────
# 5. TRANSLATION (batched, with timing)
# ─────────────────────────────────────────────────────────────────────────────

def translate_batch(
    sentences: list[str],
    model,
    tokenizer,
    src_lang: str,
    tgt_lang: str,
    batch_size: int = BATCH_SIZE_EVAL,
) -> tuple[list[str], float]:
    """Translate a list of sentences; returns (translations, total_seconds)."""
    device = next(model.parameters()).device
    model.eval()
    tokenizer.src_lang = src_lang
    forced_bos = tokenizer.lang_code_to_id[tgt_lang]

    translations = []
    start = time.time()

    for i in tqdm(range(0, len(sentences), batch_size), desc="Translating"):
        batch = sentences[i : i + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SOURCE_LENGTH,
        ).to(device)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                forced_bos_token_id=forced_bos,
                max_length=MAX_TARGET_LENGTH,
                num_beams=4,
                early_stopping=True,
            )
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        translations.extend(decoded)

    elapsed = time.time() - start
    return translations, elapsed


# ─────────────────────────────────────────────────────────────────────────────
# 6. METRIC EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def compute_sacrebleu(hypotheses: list[str], references: list[str]) -> dict:
    """Compute BLEU, chrF, TER using SacreBLEU."""
    bleu_metric = BLEU(tokenize="flores200")
    chrf_metric = CHRF()
    ter_metric  = TER()

    bleu_result = bleu_metric.corpus_score(hypotheses, [references])
    chrf_result = chrf_metric.corpus_score(hypotheses, [references])
    ter_result  = ter_metric.corpus_score(hypotheses, [references])

    return {
        "BLEU":    round(bleu_result.score, 4),
        "chrF":    round(chrf_result.score, 4),
        "TER":     round(ter_result.score,  4),
        "BLEU_bp": round(bleu_result.bp,    4),
    }


def compute_bertscore(hypotheses: list[str], references: list[str], lang: str = "mr") -> dict:
    """Compute BERTScore (Precision, Recall, F1)."""
    logger.info("Computing BERTScore (this may take a while on first run) …")
    P, R, F1 = bert_score(
        list(hypotheses),
        list(references),
        lang=lang,
        model_type="bert-base-multilingual-cased",
        verbose=False,
	all_layers=False,
    )
    return {
        "BERTScore_P":  round(P.mean().item(),  4),
        "BERTScore_R":  round(R.mean().item(),  4),
        "BERTScore_F1": round(F1.mean().item(), 4),
    }


def compute_comet(
    sources: list[str],
    hypotheses: list[str],
    references: list[str],
) -> dict:
    """Compute COMET (DA) score using Unbabel/wmt22-comet-da."""
    logger.info("Computing COMET score (downloading model on first run) …")
    try:
        comet_path  = "/scratch/m142402010-swapnilh/nllb_project/comet_model/models--Unbabel--wmt22-comet-da/snapshots/2760a223ac957f30acfb18c8aa649b01cf1d75f2/checkpoints/model.ckpt"
        comet_model = load_from_checkpoint(comet_path)
        data = [
            {"src": s, "mt": h, "ref": r}
            for s, h, r in zip(sources, hypotheses, references)
        ]
        output = comet_model.predict(
            data, batch_size=32, gpus=1 if torch.cuda.is_available() else 0
        )
        return {"COMET": round(output.system_score, 4)}
    except Exception as e:
        logger.warning(f"COMET computation failed: {e}")
        return {"COMET": None}


def evaluate_model(
    model,
    tokenizer,
    test_dataset: Dataset,
    direction: str,
    model_label: str = "base",
) -> dict:
    """
    Run full evaluation for one model on one direction.
    Returns a results dict.
    """
    cfg = LANG_PAIRS[direction]
    src_lang = cfg["src_lang"]
    tgt_lang = cfg["tgt_lang"]

    sources      = list(test_dataset["source"])
    references   = list(test_dataset["target"])
    tgt_lang_str = direction.split("-")[1]    # "mr" or "en"

    logger.info(f"\n{'='*60}")
    logger.info(f"Evaluating [{model_label}] on [{direction}] ({len(sources)} sentences)")
    logger.info(f"{'='*60}")

    # --- translate ---
    hypotheses, elapsed = translate_batch(sources, model, tokenizer, src_lang, tgt_lang)

    throughput = len(sources) / elapsed if elapsed > 0 else 0
    logger.info(f"Translation done in {elapsed:.1f}s  ({throughput:.1f} sent/s)")

    # --- metrics ---
    results = {
        "model":                   model_label,
        "direction":               direction,
        "n_sentences":             len(sources),
        "time_seconds":            round(elapsed, 2),
        "throughput_sent_per_sec": round(throughput, 2),
    }

    results.update(compute_sacrebleu(hypotheses, references))
    results.update(compute_bertscore(hypotheses, references, lang=tgt_lang_str))
    results.update(compute_comet(sources, hypotheses, references))

    # save sample translations
    translations_df = pd.DataFrame({
        "source":     list(sources),
        "reference":  list(references),
        "hypothesis": hypotheses,
    })
    translations_path = os.path.join(RESULTS_DIR, f"translations_{model_label}_{direction}.csv")
    translations_df.to_csv(translations_path, index=False, encoding="utf-8")
    logger.info(f"Translations saved immediately → {translations_path}")


    return results


# ─────────────────────────────────────────────────────────────────────────────
# 7. RESULTS REPORTING
# ─────────────────────────────────────────────────────────────────────────────

def print_results_table(all_results: list[dict]):
    """Pretty-print a comparison table of all evaluation results."""
    df = pd.DataFrame(all_results)
    cols_order = [
        "model", "direction", "n_sentences",
        "BLEU", "chrF", "TER",
        "BERTScore_F1", "COMET",
        "time_seconds", "throughput_sent_per_sec",
    ]
    df = df[[c for c in cols_order if c in df.columns]]

    print("\n" + "="*100)
    print("EVALUATION RESULTS SUMMARY")
    print("="*100)
    print(df.to_string(index=False))
    print("="*100 + "\n")

    # Compute improvement (fine-tuned vs base)
    for direction in df["direction"].unique():
        sub = df[df["direction"] == direction]
        if len(sub) == 2:
            base_row = sub[sub["model"] == "base"].iloc[0]
            ft_row   = sub[sub["model"] == "fine-tuned"].iloc[0]
            print(f"[{direction}] Improvement (fine-tuned vs base):")
            for metric in ["BLEU", "chrF", "BERTScore_F1", "COMET"]:
                if metric in sub.columns and base_row[metric] and ft_row[metric]:
                    delta = ft_row[metric] - base_row[metric]
                    sign  = "+" if delta >= 0 else ""
                    print(f"   {metric:<18}: {base_row[metric]:.4f} → {ft_row[metric]:.4f}  ({sign}{delta:.4f})")
            print()


def save_results(all_results: list[dict]):
    """Save results to JSON and CSV."""
    json_path = os.path.join(RESULTS_DIR, "all_results.json")
    csv_path  = os.path.join(RESULTS_DIR, "all_results.csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    pd.DataFrame(all_results).to_csv(csv_path, index=False)
    logger.info(f"Results saved → {json_path} and {csv_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="NLLB fine-tuning and evaluation for en↔mr using pre-split CSVs",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["finetune", "evaluate", "both"],
        default="both",
        help="Run fine-tuning only, evaluation only, or both (default: both)",
    )
    parser.add_argument(
        "--directions",
        nargs="+",
        choices=["en-mr", "mr-en", "both"],
        default=["both"],
        help=(
            "Translation direction(s) to process.\n"
            "  en-mr  – English → Marathi only\n"
            "  mr-en  – Marathi → English only\n"
            "  both   – run both directions (default)"
        ),
    )

    # ── CSV file paths ────────────────────────────────────────────────────────
    parser.add_argument(
        "--train_csv",
        type=str,
        required=True,
        help="Path to the training CSV file.\nExample: /home/user/Desktop/train.csv",
    )
    parser.add_argument(
        "--val_csv",
        type=str,
        required=True,
        help="Path to the validation CSV file.\nExample: /home/user/Desktop/val.csv",
    )
    parser.add_argument(
        "--test_csv",
        type=str,
        required=True,
        help="Path to the test CSV file.\nExample: /home/user/Desktop/test.csv",
    )

    # ── Column names ──────────────────────────────────────────────────────────
    parser.add_argument(
        "--src_col",
        type=str,
        default="en",
        help="Column name for English text in the CSV files (default: 'english')",
    )
    parser.add_argument(
        "--tgt_col",
        type=str,
        default="mr",
        help="Column name for Marathi text in the CSV files (default: 'marathi')",
    )

    # ── Misc ─────────────────────────────────────────────────────────────────
    parser.add_argument(
        "--finetuned_dir",
        type=str,
        default=OUTPUT_DIR,
        help="Directory with fine-tuned model checkpoints (for evaluate-only mode)",
    )
    parser.add_argument(
        "--skip_comet",
        action="store_true",
        help="Skip COMET metric (saves time/memory)",
    )

    return parser.parse_args()


def resolve_directions(raw: list[str]) -> list[str]:
    if "both" in raw:
        return ["en-mr", "mr-en"]
    return raw


def main():
    args       = parse_args()
    directions = resolve_directions(args.directions)

    logger.info(f"Device:     {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    logger.info(f"Model:      {MODEL_NAME}")
    logger.info(f"Mode:       {args.mode}")
    logger.info(f"Directions: {directions}")
    logger.info(f"Train CSV:  {args.train_csv}")
    logger.info(f"Val CSV:    {args.val_csv}")
    logger.info(f"Test CSV:   {args.test_csv}")
    logger.info(f"Src col:    {args.src_col}  |  Tgt col: {args.tgt_col}")

    # Validate CSV paths once up front
    for label, path in [("train", args.train_csv), ("val", args.val_csv), ("test", args.test_csv)]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{label} CSV not found: {path}")

    # ── Load tokenizer & base model ──────────────────────────────────────────
    logger.info("Loading tokenizer and base model …")
    tokenizer  = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model = base_model.to(device)

    all_results = []

    for direction in directions:
        logger.info(f"\n{'#'*70}")
        logger.info(f"  Processing direction: {direction}")
        logger.info(f"{'#'*70}")

        # ── Load dataset (direction flip handled inside load_split_csvs) ──────
        dataset = load_split_csvs(
            train_csv=args.train_csv,
            val_csv=args.val_csv,
            test_csv=args.test_csv,
            src_col=args.src_col,
            tgt_col=args.tgt_col,
            direction=direction,
        )

        logger.info(
            f"Dataset splits → "
            f"train: {len(dataset['train'])}, "
            f"val:   {len(dataset['validation'])}, "
            f"test:  {len(dataset['test'])}"
        )

        # ── Evaluate base model ──────────────────────────────────────────────
        if args.mode in ("evaluate", "both"):
            base_results = evaluate_model(
                base_model, tokenizer,
                dataset["test"], direction,
                model_label="base",
            )
            if args.skip_comet:
                base_results.pop("COMET", None)
            all_results.append(base_results)

        # ── Fine-tune ────────────────────────────────────────────────────────
        ft_model_path = os.path.join(args.finetuned_dir, direction)

        if args.mode in ("finetune", "both"):
            fine_tune(dataset, direction, tokenizer, base_model)

        # ── Evaluate fine-tuned model ────────────────────────────────────────
        if args.mode in ("evaluate", "both"):
            if not os.path.isdir(ft_model_path):
                logger.warning(
                    f"Fine-tuned checkpoint not found at {ft_model_path}. "
                    "Skipping fine-tuned evaluation."
                )
            else:
                logger.info(f"Loading fine-tuned model from {ft_model_path} …")
                ft_tokenizer = AutoTokenizer.from_pretrained(ft_model_path)
                ft_model     = AutoModelForSeq2SeqLM.from_pretrained(ft_model_path).to(device)

                ft_results = evaluate_model(
                    ft_model, ft_tokenizer,
                    dataset["test"], direction,
                    model_label="fine-tuned",
                )
                if args.skip_comet:
                    ft_results.pop("COMET", None)
                all_results.append(ft_results)

                del ft_model   # free GPU memory

    # ── Report ───────────────────────────────────────────────────────────────
    if all_results:
        print_results_table(all_results)
        save_results(all_results)
    else:
        logger.info("No evaluation results to report (finetune-only mode).")


if __name__ == "__main__":
    main()
