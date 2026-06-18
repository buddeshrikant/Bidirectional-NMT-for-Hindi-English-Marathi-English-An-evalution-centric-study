# Bidirectional NMT for Hindi–English & Marathi–English:An evalution centric study 🌐

An evaluation-centric study comparing two neural machine translation model families — **IndicTrans2** and **NLLB-200-Distilled-600M** — fine-tuned on the Anuvaad parallel corpus, including a novel parameter-efficient **LoRA Routing** architecture for bidirectional translation.

## 📋 Overview

This repository implements and evaluates machine translation pipelines for two Indic language pairs, English-Hindi and English-Marathi, using two different base models. The goal isn't just to produce a working translator, but to rigorously compare *how* different fine-tuning strategies (full fine-tuning vs. LoRA vs. a custom routed-LoRA architecture) trade off translation quality against parameter efficiency, using a comprehensive evaluation suite rather than a single headline metric.

## 🎯 Key Features

- **Dual model families, both fully bidirectional**: IndicTrans2 (LoRA fine-tuned separately for en→hi, hi→en, en→mr, mr→en) and NLLB-200-Distilled-600M (full fine-tune, natively bidirectional)
- **Novel LoRA Routing architecture**: two independently trained, direction-specific LoRA adapters on a frozen NLLB backbone, with a lightweight router selecting the correct adapter at inference time — built for parameter efficiency without sacrificing per-direction quality
- **Comprehensive evaluation**: BLEU, chrF/chrF++, TER, BERTScore, and COMET, computed consistently across model families
- **Raw-to-clean data pipeline**: handles the inconsistent formatting quirks of real Anuvaad corpus exports (malformed headers, shifted columns) before any training happens
- **Reusable, CLI-driven scripts**: both NLLB scripts are argument-driven rather than notebook-only, making them straightforward to script, batch, or run on a SLURM cluster

## 📂 Project Structure

```
MTP-FINAL/
├───dataset-cleaning.ipynb
├───raw data
└───Processed data
├───INDICTRANS2 MODEL
│   ├───en-hi
│   │   └───en-hi
│   │       ├───data_splits
│   │       └───indictrans2_en_hi_finetuned
│   │           ├───checkpoint-17500
│   │           ├───checkpoint-18500
│   │           ├───checkpoint-19000
│   │           ├───final_adapter
│   │           └───logs
│   ├───en-mr
│   │   └───en-mr
│   │       ├───data_splits
│   │       └───indictrans2_en_mr_finetuned_v2
│   │           ├───checkpoint-14200
│   │           ├───checkpoint-19800
│   │           ├───checkpoint-20000
│   │           ├───final_adapter
│   │           └───logs
│   ├───hi-en
│   │   └───hi-en
│   │       └───indictrans2_hi_en_finetuned
│   │           ├───checkpoint-16500
│   │           ├───checkpoint-17000
│   │           ├───checkpoint-17500
│   │           ├───final_adapter
│   │           └───logs
│   └───mr-en
│       └───mr-en
│           ├───data_splits_mr_en
│           └───indictrans2_mr_en_finetuned_v2
│               ├───checkpoint-10600
│               ├───checkpoint-18800
│               ├───checkpoint-19000
│               ├───final_adapter
│               └───logs
├───NLLB MODEL
│   ├───en-hi
│   │   ├───finetune
│   │   │   └───enhn_finetune_results
│   │   │       └───external_test_enhi_results
│   │   └───lora
│   │       └───results_exp3_lora_routing
│   └───en-mr
│       ├───finetune
│       │   └───enmr_results
│       └───lora
│           └───results_exp3_lora_routing_enmr
│   ADAPTING-TO-NEW-LANGUAGE.md
│   README.md
│   requirements.txt
```

A couple of things worth a quick decision before this goes up on GitHub:

- **Checkpoint folders.** Each `checkpoint-XXXXX` directory holds full Trainer state (model weights + optimizer + scheduler), which for a full fine-tune or even a LoRA run is typically hundreds of MB to a few GB — well past GitHub's 100MB-per-file hard limit and its general size guidance. Pushing these as-is will likely fail or get your repo flagged. The usual fix: `.gitignore` everything except `final_adapter/` (LoRA adapters alone are small, often a few MB to a few tens of MB), and host the full checkpoints elsewhere (Hugging Face Hub, Google Drive) if you want them downloadable.
- **`raw data` / `Processed data`.** Same concern if these hold the full CSVs (your en-hi raw file alone is ~220MB) — `.gitignore` them too, and either link to where they can be downloaded or include a small sample.
- **Naming.** `INDICTRANS2 MODEL` is spelled "INDICTRANC2" in the tree above — worth fixing on disk before it's permanent in the repo's git history.

It also looks like the Marathi runs are already done — there are finetuned checkpoints for en-mr and mr-en under IndicTrans2, and both finetune and lora results for en-mr under NLLB. I've updated the roadmap below to reflect that.

## 🔧 Technologies & Libraries

- **Deep learning**: PyTorch, Hugging Face Transformers
- **Fine-tuning**: PEFT (LoRA), Accelerate, bitsandbytes
- **Indic NLP preprocessing**: IndicTransToolkit
- **Evaluation**: sacrebleu, bert-score, Unbabel COMET
- **Data**: Pandas, NumPy
- **Experiment tracking**: TensorBoard

## 📊 Dataset

**Anuvaad Parallel Corpus** (stratified sample)

- Language pairs: English–Hindi, English–Marathi
- Format: raw exports require cleaning (see `dataset-cleaning.ipynb`) before use — some exports have malformed headers and shifted columns, others load cleanly; the cleaning notebook handles both cases
- Splits: train/validation/test, generated per-pipeline at fine-tuning time

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (fine-tuning either model family on CPU alone is impractically slow)
- pip

### Installation

```bash
git clone https://github.com/buddeshrikant/<your-repo-name>.git
cd <your-repo-name>

python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# Install PyTorch first, matching your CUDA version, e.g.:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Then everything else:
pip install -r requirements.txt
```

> ⚠️ **Before you run anything**: the IndicTrans2 notebook logs in to Hugging Face with a hardcoded token. Revoke that token on huggingface.co and load your own from an environment variable instead — don't commit a real token to this repo.

### Usage

**1. Clean the raw data**

```bash
jupyter notebook dataset-cleaning.ipynb
```

**2. Fine-tune IndicTrans2 (LoRA, English→Hindi)**

```bash
jupyter notebook notebooks/enhi_anuvaad.ipynb
```

**3. Fine-tune NLLB-200 (full fine-tune, bidirectional)**

```bash
python scripts/nllbfinetune_enhn.py \
    --train_csv data/processed/train.csv \
    --val_csv   data/processed/valid.csv \
    --test_csv  data/processed/test.csv \
    --src_col english --tgt_col hindi \
    --directions en-hi hi-en \
    --mode both
```

**4. Train the LoRA Routing architecture**

```bash
python scripts/nllb_exp3_lora_routing_enhi.py --mode finetune_A   # EN -> Hindi adapter
python scripts/nllb_exp3_lora_routing_enhi.py --mode finetune_B   # Hindi -> EN adapter
python scripts/nllb_exp3_lora_routing_enhi.py --mode evaluate     # router + both adapters
```

Want to run any of this for **en-mr / mr-en** instead? See [`ADAPTING-TO-NEW-LANGUAGE.md`](ADAPTING-TO-NEW-LANGUAGE.md) for the exact code changes, with before/after diffs for every hardcoded reference.


## 🔬 Research Highlight: LoRA Routing

Instead of fully fine-tuning NLLB-200 for each translation direction, the LoRA Routing experiment freezes the base model entirely and trains two small, direction-specific LoRA adapters (EN→Hindi and Hindi→EN) independently. A lightweight router inspects the source language at inference time and dispatches to the correct adapter — giving comparable per-direction quality to full fine-tuning while updating a small fraction of the parameters.

## 🗺️ Roadmap

- [ ] Extend the LoRA Routing script to read directions from a CLI flag instead of hardcoded strings
- [x] Add the Marathi pair end-to-end (cleaning → fine-tune → evaluation) — done for both IndicTrans2 (en-mr, mr-en) and NLLB (en-mr finetune + LoRA routing)
- [ ] Add MQM-style human evaluation results alongside the automatic metrics
- [x] Add the `indic-en` IndicTrans2 checkpoint for true bidirectional IndicTrans2 coverage — done (`hi-en` and `mr-en` checkpoints exist); the notebook for this direction isn't in this repo's code yet, so `ADAPTING-TO-NEW-LANGUAGE.md` doesn't cover it — happy to add that documentation once that notebook is shared

## 📄 License

Add a license of your choice here (MIT is a common default for academic code releases) before making the repo public.

## 👤 Author

**Shrikant Budde**
GitHub: [@buddeshrikant](https://github.com/buddeshrikant)
Email: shreebudde24@gmail.com

## 📞 Contact & Support

For questions or suggestions, feel free to open an issue or reach out directly.
