# Adapting This Repository to a New Language Pair (en-mr / mr-en)

This is a line-by-line companion to the main `README.md`. Everything here was built and tested on en-hi; this doc gives the exact equivalent for en-mr / mr-en — full code, not just "change this variable" — for every file in the repo.

## 1. Dataset cleaning

### 1a. en-hi (as currently implemented in `dataset-cleaning.ipynb`)

`en-hi-anuvaad-stratified.csv` loads with a malformed header (the first row is annotator names, e.g. `pinki, रजनी देवी`, not column labels) and English text is inconsistently shifted into column 0 or column 2 row-by-row. The fix:

```python
df = pd.read_csv(file_path, encoding="utf-8", header=None)
df.columns = ["english_1", "hindi", "english_2"]
df["english"] = df["english_1"].combine_first(df["english_2"])
df = df.dropna(subset=["hindi"])
df = df[["english", "hindi"]]

df["english"] = df["english"].str.strip()
df["hindi"]   = df["hindi"].str.strip()
df = df[(df["english"].str.len() > 0) & (df["hindi"].str.len() > 0)]
df.to_csv("en-hi_cleaned.csv", index=False, encoding="utf-8")

df = df.drop_duplicates()
df = df[(df["english"].str.len() > 3) & (df["hindi"].str.len() > 3)]
df = df[df["english"] != df["hindi"]]
df.to_csv("en-hi_cleaned-v2.csv", index=False, encoding="utf-8")
```

### 1b. en-mr — exact equivalent

The actual `en-mr-anuvaad-stratified.csv` does **not** have the same malformation: it loads cleanly with a proper two-column header (`english`, `marathi`), no shifted third column. So the three-column merge step doesn't apply — running it would error (`ValueError: Length mismatch: Expected axis has 2 elements, new values have 3 elements`) because there is no third column to assign a name to. The exact equivalent cleaning code is:

```python
df = pd.read_csv(file_path, encoding="utf-8")
df.columns = df.columns.str.strip()
# df.columns is already ["english", "marathi"] — no header fix, no combine_first needed

df = df.dropna(subset=["english", "marathi"])
df["english"] = df["english"].str.strip()
df["marathi"] = df["marathi"].str.strip()
df = df[(df["english"].str.len() > 0) & (df["marathi"].str.len() > 0)]
df.to_csv("en-mr_cleaned.csv", index=False, encoding="utf-8")

df = df.drop_duplicates()
df = df[(df["english"].str.len() > 3) & (df["marathi"].str.len() > 3)]
df = df[df["english"] != df["marathi"]]
df.to_csv("en-mr_cleaned-v2.csv", index=False, encoding="utf-8")
```

Everything after the load step (strip → filter empty → dedupe → filter ≤3 chars → drop identical pairs → save `_cleaned.csv` then `_cleaned-v2.csv`) is line-for-line identical to en-hi, just with `hindi` swapped for `marathi`. `en-mr_cleaned-v2.csv` is the file every script below expects.

## 2. IndicTrans2 (`enhi_anuvaad.ipynb`)

IndicTrans2's `en-indic-dist-200M` checkpoint is a single multilingual English→Indic model that already supports Marathi — so en-mr here is a config change, not a new model.

### 2a. en-hi — current CELL 3

```python
TRAIN_DATA_PATH    = '/home/user2/project_mtp_local_system/en-hi/en-hi_cleaned-v2.csv'
EXTERNAL_TEST_PATH = '/home/user2/project_mtp_local_system/en-hi/Untitled spreadsheet - english_hindi_indicmqm.csv'

SOURCE_COLUMN = 'English'
TARGET_COLUMN = 'Hindi'

OUTPUT_DIR = "indictrans2_en_hi_finetuned"
DATA_DIR   = "data_splits"
LOGS_DIR   = os.path.join(OUTPUT_DIR, "logs")

MODEL_NAME    = "ai4bharat/indictrans2-en-indic-dist-200M"
SRC_LANG_CODE = "eng_Latn"
TGT_LANG_CODE = "hin_Deva"
```

### 2b. en-mr — exact equivalent CELL 3

```python
TRAIN_DATA_PATH    = '/home/user2/project_mtp_local_system/en-mr/en-mr_cleaned-v2.csv'
EXTERNAL_TEST_PATH = '/home/user2/project_mtp_local_system/en-mr/Untitled spreadsheet - english_marathi_indicmqm.csv'  # update if your external set is named differently

SOURCE_COLUMN = 'english'   # lowercase — matches the headers en-mr_cleaned-v2.csv actually has
TARGET_COLUMN = 'marathi'

OUTPUT_DIR = "indictrans2_en_mr_finetuned"
DATA_DIR   = "data_splits_mr"
LOGS_DIR   = os.path.join(OUTPUT_DIR, "logs")

MODEL_NAME    = "ai4bharat/indictrans2-en-indic-dist-200M"   # same model — it's multilingual
SRC_LANG_CODE = "eng_Latn"
TGT_LANG_CODE = "mar_Deva"
```

Note `SOURCE_COLUMN`/`TARGET_COLUMN` are lowercase in the en-mr block above, matching what `en-mr_cleaned-v2.csv` actually contains — the en-hi block uses capitalized `'English'`/`'Hindi'`, which doesn't match the lowercase headers `dataset-cleaning.ipynb` writes either (a pre-existing mismatch on en-hi too; fix it the same way for both — either set these variables to the real lowercase column names, or rename the columns when you save the cleaned CSV).

### 2c. CELL 14 (`calculate_metrics`) — BERTScore language code

```python
# en-hi:
P, R, F1 = bert_score(predictions, references, lang='hi',  verbose=False, device=DEVICE)

# en-mr:
P, R, F1 = bert_score(predictions, references, lang='mr',  verbose=False, device=DEVICE)
```

Everything else in the notebook (LoRA config, training args, tokenization, the translate/evaluate functions) is language-agnostic and needs no changes.

## 3. NLLB

### 3a. Full fine-tune (`nllbfinetune_enhn.py`)

Already CLI-driven for direction, so the only file edit needed is extending the `LANG_PAIRS` dict. Currently:

```python
LANG_PAIRS = {
    "en-hi": {"src_lang": "eng_Latn", "tgt_lang": "hin_Deva"},
    "hi-en": {"src_lang": "hin_Deva", "tgt_lang": "eng_Latn"},
}
```

Add the Marathi entries (keep the Hindi ones):

```python
LANG_PAIRS = {
    "en-hi": {"src_lang": "eng_Latn", "tgt_lang": "hin_Deva"},
    "hi-en": {"src_lang": "hin_Deva", "tgt_lang": "eng_Latn"},
    "en-mr": {"src_lang": "eng_Latn", "tgt_lang": "mar_Deva"},
    "mr-en": {"src_lang": "mar_Deva", "tgt_lang": "eng_Latn"},
}
```

And add the two new values to the `--directions` argument's `choices` list:

```python
parser.add_argument(
    "--directions",
    nargs="+",
    choices=["en-hi", "hi-en", "en-mr", "mr-en", "both"],
    default=["both"],
    ...
)
```

(Leave `resolve_directions()` untouched — `"both"` will still only mean "en-hi + hi-en"; for Marathi, pass `--directions` explicitly, shown below.)

**Run for en-hi (as before):**

```bash
python nllbfinetune_enhn.py \
    --train_csv data_splits/train.csv \
    --val_csv   data_splits/valid.csv \
    --test_csv  data_splits/test.csv \
    --src_col english --tgt_col hindi \
    --directions en-hi hi-en \
    --mode both
```

**Run for en-mr — exact equivalent:**

```bash
python nllbfinetune_enhn.py \
    --train_csv data_splits_mr/train.csv \
    --val_csv   data_splits_mr/valid.csv \
    --test_csv  data_splits_mr/test.csv \
    --src_col english --tgt_col marathi \
    --directions en-mr mr-en \
    --mode both
```

Nothing else in this script — tokenization, training loop, `compute_sacrebleu`, `compute_bertscore` (it already derives `lang=tgt_lang_str` from the direction string, so it'll correctly pass `'mr'`), `compute_comet` — needs to change.

### 3b. LoRA Routing (`nllb_exp3_lora_routing_enhi.py`)

This script bakes Hindi in more deeply: LoRA-A/LoRA-B and four loops use the literal strings `"en-hi"`/`"hi-en"` directly rather than reading them from a CLI flag. Every place that needs editing, shown as before → after:

**1. `LANG_PAIRS` dict (lines 115–130):**

```python
# BEFORE
LANG_PAIRS = {
    "en-hi": {"src_lang": "eng_Latn", "tgt_lang": "hin_Deva", "tgt_str": "hi", "label": "EN→Hindi",   "lora": "A"},
    "hi-en": {"src_lang": "hin_Deva", "tgt_lang": "eng_Latn", "tgt_str": "en", "label": "Hindi→EN",   "lora": "B"},
}

# AFTER (Marathi version — either replace the dict if you only need one
# pair active at a time, or add these as new keys alongside the Hindi ones
# if you want both pairs selectable; just remember the four loops below
# are hardcoded to whichever two keys you put in them)
LANG_PAIRS = {
    "en-mr": {"src_lang": "eng_Latn", "tgt_lang": "mar_Deva", "tgt_str": "mr", "label": "EN→Marathi", "lora": "A"},
    "mr-en": {"src_lang": "mar_Deva", "tgt_lang": "eng_Latn", "tgt_str": "en", "label": "Marathi→EN", "lora": "B"},
}
```

**2. Four hardcoded loops — replace `["en-hi", "hi-en"]` with `["en-mr", "mr-en"]` in each:**

```python
# line 197 — inside load_split_csvs()
for direction in ["en-hi", "hi-en"]:        →   for direction in ["en-mr", "mr-en"]:

# line 860 — inside print_results_table()
for direction in ["en-hi", "hi-en"]:        →   for direction in ["en-mr", "mr-en"]:

# line 1004 — inside main(), base-model evaluation loop
for direction in ["en-hi", "hi-en"]:        →   for direction in ["en-mr", "mr-en"]:

# line 1044 — inside main(), LoRA-router evaluation loop
for direction in ["en-hi", "hi-en"]:        →   for direction in ["en-mr", "mr-en"]:
```

**3. `finetune_lora_A()` (trains the EN→X adapter) — lines 514, 518, 521, 542:**

```python
# BEFORE
cfg       = LANG_PAIRS["en-hi"]
...
tok_train = tokenize_for_direction(
    all_datasets["en-hi"]["train"], tokenizer,
    cfg["src_lang"], cfg["tgt_lang"], "EN→Hindi train")
tok_val = tokenize_for_direction(
    all_datasets["en-hi"]["validation"], tokenizer,
    cfg["src_lang"], cfg["tgt_lang"], "EN→Hindi val")
...
train_one_lora(
    ...
    direction       = "en-hi",
    ...
)

# AFTER
cfg       = LANG_PAIRS["en-mr"]
...
tok_train = tokenize_for_direction(
    all_datasets["en-mr"]["train"], tokenizer,
    cfg["src_lang"], cfg["tgt_lang"], "EN→Marathi train")
tok_val = tokenize_for_direction(
    all_datasets["en-mr"]["validation"], tokenizer,
    cfg["src_lang"], cfg["tgt_lang"], "EN→Marathi val")
...
train_one_lora(
    ...
    direction       = "en-mr",
    ...
)
```

**4. `finetune_lora_B()` (trains the X→EN adapter) — lines 555, 559, 562, 583:**

```python
# BEFORE
cfg    = LANG_PAIRS["hi-en"]
...
tok_train = tokenize_for_direction(
    all_datasets["hi-en"]["train"], tokenizer,
    cfg["src_lang"], cfg["tgt_lang"], "Hindi→EN train")
tok_val = tokenize_for_direction(
    all_datasets["hi-en"]["validation"], tokenizer,
    cfg["src_lang"], cfg["tgt_lang"], "Hindi→EN val")
...
train_one_lora(
    ...
    direction       = "hi-en",
    ...
)

# AFTER
cfg    = LANG_PAIRS["mr-en"]
...
tok_train = tokenize_for_direction(
    all_datasets["mr-en"]["train"], tokenizer,
    cfg["src_lang"], cfg["tgt_lang"], "Marathi→EN train")
tok_val = tokenize_for_direction(
    all_datasets["mr-en"]["validation"], tokenizer,
    cfg["src_lang"], cfg["tgt_lang"], "Marathi→EN val")
...
train_one_lora(
    ...
    direction       = "mr-en",
    ...
)
```

`LoRARouter.route()` itself needs **no edit** — it only checks `src_lang == "eng_Latn"` to decide between the two adapters, which holds for any target language.

**5. Output folders** — give Marathi its own directories so you don't overwrite the Hindi checkpoints:

```python
# BEFORE
OUTPUT_DIR  = "./nllb_exp3_lora_routing_fixed"
RESULTS_DIR = "./results_exp3_lora_routing_fixed"
LORA_A_DIR = os.path.join(OUTPUT_DIR, "lora_A_en_to_hindi")
LORA_B_DIR = os.path.join(OUTPUT_DIR, "lora_B_hindi_to_en")

# AFTER
OUTPUT_DIR  = "./nllb_exp3_lora_routing_mr"
RESULTS_DIR = "./results_exp3_lora_routing_mr"
LORA_A_DIR = os.path.join(OUTPUT_DIR, "lora_A_en_to_marathi")
LORA_B_DIR = os.path.join(OUTPUT_DIR, "lora_B_marathi_to_en")
```

**Running it** — the three-stage SLURM workflow from the script's own docstring, with Marathi paths and column names substituted in:

```bash
# Step 1: Train LoRA-A only (EN→Marathi)
python nllb_exp3_lora_routing_enhi.py \
    --train_csv data_splits_mr/train.csv \
    --val_csv   data_splits_mr/valid.csv \
    --test_csv  data_splits_mr/test.csv \
    --src_col english --tgt_col marathi \
    --mode finetune_A

# Step 2: Train LoRA-B only (Marathi→EN) — separate job
python nllb_exp3_lora_routing_enhi.py \
    --train_csv data_splits_mr/train.csv \
    --val_csv   data_splits_mr/valid.csv \
    --test_csv  data_splits_mr/test.csv \
    --src_col english --tgt_col marathi \
    --mode finetune_B

# Step 3: Evaluate both LoRAs — after both above complete
python nllb_exp3_lora_routing_enhi.py \
    --train_csv data_splits_mr/train.csv \
    --val_csv   data_splits_mr/valid.csv \
    --test_csv  data_splits_mr/test.csv \
    --src_col english --tgt_col marathi \
    --mode evaluate
```

(Rename the file to `nllb_exp3_lora_routing_enmr.py` once you've made the edits above, so it's clear at a glance which language pair a given copy targets.)

## 4. Evaluation metrics caveat (applies to any pair)

The NLLB scripts compute BLEU with `sacrebleu.BLEU(tokenize="flores200")`, while the IndicTrans2 notebook's `calculate_metrics()` uses the default tokenizer. Align the `tokenize` argument before comparing BLEU numbers across model families — otherwise en-hi-vs-en-mr and IndicTrans2-vs-NLLB comparisons won't be apples-to-apples.
