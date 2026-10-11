# ⚖️ Legal Auditor AI

### Contract clause classification with LegalBERT, trained on lawyer-annotated contracts

**[Live demo](https://jatin-legal-auditor.streamlit.app)** · **[Model on Hugging Face](https://huggingface.co/GILGAMISH/legal-auditor-legalbert)**

---

## 🧠 Overview

Legal Auditor AI takes a contract (pasted text or a PDF), splits it into clauses and classifies each clause with a fine-tuned **LegalBERT** model into one of **19 clause types** (Governing Law, Limitation of Liability, Anti-Assignment, Audit Rights, ...) or **Other**. Each clause gets a risk level and the words that influenced the prediction most.

It then asks the opposite question: **which clause types should be in this contract and are not?** A distribution agreement with no Limitation of Liability and no Audit Rights is unusual, and that is a finding no per-clause label can express. "Unusual" is measured, not assumed — against the base rates of the 510 annotated contracts, within the same contract type where there is enough data for one.

The labels come from **CUAD**, a public dataset of 510 commercial contracts annotated by lawyers.

---

## 📊 Results

Test set: **76 contracts that were never used for training or model selection** (1,469 clauses, 20 classes).

| Model                          | Accuracy | Macro F1 | Weighted F1 |
| ------------------------------ | -------- | -------- | ----------- |
| LegalBERT (fine-tuned)         | **88.4%** | **0.864** | **0.884** |
| TF-IDF + Logistic Regression   | 81.8% | 0.811 | 0.818 |

* The best epoch was chosen on the validation contracts; the test contracts were evaluated once.
* Per-class scores: [`results/legalbert_classification_report.txt`](results/legalbert_classification_report.txt)

![Confusion matrix on the test contracts](results/legalbert_confusion_matrix.png)

The weakest clause types are Volume Restriction (F1 0.65, only 15 test clauses), Change Of Control and Exclusivity (0.74 each). The most common mistakes are Anti-Assignment predicted as Change Of Control (both are about transferring the contract), Exclusivity predicted as Non-Compete, and real clauses such as Covenant Not To Sue or Limitation of Liability predicted as Other.

### Does it find the clause types a contract has?

The missing-clause finding stands on a second claim: that per-clause labels aggregate into a correct contract-level "present or absent". That step is measured on the same 76 held-out contracts — a clause type counts as found when at least one clause is predicted as that type at or above a confidence threshold.

| Threshold | Precision | Recall | Micro F1 | Macro F1 |
| --------- | --------- | ------ | -------- | -------- |
| 0.0  | 0.928 | 0.955 | 0.941 | 0.920 |
| 0.3  | 0.933 | 0.955 | 0.944 | 0.923 |
| **0.5** | **0.947** | **0.946** | **0.947** | **0.926** |
| 0.7  | 0.973 | 0.917 | 0.944 | 0.919 |
| 0.9  | 0.997 | 0.708 | 0.828 | 0.623 |

The app uses **0.5**, the threshold with the best micro F1. Contract-level scores are higher than the per-clause 88.4% because a contract usually contains several clauses of a type, so the model has more than one chance to find it.

Recall matters more than precision here: a clause type the model fails to find is reported to the user as *missing*, which is a false alarm. Recall is 1.00 for the types that matter most (Governing Law, Audit Rights, Insurance, Warranty Duration) and weakest for **Right of First Refusal (0.69)** and **Exclusivity (0.72)**. The app carries those numbers into the interface: a finding for a clause type whose detection recall is below 0.8 is labelled as the least reliable kind and asks to be checked by hand.

Full table: [`results/coverage_detection_report.txt`](results/coverage_detection_report.txt)

### Against a prompted 120B model

The obvious question about a fine-tuned 110M classifier is whether prompting a large model would do the same job for less work. Measured on 401 held-out test clauses (stratified, so every class is represented), with the fine-tuned model re-scored on exactly the same clauses:

| | Accuracy | Macro F1 | Weighted F1 | s / clause | $ / 1k clauses |
| --- | --- | --- | --- | --- | --- |
| **LegalBERT (fine-tuned, 110M, CPU)** | **0.873** | **0.859** | **0.872** | **0.18** | **0** |
| `openai/gpt-oss-120b`, zero-shot | 0.791 | 0.752 | 0.787 | 0.44 | 0.19 |
| `openai/gpt-oss-120b`, one example per class | 0.813 | 0.774 | 0.808 | 0.60 | 0.65 |

The fine-tuned model is **8 points more accurate** than a model roughly a thousand times its size, at less than half the latency and no marginal cost, on hardware with no GPU. Giving the large model one labelled example of every class closes **a quarter of the gap** (2.2 of 8.2 points) and **triples the cost**. Every answer named a valid label in both runs, so none of the gap is parsing failures.

Where the LLM struggles is telling near-neighbours apart without having seen the dataset's conventions. Zero-shot recall: Covenant Not To Sue 0.25, Volume Restriction 0.25, Post-Termination Services 0.53, Revenue/Profit Sharing 0.53 — while precision on those is 1.00, 1.00, 0.91 and 0.89. It is not wrong about what those clauses are; it does not reach for the label, because "which of these 20 labels applies" is a question about CUAD's taxonomy rather than about contracts in general.

The examples confirm it. Revenue/Profit Sharing recall jumps 0.53 → 0.87 and Post-Termination Services 0.53 → 0.63 once the model sees what the dataset means by them. Covenant Not To Sue and Volume Restriction stay at 0.25: one example is not enough to convey a boundary that the fine-tuned model learned from hundreds. That is what fine-tuning buys, and it is why the gap is widest on exactly the classes with the fewest examples.

Both sit below their full-test-set numbers because a stratified sample over-represents the rare, harder classes. All three rows are the same 401 clauses.

Reproduce: `python -m src.eval.llm_baseline --provider groq --model openai/gpt-oss-120b [--shots 1]` → [`results/llm_baseline_groq_openai-gpt-oss-120b_0shot.txt`](results/llm_baseline_groq_openai-gpt-oss-120b_0shot.txt)

### Does its confidence mean anything?

The coverage audit thresholds on confidence, so it matters whether a claimed 90% means 90%. Temperature scaling — one scalar, fitted on the validation contracts by minimising log likelihood — was tested once on the test contracts. It cannot change which class wins, so accuracy is identical either way; only the claimed confidence moves.

| On the test contracts | Before | After (T = 0.930) |
| --- | --- | --- |
| Accuracy | 0.8836 | 0.8836 |
| Mean confidence | 0.8581 | 0.8820 |
| Expected calibration error | 0.0333 | **0.0183** |
| Negative log likelihood | 0.4589 | **0.4494** |
| Brier score | 0.1772 | **0.1766** |

Two things worth noting, because neither is what the textbook predicts:

**The model was under-confident, not over-confident.** It claimed 85.8% while being 88.4% accurate, so the fitted temperature is *below* 1 and sharpens the distribution. Most neural networks over-state themselves; this one did the opposite, probably because the best epoch was selected on macro F1 over an imbalanced set.

**The gain is small, because it was already nearly calibrated.** ECE halved on test, but on validation it moved the *wrong* way, 0.0144 → 0.0209. Temperature is fitted to minimise log likelihood, not ECE, so that trade is expected — and NLL and Brier both improved. The honest summary is that calibration was worth checking, changed little, and that the useful product of the exercise is the abstention threshold below.

### Knowing when not to answer

With calibrated confidence, the app can decline instead of guessing. The threshold is chosen on the validation contracts as the most generous one whose kept clauses still reach 95% accuracy, then reported on test:

| Threshold | Clauses kept | Accuracy of kept | Sent for review | Of those, already correct |
| --- | --- | --- | --- | --- |
| 0.50 | 95.2% | 0.907 | 70 | 29 |
| 0.70 | 88.0% | 0.941 | 177 | 82 |
| 0.80 | 82.0% | 0.955 | 265 | 148 |
| **0.90** | **66.7%** | **0.972** | **489** | **345** |
| 0.95 | 53.8% | 0.982 | 678 | 521 |

At 0.90, two thirds of clauses keep a label and those are **97.2% accurate against 88.4%** when every clause is answered. The cost is stated in the last column: 489 clauses go for review and 345 of them would have been right anyway. For contract review that is the right direction — a wrong label a lawyer trusts costs more than a clause they were going to read regardless — but it is a trade, not a free improvement.

The app marks those clauses **needs review** rather than hiding the label, counts them in the summary, and can filter to them. This threshold is separate from the audit's own presence threshold; one decides whether a clause is shown with a label, the other whether a clause type counts as found.

Reproduce: `python -m src.eval.calibrate` → [`results/calibration_report.txt`](results/calibration_report.txt), [`results/calibration.json`](results/calibration.json), and a reliability diagram in [`results/calibration_reliability.png`](results/calibration_reliability.png).

![Reliability before and after temperature scaling](results/calibration_reliability.png)

### On whole contracts, from raw text

The table above starts from clauses the annotators had already marked out. A real upload starts from a whole contract, so clause splitting is part of the job. Six held-out contracts — one per contract type that has its own base rates — were run end to end from their raw text and compared with the annotations:

| | |
| --- | --- |
| Annotated clause types found | **35 of 38 (92%)** |
| Annotated types wrongly reported as missing | **0** |
| Found but below the confidence threshold | 2, reported as *unconfirmed* rather than missing |
| Types found that the lawyers did not mark | 18 |

No false alarms: both near-misses (Exclusivity in a sponsorship agreement, Volume Restriction in an endorsement agreement) landed in the unconfirmed bucket instead of being claimed as absent, which is what that bucket is for.

The 18 extra types are not all errors — CUAD annotators marked the categories they were asked about, so a type they left unmarked can still be in the contract.

**Limitation of Liability accounted for three of them, and the cause turned out to be the label set.** Reading the clauses, every one is an *indemnity*:

> "LICENSOR shall pay all damages awarded in a trial to a third Party." (confidence 0.93)
> "...SIERRA shall indemnify, defend and hold ENVISION harmless from any liability occasioned by a breach of warranty..." (0.80)

CUAD has 41 categories and **none of them is Indemnification** — only Cap On Liability, Uncapped Liability and Liquidated Damages. An indemnity clause therefore has no correct label available, and the nearest labelled concept is the one about who carries a loss, so that is where the model puts it. It is a gap in the taxonomy rather than a confusion the model could be trained out of with this data.

Two of the three are already caught by the abstention threshold and shown as *needs review*. The third, at 0.93 confidence, is not — a confidently wrong label is exactly the case calibration cannot fix. Closing it properly means adding an Indemnification class, which needs labels CUAD does not contain.

Reproduce with `python -m src.eval.make_test_documents` then `python -m src.eval.check_test_documents` → [`results/document_level_report.txt`](results/document_level_report.txt).

---

## ⚙️ How It Works

### 1. Dataset (`src/data/`)

CUAD has 13,823 annotated spans in 41 categories. The dataset is built in these steps:

1. **Drop entity categories.** Document Name, Parties, Agreement Date and Effective Date are names and dates, not clauses.
2. **Merge sub-categories.** CUAD labels attributes of one clause separately (a licence grant can also be "non-transferable" and "perpetual"). These are merged into one clause type (`src/data/label_mapping.py`).
3. **Remove ambiguous clauses.** 785 clauses were annotated under two different clause types; a single-label classifier cannot learn those.
4. **Keep clause types with at least 150 clauses.** This leaves 19 types and 7,725 clauses.
5. **Add an "Other" class.** The app classifies every sentence of a contract, and most sentences are none of these types. Three random unannotated passages per contract (1,517 in total) teach the model to say so.
6. **Split by contract.** 70% / 15% / 15% of contracts go to train / validation / test, so clauses from one contract never appear on both sides. Standard wording is often copied between contracts, so any text that appears in train is also removed from validation and test.

| Split      | Contracts | Clauses |
| ---------- | --------- | ------- |
| Train      | 356       | 6,107   |
| Validation | 76        | 1,573   |
| Test       | 76        | 1,469   |

### 2. Models (`src/models/`)

* **Baseline**: TF-IDF (unigrams and bigrams) + Logistic Regression with balanced class weights (`baseline.py`)
* **LegalBERT**: `nlpaueb/legal-bert-base-uncased` fine-tuned for 4 epochs, learning rate 2e-5, batch size 16, max length 256. The epoch with the best validation macro F1 is kept (`train_legalbert.py`). Trained on a Kaggle GPU in about 14 minutes, including setup.

### 3. Inference (`src/inference/predict.py`)

* Splits the document into clauses at blank lines and at sentence ends (`src/utils/text.py`); the same splitter is used to sample "Other" during training. Each clause keeps its character offsets in the original document, so the app can show the contract itself rather than a list of fragments
* Classifies all clauses in one batched pass and keeps the **three best guesses** per clause
* Assigns a **risk level (High / Medium / Low)** with hand-written rules that combine model confidence, the gap between the top two classes, risk phrases such as "without notice" or "not liable", and the clause type. `assess_risk()` returns every rule that fired, with its weight, so the app shows what produced a level instead of asserting it
* Applies the **fitted temperature** to the logits, if `results/calibration.json` exists, and marks a clause `needs_review` when its calibrated confidence is below the abstention threshold
* Finds the **key words** of a clause by removing one word at a time and measuring how much the probability of the predicted type drops. This costs one model pass per word, so it runs for a single clause on demand rather than for the whole document

### 4. Coverage audit (`src/inference/coverage.py`)

Which clause types a contract is *missing*, and how unusual that is.

* `src/data/clause_base_rates.py` counts how often each clause type appears across the 510 CUAD contracts, overall and per contract type, and writes [`results/clause_base_rates.json`](results/clause_base_rates.json) — 12 KB, so the app never needs the 40 MB `cuad.json` at runtime
* Base rates differ sharply by contract type, which is why they are kept separately for the 11 types with at least 15 contracts: IP Ownership is in **65%** of development agreements but **27%** of contracts overall; Insurance is in **71%** of supply agreements; Volume Restriction is in **65%** of endorsement agreements
* The contract type is read from the document's title (`guess_contract_type`), and can be overridden in the app
* A clause type counts as **found** only if one clause reaches 0.5 confidence. A type that was predicted only *below* that is reported as **unconfirmed**, not missing, because a weak detection is not evidence of absence
* A missing type is only reported if it appears in at least 20% of comparable contracts, and its **severity** comes from that base rate (≥65% High, ≥40% Medium, ≥20% Low)
* The **expected-coverage score** is the share of the usual clause types that were found, weighted by base rate
* Each finding carries the measured detection recall for that clause type, so the app can flag its own weak detectors

### 5. App (`src/app.py`)

* A **two-pane reader**: the contract in document order on the left, each clause tinted by risk level; pick a clause number to open it on the right
* The detail pane shows the model's three best guesses as bars, every risk rule that fired with its weight, and the key words highlighted in the clause — computed only for the clause being read
* Clauses the model is not confident enough about are marked **needs review**, counted in the summary, and filterable on their own
* A findings tab for the coverage audit, with the base rate and detection recall behind each finding
* A table view of every clause, filterable by risk level and clause type
* Risk uses a fixed status palette and is always paired with its own word, never colour alone; colours are mixed into the theme's own background, so the app is readable in light and dark mode
* One batched model pass per document, cached — changing a filter never re-runs the model
* CSV of the clauses, and a PDF report that leads with the findings (`src/report.py`)

---

## 🔁 What Changed From the First Version

The first version labelled clauses with keyword rules (for example, any clause containing "terminate" became *Termination*) and split the data randomly by clause. It reported 96.8% accuracy, but the keyword rules alone scored 95.8% on the same split, so the model was mostly re-learning the keywords.

This version uses CUAD's own annotations, splits by contract, reports results on a held-out test set, and adds the "Other" class so the model can be used on full contracts. The first notebook is kept in [`notebooks/v1_keyword_labels_legalbert.ipynb`](notebooks/v1_keyword_labels_legalbert.ipynb).

The third round added what the classifier alone could not answer: the clause types a contract is **missing**, measured against CUAD base rates and evaluated at the contract level; the three best guesses and the risk rules that fired, so a prediction can be inspected; and a two-pane reader in place of a scrolling list of cards. Key words moved to one clause at a time, which took the sample contract from about a minute to **6 seconds**.

---

## 📂 Project Structure

```text
legal-auditor-ai/
├── data/
│   ├── raw/cuad.json                  # CUAD contracts and annotations
│   └── processed/                     # train.csv, val.csv, test.csv
├── notebooks/
│   └── v1_keyword_labels_legalbert.ipynb
├── results/                           # Metrics, reports, confusion matrix, clause base rates
├── src/
│   ├── data/
│   │   ├── build_dataset.py           # CUAD -> train / val / test, split by contract
│   │   ├── clause_base_rates.py       # How often each clause type appears in CUAD
│   │   └── label_mapping.py           # Merging CUAD sub-categories into clause types
│   ├── models/
│   │   ├── baseline.py                # TF-IDF + Logistic Regression
│   │   └── train_legalbert.py         # LegalBERT fine-tuning and evaluation
│   ├── inference/
│   │   ├── predict.py                 # Classification, risk rules, key words
│   │   └── coverage.py                # Clause types missing from a contract
│   ├── eval/
│   │   ├── coverage_eval.py           # Contract-level presence detection on the test set
│   │   ├── calibrate.py               # Temperature scaling and the abstention threshold
│   │   ├── llm_baseline.py            # The same clauses through a prompted LLM
│   │   ├── make_test_documents.py     # Whole contracts plus an answer key
│   │   └── check_test_documents.py    # The full pipeline on raw contract text
│   ├── utils/                         # Settings and clause splitting
│   ├── report.py                      # CSV and PDF audit report
│   └── app.py                         # Streamlit two-pane reader
├── tests/                             # Clause splitting, coverage logic, app smoke test
├── requirements.txt
└── README.md
```

---

## 🚀 Installation & Usage

```bash
git clone https://github.com/gilgamish-hub/legal-auditor-ai.git
cd legal-auditor-ai
pip install -r requirements.txt
```

Run everything from the repository root.

**1. Build the dataset**

```bash
python -m src.data.build_dataset
```

**2. Train and evaluate the baseline**

```bash
python -m src.models.baseline
```

**3. Fine-tune LegalBERT** (a GPU is strongly recommended)

```bash
python src/models/train_legalbert.py
```

This writes the model to `legal_model/` and the scores to `results/`. On Kaggle, upload `data/processed/` as a dataset and run the script with a GPU; it finds the data automatically. The trained model is not stored in this repository because of its size; put it in `model/legal_model/`.

**4. Build the clause base rates** (needs `data/raw/cuad.json`; the output is committed, so this is only needed if the dataset changes)

```bash
python -m src.data.clause_base_rates
```

**5. Measure contract-level presence detection**

```bash
python -m src.eval.coverage_eval
```

**6. Start the app**

```bash
streamlit run src/app.py
```

**Tests**

```bash
pytest -m "not slow"   # clause splitting and coverage logic, under a second
pytest                 # adds an end-to-end app render through the real model
```

**Calibrate and set the abstention threshold**

```bash
python -m src.eval.calibrate
```

Writes `results/calibration.json`, which inference picks up automatically. Without it the temperature is 1.0, so nothing depends on this having been run. Re-run `coverage_eval` and `check_test_documents` afterwards, since every confidence moves.

**Test documents with an answer key**

```bash
python -m src.eval.make_test_documents    # 6 held-out contracts as .txt and .pdf, plus ANSWER_KEY.md
python -m src.eval.check_test_documents   # compares the app's findings with the annotations
```

The answer key is built from the CUAD annotations, so checking the app is a comparison against the lawyers' labels rather than a legal judgement.

**Compare against a prompted LLM**

```bash
GROQ_API_KEY=... python -m src.eval.llm_baseline --provider groq --model llama-3.3-70b-versatile
python -m src.eval.llm_baseline --provider stub --limit 60      # no key, no network: checks the pipeline
```

Runs on a stratified sample (400 clauses by default, `--limit 0` for all 1,469) because free tiers are rate limited, and caches every answer to `.jsonl` so an interrupted run resumes. `--shots 1` switches from zero-shot to one example per class, drawn from the training split only.

**Contracts from outside the dataset**

```bash
SEC_USER_AGENT="Your Name your-email@example.com" python -m src.eval.fetch_edgar_contracts --query "supply agreement"
```

CUAD was built from EDGAR filings up to about 2020. This downloads recent Exhibit 10 contracts from the same system, which have no annotations: they test that the app holds up on unseen drafting, not that it is correct. The SEC [asks automated requests](https://www.sec.gov/os/webmaster-faq#developers) to declare a contact address, which is why the user agent is not hardcoded.

---

## 🛠️ Tech Stack

| Category        | Technology                                     |
| --------------- | ---------------------------------------------- |
| Language        | Python                                         |
| Deep learning   | PyTorch, Hugging Face Transformers (LegalBERT) |
| Classical ML    | Scikit-learn (TF-IDF, Logistic Regression)     |
| Data processing | Pandas, NumPy                                  |
| App             | Streamlit                                      |
| PDF             | PyMuPDF (reading), ReportLab (report export)   |
| Charts          | Matplotlib (confusion matrix during training)  |
| Tests           | Pytest, Streamlit AppTest                      |

---

## ⚠️ Limitations

* One label per clause: clauses that CUAD annotates under two types were removed from the data
* "Other" is sampled at random, so it also contains clause types that were dropped for having too few examples
* Clause splitting is punctuation-based and does not follow the contract's section structure
* Risk levels come from hand-written rules, not a learned or validated risk model, and are not legal advice. The app shows which rules fired so the reasoning is at least visible
* The 19 clause types are CUAD's, so anything it does not annotate has no correct label. **Indemnification is the clearest gap**: CUAD has no such category, and indemnity clauses are therefore classified as Limitation of Liability or Other
* Abstention buys accuracy with coverage: at the chosen threshold a third of clauses are sent for review, and most of those would have been labelled correctly anyway
* Calibration is a single temperature fitted on 1,573 validation clauses. It is not per-class, so a class that is individually mis-calibrated stays that way
* The coverage audit compares against CUAD, which is US commercial contracts filed with the SEC. Base rates from that collection do not transfer to other jurisdictions or to consumer contracts
* Base rates per contract type exist for 11 contract types (247 of the 510 contracts); everything else falls back to the overall rates
* Contract-level presence detection was measured on annotated clauses plus sampled "Other" text, not on every sentence of a raw PDF, so clause splitting on real uploads is not covered by that number
* Only text-based PDFs are supported (no OCR for scanned documents)
* Key words need one model pass per word, so they are computed for one clause at a time. The app highlights every occurrence of a key word in the clause, though only one position was measured
* English only, and the base rates come from US contracts filed with the SEC, so nothing here transfers to Indian contract drafting
* Clauses longer than 256 tokens are truncated. This affects 1.8% of training clauses and **none** of the 403 clauses in the six whole test contracts (median 33 tokens, longest 222), so the limit is not currently binding

---

## 🚀 Future Work

* **An Indemnification class**, which the document-level check showed the taxonomy is missing. CUAD has no labels for it, so this needs either hand-labelling or a second source
* **A per-clause-type risk rubric** instead of one global keyword list — what makes a termination clause risky (unilateral, no notice, no cure period) has nothing to do with what makes a licence grant risky (perpetual, irrevocable, sublicensable) — scored against a hand-labelled set so the rules are measured rather than asserted
* **Risk from one party's side**: an uncapped indemnity is a gift to one party and a liability for the other
* A second provider for the LLM comparison, and the same comparison on the coverage audit rather than only per-clause labels
* Multi-label classification, so overlapping annotations can be kept
* Serve the model through a FastAPI endpoint, with an int8 export for faster CPU inference

---

## 📄 Licence and attribution

Three different sets of terms apply, because the code, the data and the weights come from different places:

| Part | Licence |
| --- | --- |
| The code in this repository | MIT ([`LICENSE`](LICENSE)) |
| Training data — [CUAD](https://www.atticusprojectai.org/cuad), © The Atticus Project | CC BY 4.0 |
| Base model — [LEGAL-BERT](https://huggingface.co/nlpaueb/legal-bert-base-uncased) | CC BY-SA 4.0 |
| [The fine-tuned weights](https://huggingface.co/GILGAMISH/legal-auditor-legalbert) | CC BY-SA 4.0, inherited from LEGAL-BERT |

The weights are share-alike because LEGAL-BERT is, not because CUAD is — CUAD asks only for attribution. The MIT terms cover the code and do not extend to the model.

Nothing in this project is legal advice.

---

## 👨‍💻 Author

**Jatin Pal**
