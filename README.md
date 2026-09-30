# ⚖️ Legal Auditor AI

### Contract clause classification with LegalBERT, trained on lawyer-annotated contracts

**[Live demo](https://jatin-legal-auditor.streamlit.app)** · **[Model on Hugging Face](https://huggingface.co/GILGAMISH/legal-auditor-legalbert)**

---

## 🧠 Overview

Legal Auditor AI takes a contract (pasted text or a PDF), splits it into clauses and classifies each clause with a fine-tuned **LegalBERT** model into one of **19 clause types** (Governing Law, Limitation of Liability, Anti-Assignment, Audit Rights, ...) or **Other**. Each clause gets a risk level and the words that influenced the prediction most. The results can be downloaded as a CSV or PDF report.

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

* Splits the document into clauses at blank lines and at sentence ends (`src/utils/text.py`); the same splitter is used to sample "Other" during training
* Classifies all clauses in batches
* Assigns a **risk level (High / Medium / Low)** with hand-written rules that combine model confidence, the gap between the top two classes, risk phrases such as "without notice" or "not liable", and the clause type
* Finds the **key words** of a clause by removing one word at a time and measuring how much the probability of the predicted type drops

### 4. App (`src/app.py`)

* Streamlit interface: paste text or upload a PDF
* Risk counts, charts, and a card per clause with its key words highlighted
* "Other" text is hidden unless you ask for it
* CSV and PDF report download

---

## 🔁 What Changed From the First Version

The first version labelled clauses with keyword rules (for example, any clause containing "terminate" became *Termination*) and split the data randomly by clause. It reported 96.8% accuracy, but the keyword rules alone scored 95.8% on the same split, so the model was mostly re-learning the keywords.

This version uses CUAD's own annotations, splits by contract, reports results on a held-out test set, and adds the "Other" class so the model can be used on full contracts. The first notebook is kept in [`notebooks/v1_keyword_labels_legalbert.ipynb`](notebooks/v1_keyword_labels_legalbert.ipynb).

---

## 📂 Project Structure

```text
legal-auditor-ai/
├── data/
│   ├── raw/cuad.json                  # CUAD contracts and annotations
│   └── processed/                     # train.csv, val.csv, test.csv
├── notebooks/
│   └── v1_keyword_labels_legalbert.ipynb
├── results/                           # Metrics, classification report, confusion matrix
├── src/
│   ├── data/                          # Loading CUAD, labels, "Other" sampling, contract split
│   ├── models/
│   │   ├── baseline.py                # TF-IDF + Logistic Regression
│   │   └── train_legalbert.py         # LegalBERT fine-tuning and evaluation
│   ├── inference/predict.py           # Classification, risk level, key words
│   ├── utils/                         # Settings and clause splitting
│   └── app.py                         # Streamlit app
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

**4. Start the app**

```bash
streamlit run src/app.py
```

---

## 🛠️ Tech Stack

| Category        | Technology                                     |
| --------------- | ---------------------------------------------- |
| Language        | Python                                         |
| Deep learning   | PyTorch, Hugging Face Transformers (LegalBERT) |
| Classical ML    | Scikit-learn (TF-IDF, Logistic Regression)     |
| Data processing | Pandas, NumPy                                  |
| App             | Streamlit, Matplotlib                          |
| PDF             | PyMuPDF (reading), ReportLab (report export)   |

---

## ⚠️ Limitations

* One label per clause: clauses that CUAD annotates under two types were removed from the data
* "Other" is sampled at random, so it also contains clause types that were dropped for having too few examples
* Clause splitting is punctuation-based and does not follow the contract's section structure
* Risk levels come from hand-written rules and are not legal advice
* Only text-based PDFs are supported (no OCR for scanned documents)
* Key words need one model pass per word, which is slow on long contracts without a GPU

---

## 🚀 Future Work

* Multi-label classification, so overlapping annotations can be kept
* Serve the model through a FastAPI endpoint
* Docker setup and a hosted demo

---

## 👨‍💻 Author

**Jatin Pal**
