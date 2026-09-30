# ⚖️ Legal Auditor AI

### Clause classification and risk flagging for contracts

---

## 🧠 Overview

Legal Auditor AI takes a contract (pasted text or a PDF), splits it into clauses, classifies each clause with a fine-tuned **LegalBERT** model, assigns a risk level, and shows which words influenced the prediction most. The results can be downloaded as a CSV or PDF report.

---

## ⚙️ How It Works

### 1. Dataset (`src/data/`)

* Clauses are extracted from **CUAD**, a public corpus of 510 commercial contracts.
* The processed dataset has **2,156 clauses in 5 categories**:

| Category        | Clauses |
| --------------- | ------- |
| Termination     | 500     |
| Payment         | 500     |
| Liability       | 500     |
| Legal (governing law, disputes) | 500 |
| Confidentiality | 156     |

### 2. Models

* **Baseline**: TF-IDF + Logistic Regression (`src/models/baseline.py`)
* **LegalBERT**: `nlpaueb/legal-bert-base-uncased` fine-tuned for 3 epochs, learning rate 2e-5, max length 256 (`notebooks/legal_bert_finetune.ipynb`)

### 3. Inference (`src/inference/predict.py`)

* Splits the document into clauses on line breaks, full stops and semicolons
* Classifies each clause and returns the class probabilities
* Assigns a **risk level (High / Medium / Low)** with rules that combine model confidence, the gap between the top two classes, risk phrases such as "without notice" or "not liable", and the clause category
* Finds the **key words** of a clause by removing one word at a time and measuring how much the model's confidence changes

### 4. App (`src/app.py`)

* Streamlit interface: paste text or upload a PDF
* Risk counts, charts, and a card per clause with its key words highlighted
* CSV and PDF report download

---

## 📊 Results

Validation split: 216 clauses (10% of the data, stratified).

| Model                                   | Accuracy | Weighted F1 |
| --------------------------------------- | -------- | ----------- |
| LegalBERT (fine-tuned)                  | 96.8%    | 0.968       |
| TF-IDF + Logistic Regression (same split) | 92.1%  | 0.922       |
| Keyword rules only, no model            | 95.8%    | -           |

### ⚠️ Known limitation of these results

The category labels in the current dataset are assigned by keyword rules in `src/data/preprocess.py`, not taken from CUAD's own annotations. The same keyword rules score 95.8% on the validation split without any model, so the numbers above mostly show that the models recover those keywords. The dataset also contains 153 duplicate clauses and has no separate test set.

**Planned fix:** use CUAD's own lawyer-annotated clause categories as labels, split the data by contract, and report results on a held-out test set.

---

## 📂 Project Structure

```text
legal-auditor-ai/
├── data/
│   ├── raw/cuad.json                 # CUAD contracts and annotations
│   └── processed/cuad_processed.csv  # Clause dataset used for training
├── notebooks/
│   └── legal_bert_finetune.ipynb     # LegalBERT fine-tuning and evaluation
├── src/
│   ├── data/                         # Loading, labelling and balancing the dataset
│   ├── models/baseline.py            # TF-IDF + Logistic Regression baseline
│   ├── inference/predict.py          # Clause splitting, classification, risk level, key words
│   ├── utils/config.py               # Paths and settings
│   └── app.py                        # Streamlit app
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

**2. Train the baseline**

```bash
python -m src.models.baseline
```

**3. Fine-tune LegalBERT**

Run `notebooks/legal_bert_finetune.ipynb` on a GPU (it was run on Kaggle). It saves the model as `legal_model.zip`. The trained model is not stored in this repository because of its size; unzip it into `model/legal_model/`.

**4. Start the app**

```bash
streamlit run src/app.py
```

---

## 🛠️ Tech Stack

| Category        | Technology                                  |
| --------------- | ------------------------------------------- |
| Language        | Python                                      |
| Deep learning   | PyTorch, Hugging Face Transformers (LegalBERT) |
| Classical ML    | Scikit-learn (TF-IDF, Logistic Regression)  |
| Data processing | Pandas, NumPy                               |
| App             | Streamlit, Matplotlib                       |
| PDF             | PyMuPDF (reading), ReportLab (report export) |

---

## ⚠️ Limitations

* Labels are keyword-derived (see Results)
* Clause splitting is punctuation-based, so it produces sentences and not true legal clauses
* Risk levels come from hand-written rules and are not legal advice
* Only text-based PDFs are supported (no OCR for scanned documents)

---

## 🚀 Future Work

* Relabel with CUAD's own categories and evaluate on a held-out test set
* Serve the model through a FastAPI endpoint
* Docker setup and a hosted demo

---

## 👨‍💻 Author

**Jatin Pal**
