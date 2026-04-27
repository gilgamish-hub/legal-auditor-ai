# ⚖️ Legal Auditor AI

### Intelligent Legal Document Analysis & Risk Assessment System

---

## 🧠 Overview

**Legal Auditor AI** is an AI-driven system designed to automate the analysis of legal documents such as contracts, agreements, and policies.

The system leverages **Natural Language Processing (NLP)** and **Machine Learning techniques** to extract key clauses, assess risks, and generate meaningful insights for faster and more reliable decision-making.

This project aims to reduce manual effort in legal auditing while improving consistency and accuracy.

---

## 🎯 Objectives

* Automate legal document review
* Identify high-risk clauses and inconsistencies
* Provide explainable AI-based insights
* Assist users in understanding complex legal text

---

## ✨ Key Features

### 📄 1. Document Processing

* Supports `.txt` / `.pdf` legal documents
* Preprocessing using tokenization, stopword removal, and normalization

---

### 🔍 2. Clause Extraction

* Identifies important clauses such as:

  * Liability
  * Termination
  * Payment terms
  * Confidentiality
* Uses rule-based + NLP-based extraction

---

### ⚠️ 3. Risk Detection System

* Flags potentially risky or ambiguous clauses
* Detects:

  * Unclear obligations
  * Missing conditions
  * One-sided agreements

---

### 📊 4. Risk Scoring Model

* Assigns a **risk score (0–100)** to documents
* Based on:

  * Frequency of risky keywords
  * Contextual analysis
  * Clause imbalance

---

### 🤖 5. Explainable AI (SHAP Integration)

* Uses **SHAP (SHapley Additive exPlanations)** for interpretability
* Explains:

  * Why a document is considered risky
  * Which features contributed most

---

### 🧾 6. Summary Generation

* Generates concise summaries of long legal documents
* Highlights key insights and decisions

---

### 💻 7. User Interface (UI)

* Simple interface built using **Streamlit / Flask**
* Features:

  * Upload document
  * View extracted clauses
  * See risk score
  * Get explanations

---

## 🛠️ Tech Stack

| Category         | Technology Used   |
| ---------------- | ----------------- |
| Programming      | Python            |
| NLP              | spaCy / NLTK      |
| Machine Learning | Scikit-learn      |
| Explainability   | SHAP              |
| Data Processing  | Pandas, NumPy     |
| UI (Optional)    | Streamlit / Flask |

---

## 📂 Project Structure

legal-auditor-ai/
│
├── data/                  # Sample legal documents
├── models/                # Trained ML models
├── src/                   # Core modules
│   ├── preprocessing.py
│   ├── clause_extraction.py
│   ├── risk_analysis.py
│   ├── explainability.py
│
├── app.py                 # Main application (UI / CLI)
├── requirements.txt
└── README.md

---

## ⚙️ Installation & Setup

```bash
git clone https://github.com/gilgamish-hub/legal-auditor-ai.git
cd legal-auditor-ai
pip install -r requirements.txt
```

---

## ▶️ Usage

```bash
python app.py
```

* Upload a legal document
* View extracted clauses
* Analyze risk score
* Interpret results with explanations

---

## 📊 Sample Workflow

1. Upload contract
2. System preprocesses text
3. Extracts key clauses
4. Detects risks
5. Assigns risk score
6. Displays explanation using SHAP

---

## 📌 Use Cases

* 📑 Legal professionals for contract auditing
* 🏢 Startups reviewing agreements
* 🎓 Students learning legal NLP
* ⚖️ Compliance teams for risk assessment

---

## 🚀 Future Enhancements

* Transformer-based models (BERT for legal text)
* Multi-language legal document support
* Real-time contract comparison
* Integration with legal databases
* Advanced risk prediction models

---

## ⚠️ Limitations

* Works best on structured legal documents
* Rule-based extraction may miss complex clauses
* Requires domain-specific tuning for high accuracy

---

## 👨‍💻 Author

**Jatin Pal**

---