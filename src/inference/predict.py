import os
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.utils.text import split_clauses

# =============================
# Load model
# =============================
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Use model/legal_model if it exists, otherwise download the published model.
# LEGAL_MODEL overrides both (a local path or a Hugging Face model id).
LOCAL_MODEL = os.path.join(ROOT, "model", "legal_model")
HUB_MODEL = "GILGAMISH/legal-auditor-legalbert"
MODEL_DIR = os.environ.get("LEGAL_MODEL") or (LOCAL_MODEL if os.path.isdir(LOCAL_MODEL) else HUB_MODEL)

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

model.eval()

# Label names are saved in the model config during training
id2label = model.config.id2label
OTHER_LABEL = "Other"


# =============================
# Predict clauses
# =============================
def predict_probs(texts, batch_size=32):
    all_probs = []

    for i in range(0, len(texts), batch_size):
        inputs = tokenizer(
            texts[i:i + batch_size],
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=256
        )

        with torch.no_grad():
            outputs = model(**inputs)

        all_probs.append(torch.softmax(outputs.logits, dim=1).numpy())

    return np.concatenate(all_probs)


def predict_clause(text):
    probs = predict_probs([text])[0]

    pred_idx = int(np.argmax(probs))
    confidence = probs[pred_idx]
    label = id2label[pred_idx]

    return label, confidence, probs


# =============================
# Risk scoring
# =============================
def get_risk_from_probs(probs, category, clause):
    clause = clause.lower()

    max_prob = max(probs)
    sorted_probs = sorted(probs, reverse=True)
    gap = sorted_probs[0] - sorted_probs[1]

    score = 0

    # =============================
    # 🔹 Confidence (only extreme matters)
    # =============================
    if max_prob > 0.97:
        score += 1   # not too aggressive

    # =============================
    # 🔹 Uncertainty (important signal)
    # =============================
    if gap < 0.12:
        score += 1   # model confused → risky

    # =============================
    # 🔹 Strong risk patterns (ONLY these trigger high)
    # =============================
    high_risk_patterns = [
        "without notice",
        "terminate immediately",
        "not liable",
        "no liability",
        "under any circumstances",
        "indemnify",
        "penalty",
        "breach"
    ]

    if any(p in clause for p in high_risk_patterns):
        score += 3   # strong jump → High possible

    # =============================
    # 🔹 Mild patterns (light influence)
    # =============================
    mild_patterns = [
        "terminate",
        "liability",
        "delay",
        "damages"
    ]

    if any(p in clause for p in mild_patterns):
        score += 1

    # =============================
    # 🔹 Category influence (very light)
    # =============================
    if category == "Limitation of Liability":
        score += 1

    # =============================
    # 🔥 FINAL THRESHOLDS
    # =============================
    if score >= 4:
        return "High"
    elif score >= 2:
        return "Medium"
    else:
        return "Low"


# =============================
# Key words
# =============================
def get_important_words(text, top_k=5):
    words = text.split()
    if len(words) < 2:
        return words

    full_probs = predict_probs([text])[0]
    pred_idx = int(np.argmax(full_probs))

    # Remove one word at a time and measure how much the predicted class loses
    masked = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    masked_probs = predict_probs(masked)[:, pred_idx]
    impact = full_probs[pred_idx] - masked_probs

    top = np.argsort(impact)[::-1][:top_k]
    return [words[i] for i in top]


# =============================
# MAIN FUNCTION
# =============================
def audit_document(text):
    clauses = split_clauses(text)
    if not clauses:
        return []

    all_probs = predict_probs(clauses)

    report = []

    for clause, probs in zip(clauses, all_probs):
        pred_idx = int(np.argmax(probs))
        label = id2label[pred_idx]

        risk = get_risk_from_probs(probs, label, clause)

        # Key words are only worth computing for recognised clause types
        important_words = [] if label == OTHER_LABEL else get_important_words(clause)

        report.append({
            "clause": clause,
            "category": label,
            "risk": risk,
            "confidence": float(probs[pred_idx]),
            "keywords": important_words
        })

    return report
