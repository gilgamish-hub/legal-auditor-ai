import torch
import numpy as np
import re
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# =============================
# Load model
# =============================
MODEL_NAME = "model/legal_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

model.eval()

# =============================
# Label mapping
# =============================
id2label = {
    0: "Confidentiality",
    1: "Legal",
    2: "Liability",
    3: "Payment",
    4: "Termination"
}

# =============================
# Predict clause
# =============================
# def predict_clause(text):
#     inputs = tokenizer(
#         text,
#         return_tensors="pt",
#         truncation=True,
#         padding=True,
#         max_length=256
#     )

#     with torch.no_grad():
#         outputs = model(**inputs)

#     probs = torch.softmax(outputs.logits, dim=1).numpy()[0]

#     pred_idx = np.argmax(probs)
#     confidence = probs[pred_idx]

#     label = id2label[pred_idx]

#     return label, confidence



def predict_clause(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1).numpy()[0]

    pred_idx = np.argmax(probs)
    confidence = probs[pred_idx]
    label = id2label[pred_idx]

    return label, confidence, probs


# =============================
# Risk scoring
# =============================
# def get_risk(confidence):
#     if confidence > 0.95:
#         return "High"
#     elif confidence > 0.75:
#         return "Medium"
#     else:
#         return "Low"



# import re

# def get_risk(clause, category, confidence):
#     clause = clause.lower()

#     risk_score = 0

#     # =============================
#     # 🔹 Confidence contribution
#     # =============================
#     if confidence > 0.9:
#         risk_score += 2
#     elif confidence > 0.75:
#         risk_score += 1

#     # =============================
#     # 🔹 High-risk keywords
#     # =============================
#     high_risk_patterns = [
#         r"terminate immediately",
#         r"without notice",
#         r"not liable",
#         r"no liability",
#         r"unlimited liability",
#         r"under any circumstances",
#         r"indemnify",
#         r"penalty",
#         r"breach",
#     ]

#     for pattern in high_risk_patterns:
#         if re.search(pattern, clause):
#             risk_score += 2

#     # =============================
#     # 🔹 Medium-risk keywords
#     # =============================
#     medium_risk_patterns = [
#         r"terminate",
#         r"liability",
#         r"payment",
#         r"delay",
#         r"damages",
#     ]

#     for pattern in medium_risk_patterns:
#         if re.search(pattern, clause):
#             risk_score += 1

#     # =============================
#     # 🔹 Category weighting (light)
#     # =============================
#     if category in ["Liability", "Termination"]:
#         risk_score += 1



# def get_risk_from_probs(probs, category):
#     max_prob = max(probs)
#     sorted_probs = sorted(probs, reverse=True)

#     # Confidence gap (uncertainty measure)
#     gap = sorted_probs[0] - sorted_probs[1]

#     score = 0

#     # 🔹 High confidence
#     if max_prob > 0.9:
#         score += 2
#     elif max_prob > 0.75:
#         score += 1

#     # 🔹 Uncertainty (small gap = risky)
#     if gap < 0.2:
#         score += 1

#     # 🔹 Category importance
#     if category in ["Liability", "Termination"]:
#         score += 1

#     if score >= 3:
#         return "High"
#     elif score == 2:
#         return "Medium"
#     else:
#         return "Low"




#     # =============================
#     # 🔹 Final decision
#     # =============================
#     if risk_score >= 4:
#         return "High"
#     elif risk_score >= 2:
#         return "Medium"
#     else:
#         return "Low"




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
    if category == "Liability":
        score += 1

    # =============================
    # 🔥 FINAL THRESHOLDS (KEY FIX)
    # =============================
    if score >= 4:
        return "High"
    elif score >= 2:
        return "Medium"
    else:
        return "Low"




# =============================
# Clause splitting
# =============================
def split_clauses(text):
    clauses = re.split(r'\n|\.|;', text)
    return [c.strip() for c in clauses if len(c.strip()) > 30]


# =============================
# MAIN FUNCTION (IMPORTANT)
# =============================
# def audit_document(text):
#     clauses = split_clauses(text)

#     report = []

#     for clause in clauses:
#         label, confidence = predict_clause(clause)
#         risk = get_risk(clause, label, confidence)

#         report.append({
#             "clause": clause,
#             "category": label,
#             "risk": risk,
#             "confidence": float(confidence)
#         })

#     return report



def audit_document(text):
    clauses = split_clauses(text)

    report = []

    for clause in clauses:
        label, confidence, probs = predict_clause(clause)

        risk = get_risk_from_probs(probs, label, clause)

        important_words = get_important_words(clause)

        report.append({
            "clause": clause,
            "category": label,
            "risk": risk,
            "confidence": float(confidence),
            "keywords": important_words
        })

    return report


def get_important_words(text, top_k=5):
    words = text.split()
    scores = []

    for word in words:
        masked = text.replace(word, "")

        _, _, probs_full = predict_clause(text)
        _, _, probs_masked = predict_clause(masked)

        impact = max(probs_full) - max(probs_masked)
        scores.append((word, impact))

    # sort by impact
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    return [w for w, _ in scores[:top_k]]