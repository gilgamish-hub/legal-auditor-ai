import functools
import json
import os

import numpy as np

from src.utils.config import ABSTAIN_CONFIDENCE, CALIBRATION_PATH
from src.utils.text import clean_text, split_with_offsets

# torch and transformers are imported inside the functions that need them: together
# they take about three seconds to import, and the app should draw its interface
# before paying that.

# =============================
# Load model
# =============================
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Use model/legal_model if it exists, otherwise download the published model.
# LEGAL_MODEL overrides both (a local path or a Hugging Face model id).
LOCAL_MODEL = os.path.join(ROOT, "model", "legal_model")
HUB_MODEL = "GILGAMISH/legal-auditor-legalbert"
MODEL_DIR = os.environ.get("LEGAL_MODEL") or (LOCAL_MODEL if os.path.isdir(LOCAL_MODEL) else HUB_MODEL)

OTHER_LABEL = "Other"
MAX_LENGTH = 256


# The model is 440 MB and is downloaded on first use when there is no local copy,
# so it is loaded on the first prediction rather than on import. Importing this
# module stays cheap, which lets the app draw its interface before paying for it.
@functools.lru_cache(maxsize=1)
def load_model():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()

    return tokenizer, model


def clause_labels():
    """Label names, saved into the model config during training."""
    _, model = load_model()

    return model.config.id2label


# =============================
# Predict clauses
# =============================
def predict_logits(texts, batch_size=32):
    """Raw scores, before any softmax. Temperature scaling is fitted on these."""
    import torch

    tokenizer, model = load_model()

    batches = []

    for i in range(0, len(texts), batch_size):
        inputs = tokenizer(
            texts[i:i + batch_size],
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH
        )

        with torch.no_grad():
            outputs = model(**inputs)

        batches.append(outputs.logits.numpy())

    return np.concatenate(batches)


def softmax(logits, temperature=1.0):
    scaled = logits / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exponentiated = np.exp(scaled)

    return exponentiated / exponentiated.sum(axis=1, keepdims=True)


@functools.lru_cache(maxsize=1)
def temperature():
    """The temperature fitted on the validation contracts by src/eval/calibrate.py.

    Above 1 it softens over-confident probabilities. Without the file, 1.0 leaves the
    model's own output untouched, so inference never depends on calibration having run.
    """
    path = os.path.join(ROOT, CALIBRATION_PATH)
    if not os.path.exists(path):
        return 1.0

    with open(path, encoding="utf-8") as f:
        return float(json.load(f)["temperature"])


@functools.lru_cache(maxsize=1)
def abstain_threshold():
    """Below this calibrated confidence a clause is shown as needing review.

    Chosen on the validation contracts by src/eval/calibrate.py as the most generous
    threshold still reaching its accuracy target; falls back to the config default
    when calibration has not been run.
    """
    path = os.path.join(ROOT, CALIBRATION_PATH)
    if not os.path.exists(path):
        return ABSTAIN_CONFIDENCE

    with open(path, encoding="utf-8") as f:
        return float(json.load(f).get("abstain_threshold", ABSTAIN_CONFIDENCE))


def predict_probs(texts, batch_size=32, calibrated=True):
    logits = predict_logits(texts, batch_size=batch_size)

    return softmax(logits, temperature() if calibrated else 1.0)


def predict_clause(text):
    probs = predict_probs([text])[0]

    pred_idx = int(np.argmax(probs))
    confidence = probs[pred_idx]
    label = clause_labels()[pred_idx]

    return label, confidence, probs


# =============================
# Risk scoring
# =============================
# Phrases that put one party at a disadvantage without a counterweight
HIGH_RISK_PATTERNS = [
    "without notice",
    "terminate immediately",
    "not liable",
    "no liability",
    "under any circumstances",
    "indemnify",
    "penalty",
    "breach",
]

# The same subject matter, but neutral wording on its own
MILD_PATTERNS = [
    "terminate",
    "liability",
    "delay",
    "damages",
]

RISK_THRESHOLDS = [(4, "High"), (2, "Medium")]

# These rules are hand-written, not learned. Every rule that fires is returned
# so the app can show what produced a risk level instead of asserting it.
def assess_risk(probs, category, clause):
    lowered = clause.lower()

    sorted_probs = sorted(probs, reverse=True)
    gap = sorted_probs[0] - sorted_probs[1]

    score = 0
    reasons = []

    if sorted_probs[0] > 0.97:
        score += 1
        reasons.append(("Clearly this clause type", f"confidence {sorted_probs[0]:.0%}", 1))

    if gap < 0.12:
        score += 1
        reasons.append(("Model is undecided between two clause types", f"gap {gap:.2f}", 1))

    hits = [p for p in HIGH_RISK_PATTERNS if p in lowered]
    if hits:
        score += 3
        reasons.append(("One-sided wording", ", ".join(f'"{h}"' for h in hits), 3))

    mild = [p for p in MILD_PATTERNS if p in lowered]
    if mild:
        score += 1
        reasons.append(("Mentions termination or liability", ", ".join(f'"{m}"' for m in mild), 1))

    if category == "Limitation of Liability":
        score += 1
        reasons.append(("Clause type carries liability", category, 1))

    level = next((name for cutoff, name in RISK_THRESHOLDS if score >= cutoff), "Low")

    return {"level": level, "score": score, "reasons": reasons}


def get_risk_from_probs(probs, category, clause):
    return assess_risk(probs, category, clause)["level"]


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


def top_alternatives(probs, k=3):
    """The classes the model considered, so a weak prediction can be inspected."""
    order = np.argsort(probs)[::-1][:k]
    labels = clause_labels()

    return [
        {"category": labels[int(i)], "confidence": float(probs[i])}
        for i in order
    ]


# =============================
# MAIN FUNCTION
# =============================
def audit_document(text, with_keywords=False):
    """Classify every clause of a document.

    Each row carries the clause's position in the original text, so the app can
    show the contract itself rather than a list of fragments.

    Key words need one model pass per word, which is the slowest part by far, so
    they are off by default and computed per clause by explain_clause() when a
    clause is opened.
    """
    spans = split_with_offsets(text)
    if not spans:
        return []

    clauses = [clean_text(text[start:end]) for start, end in spans]
    all_probs = predict_probs(clauses)
    labels = clause_labels()
    threshold = abstain_threshold()

    report = []

    for (start, end), clause, probs in zip(spans, clauses, all_probs):
        pred_idx = int(np.argmax(probs))
        label = labels[pred_idx]
        risk = assess_risk(probs, label, clause)

        report.append({
            "clause": clause,
            "start": start,
            "end": end,
            "category": label,
            "risk": risk["level"],
            "risk_reasons": risk["reasons"],
            "confidence": float(probs[pred_idx]),
            "needs_review": bool(probs[pred_idx] < threshold),
            "alternatives": top_alternatives(probs),
            # Key words are only worth computing for recognised clause types
            "keywords": get_important_words(clause) if with_keywords and label != OTHER_LABEL else [],
        })

    return report


def explain_clause(clause, top_k=5):
    """Key words for one clause, for the detail pane of the app."""
    return get_important_words(clause, top_k=top_k)
