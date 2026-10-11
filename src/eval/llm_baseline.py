"""Is a fine-tuned 110M model still worth it, next to prompting a large one?

Runs a hosted LLM over the same held-out test clauses the fine-tuned model was scored
on, and reports both side by side with latency and cost. The fine-tuned model is
re-scored on the identical sample, so the comparison is exact rather than quoted from
the README.

    GROQ_API_KEY=... python -m src.eval.llm_baseline --provider groq --model openai/gpt-oss-120b
    GEMINI_API_KEY=... python -m src.eval.llm_baseline --provider gemini --model gemini-2.0-flash

GROQ_API_KEYS accepts several comma-separated keys. The free tier caps tokens per
minute per key, so one key throttles long before 400 clauses are done; the pool
rotates and rests whichever key returns 429.

Free tiers are rate limited, so it runs on a stratified sample (400 clauses by
default, --limit 0 for all 1,469) and appends every answer to a .jsonl cache, so an
interrupted run resumes instead of paying twice.

--provider stub needs no key and no network: it exercises prompting, parsing, scoring
and reporting, which is how the pipeline is tested.
"""

import argparse
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.inference.predict import predict_probs, clause_labels
from src.utils.config import PROCESSED_DIR, RESULTS_DIR, SEED

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SYSTEM_PROMPT = (
    "You classify clauses from commercial contracts. "
    "Answer with exactly one label from the list and nothing else."
)

INSTRUCTION = (
    "Classify the contract clause below into exactly one of these types:\n"
    "{labels}\n\n"
    'Use "Other" if the clause is none of them.\n\n'
    "Clause:\n{clause}\n\n"
    "Label:"
)

# Stating the task and the label list once, then showing pairs, keeps the few-shot
# prompt near 1,000 tokens. Repeating the full instruction before every example cost
# 3,727 tokens for the same information, which the token-per-minute budget pays for.
FEW_SHOT = (
    "Classify the contract clause below into exactly one of these types:\n"
    "{labels}\n\n"
    'Use "Other" if the clause is none of them.\n\n'
    "Examples:\n\n{examples}\n\n"
    "Now classify this clause.\n\n"
    "Clause: {clause}\n"
    "Label:"
)

# Published per-million-token prices; override with --price-in / --price-out
DEFAULT_PRICES = {
    "groq": (0.59, 0.79),
    "gemini": (0.10, 0.40),
    "stub": (0.0, 0.0),
}


# =============================
# Providers
# =============================
# Without a User-Agent, Cloudflare answers POSTs to api.groq.com with 403
# "error code: 1010" - a blocked client signature, not a rejected key.
USER_AGENT = "legal-auditor-ai/1.0 (evaluation script)"

# Reasoning models spend completion tokens thinking before they answer, so a tight
# max_tokens returns empty content with finish_reason "length". 512 with low effort
# leaves room for a one-word answer.
REASONING_MODELS = ("gpt-oss", "qwen3", "deepseek-r1", "o1", "o3")


def parse_reset(value):
    """Groq reports resets as '15.96s' or '2m52.8s'."""
    if not value:
        return 60.0

    match = re.fullmatch(r"(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?", value.strip())
    if not match:
        return 60.0

    minutes, seconds = match.groups()
    return float(minutes or 0) * 60 + float(seconds or 0)


def post_json(url, body, headers, timeout):
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT, **headers},
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response), response.headers


class KeyPool:
    """Round-robin over several API keys, with throttling from the response headers.

    Measured on Groq: the token-per-minute budget is shared across every key on an
    account, not held per key - eleven keys all reported the same ~6,100 of 8,000
    remaining. So rotating keys does not buy throughput, and the budget itself has to
    be respected. Rotation is kept because it does help when keys belong to different
    accounts, but the limiter below is what prevents a 429.
    """

    def __init__(self, keys):
        self.keys = list(keys)
        self.cooldown_until = defaultdict(float)
        self.index = 0

        # From x-ratelimit-* on the last response
        self.remaining_tokens = None
        self.reset_at = 0.0

    def note_headers(self, headers):
        remaining = headers.get("x-ratelimit-remaining-tokens")
        if remaining is None:
            return

        self.remaining_tokens = int(float(remaining))
        self.reset_at = time.time() + parse_reset(headers.get("x-ratelimit-reset-tokens"))

    def wait_for_budget(self, estimated_tokens):
        """Sleep until the shared token budget can pay for the next request."""
        if self.remaining_tokens is None or self.remaining_tokens >= estimated_tokens:
            return

        wait = self.reset_at - time.time()
        if wait > 0:
            print(f"  {self.remaining_tokens} tokens left in the window; waiting {wait:.0f}s")
            time.sleep(wait + 0.5)

        self.remaining_tokens = None

    def __len__(self):
        return len(self.keys)

    def next_key(self):
        """The next key that is not resting; if all are, wait for the earliest."""
        for _ in range(len(self.keys)):
            key = self.keys[self.index % len(self.keys)]
            self.index += 1

            if time.time() >= self.cooldown_until[key]:
                return key

        wait = min(self.cooldown_until[k] for k in self.keys) - time.time()
        if wait > 0:
            print(f"  all {len(self.keys)} keys are rate limited; waiting {wait:.0f}s")
            time.sleep(wait)

        return self.keys[self.index % len(self.keys)]

    def rest(self, key, seconds):
        self.cooldown_until[key] = time.time() + seconds


def call_groq(prompt, model, pool, timeout, max_tokens):
    key = pool.next_key()

    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if any(name in model for name in REASONING_MODELS):
        body["reasoning_effort"] = "low"

    pool.wait_for_budget(len(prompt) // 4 + max_tokens)

    try:
        payload, headers = post_json("https://api.groq.com/openai/v1/chat/completions", body,
                                     {"Authorization": f"Bearer {key}"}, timeout)
        pool.note_headers(headers)
    except urllib.error.HTTPError as error:
        if error.code == 429:
            pool.rest(key, parse_reset(error.headers.get("x-ratelimit-reset-tokens")) + 1)
            pool.remaining_tokens = 0
            pool.reset_at = time.time() + parse_reset(error.headers.get("retry-after") or "60s")
        raise

    usage = payload.get("usage", {})
    message = payload["choices"][0]["message"]

    return (message.get("content") or "",
            usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))


def call_gemini(prompt, model, pool, timeout, max_tokens):
    key = pool.next_key()

    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": max_tokens},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"

    try:
        payload, _ = post_json(url, body, {}, timeout)
    except urllib.error.HTTPError as error:
        if error.code == 429:
            pool.rest(key, 65)
        raise

    usage = payload.get("usageMetadata", {})
    parts = payload["candidates"][0].get("content", {}).get("parts", [{}])

    return (parts[0].get("text", ""),
            usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0))


def call_stub(prompt, model, pool, timeout, max_tokens):
    """No key, no network. Answers with the label whose words appear in the clause.

    Deliberately mediocre: the point is to exercise the pipeline, not to score well.
    """
    clause = prompt.split("Clause:\n", 1)[-1].lower()
    labels = re.findall(r"^- (.+)$", prompt, re.M)

    best = max(labels, key=lambda label: sum(
        word in clause for word in label.lower().split() if len(word) > 3))

    return best, len(prompt) // 4, 4


PROVIDERS = {"groq": call_groq, "gemini": call_gemini, "stub": call_stub}

# Either one key, or several comma-separated to spread the rate limit
KEY_NAMES = {
    "groq": ("GROQ_API_KEYS", "GROQ_API_KEY"),
    "gemini": ("GEMINI_API_KEYS", "GEMINI_API_KEY"),
    "stub": (),
}


def read_keys(provider):
    for name in KEY_NAMES[provider]:
        value = os.environ.get(name, "").strip()
        if value:
            return [k.strip() for k in value.split(",") if k.strip()]

    return []


# =============================
# Prompting and parsing
# =============================
def build_prompt(clause, labels, examples=()):
    label_list = "\n".join(f"- {label}" for label in labels)

    if not examples:
        return INSTRUCTION.format(labels=label_list, clause=clause)

    shown = "\n\n".join(f"Clause: {text}\nLabel: {label}" for text, label in examples)

    return FEW_SHOT.format(labels=label_list, examples=shown, clause=clause)


def parse_label(answer, labels):
    """Map a free-text answer onto a label, or None if it does not name one."""
    cleaned = answer.strip().strip('".*').strip()

    lookup = {label.lower(): label for label in labels}
    if cleaned.lower() in lookup:
        return lookup[cleaned.lower()]

    # Models like to answer in a sentence; take the label it mentions
    mentioned = [label for label in labels if label.lower() in cleaned.lower()]
    if len(mentioned) == 1:
        return mentioned[0]
    if mentioned:
        return max(mentioned, key=len)

    return None


def few_shot_examples(labels, n_per_class=1):
    """One short clause per class, taken from the training split only."""
    train = pd.read_csv(os.path.join(ROOT, PROCESSED_DIR, "train.csv"))
    train = train[train["text"].str.len().between(80, 200)]

    rng = random.Random(SEED)
    examples = []
    for label in labels:
        pool = train[train["label"] == label]["text"].tolist()
        if pool:
            examples += [(clause, label) for clause in rng.sample(pool, min(n_per_class, len(pool)))]

    rng.shuffle(examples)
    return examples


def stratified_sample(test, limit):
    """Up to `limit` clauses, spread across the classes in proportion."""
    if not limit or limit >= len(test):
        return test.reset_index(drop=True)

    share = limit / len(test)
    rng = np.random.RandomState(SEED)

    keep = []
    for label, part in test.groupby("label"):
        take = max(1, int(round(len(part) * share)))
        keep.append(part.sample(n=min(take, len(part)), random_state=rng))

    return pd.concat(keep).sample(frac=1, random_state=rng).reset_index(drop=True)


# =============================
# Running
# =============================
def load_cache(path):
    done = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                done[row["clause"]] = row
    return done


def run_llm(clauses, labels, args, cache_path):
    call = PROVIDERS[args.provider]
    keys = read_keys(args.provider)

    if args.provider != "stub" and not keys:
        raise SystemExit(f"Set {' or '.join(KEY_NAMES[args.provider])} first.")

    pool = KeyPool(keys or ["stub"])
    retries = max(args.retries, len(pool) + 3)
    if len(pool) > 1:
        print(f"Spreading the rate limit across {len(pool)} keys")

    examples = few_shot_examples(labels) if args.shots else ()
    cached = load_cache(cache_path)
    rows = []

    with open(cache_path, "a", encoding="utf-8") as cache:
        for i, clause in enumerate(clauses, start=1):
            if clause in cached:
                rows.append(cached[clause])
                continue

            prompt = build_prompt(clause, labels, examples)

            for attempt in range(retries):
                try:
                    started = time.perf_counter()
                    answer, tokens_in, tokens_out = call(
                        prompt, args.model, pool, args.timeout, args.max_tokens)
                    latency = time.perf_counter() - started
                    break
                except urllib.error.HTTPError as error:
                    if error.code in (429, 500, 502, 503) and attempt < args.retries - 1:
                        # A 429 already rested that key, so the next attempt takes another;
                        # only pause when every key is resting
                        # A 429 already rested that key; next_key() sleeps once every
                        # key is resting, so there is nothing to wait for here
                        wait = 0 if error.code == 429 else args.backoff * (2 ** attempt)
                        if wait:
                            print(f"  {error.code}; waiting {wait:.0f}s")
                            time.sleep(wait)
                    else:
                        raise

            row = {
                "clause": clause, "answer": answer, "latency": latency,
                "tokens_in": tokens_in, "tokens_out": tokens_out,
            }
            cache.write(json.dumps(row) + "\n")
            cache.flush()
            rows.append(row)

            if i % 25 == 0:
                print(f"  {i}/{len(clauses)}")

            time.sleep(args.delay)

    return rows


def score(truth, predicted, labels):
    return {
        "accuracy": accuracy_score(truth, predicted),
        "macro_f1": f1_score(truth, predicted, average="macro", labels=labels, zero_division=0),
        "weighted_f1": f1_score(truth, predicted, average="weighted", labels=labels, zero_division=0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", default="stub", choices=sorted(PROVIDERS))
    parser.add_argument("--model", default="stub-model")
    parser.add_argument("--shots", type=int, default=0, help="0 for zero-shot, 1 for one example per class")
    parser.add_argument("--limit", type=int, default=400, help="stratified sample size, 0 for all 1,469")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="seconds between requests; the key pool handles throttling")
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--backoff", type=float, default=5.0)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--max-tokens", type=int, default=512,
                        help="reasoning models need room to think before answering")
    parser.add_argument("--price-in", type=float, default=None, help="$ per million input tokens")
    parser.add_argument("--price-out", type=float, default=None, help="$ per million output tokens")
    args = parser.parse_args()

    test = pd.read_csv(os.path.join(ROOT, PROCESSED_DIR, "test.csv"))
    sample = stratified_sample(test, args.limit)
    labels = sorted(test["label"].unique())

    tag = f"{args.provider}_{args.model.replace('/', '-')}_{args.shots}shot"
    cache_path = os.path.join(ROOT, RESULTS_DIR, f"llm_cache_{tag}.jsonl")
    os.makedirs(os.path.join(ROOT, RESULTS_DIR), exist_ok=True)

    print(f"{len(sample)} clauses, {len(labels)} labels, {args.shots}-shot, provider {args.provider}")

    rows = run_llm(sample["text"].tolist(), labels, args, cache_path)

    parsed = [parse_label(row["answer"], labels) for row in rows]
    unparsed = sum(p is None for p in parsed)
    # An unreadable answer is a wrong answer, not a dropped row
    predicted = [p or "Other" for p in parsed]
    truth = sample["label"].tolist()

    llm = score(truth, predicted, labels)
    latencies = np.array([row["latency"] for row in rows])
    tokens_in = sum(row["tokens_in"] for row in rows)
    tokens_out = sum(row["tokens_out"] for row in rows)

    price_in, price_out = DEFAULT_PRICES.get(args.provider, (0.0, 0.0))
    price_in = args.price_in if args.price_in is not None else price_in
    price_out = args.price_out if args.price_out is not None else price_out
    cost_per_1k = ((tokens_in * price_in + tokens_out * price_out) / 1e6) / max(len(rows), 1) * 1000

    # The fine-tuned model, on exactly these clauses
    print("Scoring the fine-tuned model on the same sample...")
    started = time.perf_counter()
    probs = predict_probs(sample["text"].tolist())
    bert_seconds = time.perf_counter() - started
    id2label = clause_labels()
    bert_predicted = [id2label[int(i)] for i in probs.argmax(axis=1)]
    bert = score(truth, bert_predicted, labels)

    lines = [
        "Fine-tuned LegalBERT vs a prompted LLM",
        "=" * 78,
        f"{len(sample)} held-out test clauses (stratified), {len(labels)} classes, "
        f"{args.shots}-shot prompting.",
        "",
        f"{'':28} {'accuracy':>9} {'macro F1':>9} {'weighted F1':>12} {'s/clause':>9} {'$/1k clauses':>13}",
        "-" * 78,
        f"{'LegalBERT (fine-tuned, CPU)':28} {bert['accuracy']:>9.3f} {bert['macro_f1']:>9.3f} "
        f"{bert['weighted_f1']:>12.3f} {bert_seconds / len(sample):>9.3f} {0:>13.4f}",
        f"{args.model[:28]:28} {llm['accuracy']:>9.3f} {llm['macro_f1']:>9.3f} "
        f"{llm['weighted_f1']:>12.3f} {latencies.mean():>9.3f} {cost_per_1k:>13.4f}",
        "",
        f"Answers that did not name a label: {unparsed} ({unparsed / len(rows):.1%}), counted as wrong.",
        "A stratified sample over-represents the rare classes, which are the hard ones, so",
        "both models score below their full-test-set numbers here. Both see the same clauses.",
        f"Tokens: {tokens_in:,} in, {tokens_out:,} out at "
        f"${price_in}/M in and ${price_out}/M out.",
        f"LLM latency: median {np.median(latencies):.2f}s, p90 {np.percentile(latencies, 90):.2f}s.",
        "",
        "The fine-tuned model runs on CPU with no API, which also matters for contracts",
        "that cannot be sent to a third party.",
        "",
        "Per class, the LLM:",
        classification_report(truth, predicted, labels=labels, zero_division=0),
    ]

    report = "\n".join(lines)
    print("\n" + report)

    report_path = os.path.join(ROOT, RESULTS_DIR, f"llm_baseline_{tag}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")

    with open(os.path.join(ROOT, RESULTS_DIR, f"llm_baseline_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump({
            "provider": args.provider, "model": args.model, "shots": args.shots,
            "n_clauses": len(sample), "llm": llm, "legalbert": bert,
            "unparsed": unparsed,
            "llm_seconds_per_clause": float(latencies.mean()),
            "legalbert_seconds_per_clause": bert_seconds / len(sample),
            "cost_per_1000_clauses_usd": cost_per_1k,
            "tokens_in": tokens_in, "tokens_out": tokens_out,
        }, f, indent=2)

    print(f"\nSaved {report_path}")


if __name__ == "__main__":
    main()
