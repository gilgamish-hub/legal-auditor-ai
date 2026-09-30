import json
import re
from tqdm import tqdm
from src.utils.config import RAW_DATA_PATH

# Every CUAD question names its category in quotes:
# 'Highlight the parts (if any) of this contract related to "Governing Law" that ...'
CATEGORY_PATTERN = re.compile(r'related to "([^"]+)"')


def load_cuad():
    with open(RAW_DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def extract_clauses(data):
    """One row per annotated span: which contract, which CUAD category, where in the text."""
    samples = []

    for item in tqdm(data["data"]):
        contract = item["title"]

        for para in item["paragraphs"]:
            for qa in para["qas"]:
                category = CATEGORY_PATTERN.search(qa["question"]).group(1)

                for ans in qa["answers"]:
                    samples.append({
                        "contract": contract,
                        "category": category,
                        "text": ans["text"],
                        "start": ans["answer_start"],
                        "end": ans["answer_start"] + len(ans["text"]),
                    })

    return samples


def get_contract_texts(data):
    # In CUAD each contract is a single paragraph holding the full text
    return {item["title"]: item["paragraphs"][0]["context"] for item in data["data"]}
