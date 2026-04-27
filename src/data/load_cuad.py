import json
from tqdm import tqdm
from src.utils.config import RAW_DATA_PATH

def load_cuad():
    with open(RAW_DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def extract_clauses(data):
    samples = []

    for item in tqdm(data["data"]):
        paragraphs = item["paragraphs"]

        for para in paragraphs:
            context = para["context"]

            for qa in para["qas"]:
                label = qa["question"]

                if qa["answers"]:
                    for ans in qa["answers"]:
                        clause = ans["text"]

                        samples.append({
                            "text": clause,
                            "label": label
                        })

    return samples