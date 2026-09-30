import pandas as pd
from src.data.load_cuad import load_cuad, extract_clauses, get_contract_texts
from src.data.preprocess import preprocess, sample_other, split_by_contract, save_dataset


def main():
    print("Loading CUAD dataset...")
    data = load_cuad()

    print("Extracting annotated clauses...")
    samples = extract_clauses(data)
    print(f"Total annotated spans: {len(samples)}")

    print("Preprocessing...")
    clauses = preprocess(samples)
    print(f"Labelled clauses: {len(clauses)}")

    print("Sampling unannotated text as 'Other'...")
    other = sample_other(samples, get_contract_texts(data))
    print(f"'Other' clauses: {len(other)}")

    df = pd.concat([clauses, other], ignore_index=True)

    print("Splitting by contract...")
    train, val, test = split_by_contract(df)

    summary = pd.DataFrame({
        "train": train["label"].value_counts(),
        "val": val["label"].value_counts(),
        "test": test["label"].value_counts(),
    }).fillna(0).astype(int)
    print(summary.sort_values("train", ascending=False))
    print(f"Contracts: train {train['contract'].nunique()}, val {val['contract'].nunique()}, test {test['contract'].nunique()}")

    print("Saving dataset...")
    save_dataset(train, val, test)


if __name__ == "__main__":
    main()
