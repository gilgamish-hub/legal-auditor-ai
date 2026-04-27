from src.data.load_cuad import load_cuad, extract_clauses
from src.data.preprocess import preprocess, balance_dataset, save_dataset


def main():
    print("Loading CUAD dataset...")
    data = load_cuad()

    print("Extracting clauses...")
    samples = extract_clauses(data)

    print(f"Total samples: {len(samples)}")

    print("Preprocessing...")
    df = preprocess(samples)

    print(f"After preprocessing: {len(df)}")

    print("Balancing dataset...")
    df = balance_dataset(df)

    print(f"Final dataset size: {len(df)}")
    print(df["label"].value_counts())

    print("Saving dataset...")
    save_dataset(df)


if __name__ == "__main__":
    main()