import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from src.utils.config import PROCESSED_DATA_PATH


def load_data():
    df = pd.read_csv(PROCESSED_DATA_PATH)
    return df["text"], df["label"]


def train_baseline():
    print("Loading dataset...")
    texts, labels = load_data()

    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    print("Vectorizing text (TF-IDF)...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Training Logistic Regression...")
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train_vec, y_train)

    print("Evaluating model...")
    preds = model.predict(X_test_vec)

    print("\n🎯 Accuracy:", accuracy_score(y_test, preds))
    print("\n📊 Classification Report:\n")
    print(classification_report(y_test, preds))


if __name__ == "__main__":
    train_baseline()