import json
from datetime import datetime, timezone

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import joblib

MODEL_VERSION = "v1"
ARTIFACT_DIR = "app/ml/artifacts"


def load_data():
    train = pd.read_csv("data/processed/train.csv")
    val = pd.read_csv("data/processed/val.csv")
    return train, val


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=40000,     # cap vocabulary size (memory + speed)
            ngram_range=(1, 2),     # unigrams + bigrams (e.g. "not good" as one feature)
            min_df=2,               # ignore words appearing in fewer than 2 documents
            stop_words="english",
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",  # compensate for class imbalance
            random_state=42,
        )),
    ])


def main():
    train, val = load_data()

    # Drop any rows with missing text (safety net)
    train = train.dropna(subset=["text"])
    val = val.dropna(subset=["text"])

    pipeline = build_pipeline()

    print("Training model...")
    pipeline.fit(train["text"], train["sentiment"])

    print("\nEvaluating on validation set...")
    preds = pipeline.predict(val["text"])

    report = classification_report(val["sentiment"], preds, output_dict=True)
    report_text = classification_report(val["sentiment"], preds)
    print(report_text)

    print("\nConfusion matrix:")
    labels = sorted(val["sentiment"].unique())
    cm = confusion_matrix(val["sentiment"], preds, labels=labels)
    print(f"Labels order: {labels}")
    print(cm)

    # Save the trained pipeline
    model_path = f"{ARTIFACT_DIR}/sentiment_pipeline_{MODEL_VERSION}.joblib"
    joblib.dump(pipeline, model_path)
    print(f"\nModel saved to {model_path}")

    # Save metadata alongside the model (never invent numbers — these come from the run above)
    metadata = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "train_rows": len(train),
        "val_rows": len(val),
        "val_macro_f1": report["macro avg"]["f1-score"],
        "val_weighted_f1": report["weighted avg"]["f1-score"],
        "val_accuracy": report["accuracy"],
        "per_class": {
            label: report[label] for label in labels
        },
    }
    with open(f"{ARTIFACT_DIR}/metadata_{MODEL_VERSION}.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {ARTIFACT_DIR}/metadata_{MODEL_VERSION}.json")


if __name__ == "__main__":
    main()