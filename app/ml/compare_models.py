import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

train = pd.read_csv("data/processed/train.csv").dropna(subset=["text"])
val = pd.read_csv("data/processed/val.csv").dropna(subset=["text"])

configs = [
    {"name": "baseline (C=1.0, max_features=20000)", "C": 1.0, "max_features": 20000},
    {"name": "more regularization (C=0.5)", "C": 0.5, "max_features": 20000},
    {"name": "less regularization (C=5.0)", "C": 5.0, "max_features": 20000},
    {"name": "bigger vocab (max_features=40000)", "C": 1.0, "max_features": 40000},
]

results = []
for cfg in configs:
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=cfg["max_features"],
            ngram_range=(1, 2),
            min_df=2,
            stop_words="english",
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=cfg["C"],
            random_state=42,
        )),
    ])
    pipeline.fit(train["text"], train["sentiment"])
    preds = pipeline.predict(val["text"])
    report = classification_report(val["sentiment"], preds, output_dict=True)

    results.append({
        "config": cfg["name"],
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
        "neutral_f1": round(report["neutral"]["f1-score"], 4),
        "accuracy": round(report["accuracy"], 4),
    })
    print(f"Done: {cfg['name']}")

print("\n=== Comparison ===")
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))