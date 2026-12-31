import joblib
import pandas as pd
import numpy as np

pipeline = joblib.load("app/ml/artifacts/sentiment_pipeline_v1.joblib")
val = pd.read_csv("data/processed/val.csv").dropna(subset=["text"])

probs = pipeline.predict_proba(val["text"])
preds = pipeline.classes_[np.argmax(probs, axis=1)]
confidences = np.max(probs, axis=1)

val = val.copy()
val["predicted"] = preds
val["confidence"] = confidences
val["correct"] = val["predicted"] == val["sentiment"]

# Bucket predictions by confidence level, check actual accuracy in each bucket
bins = [0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
val["confidence_bucket"] = pd.cut(val["confidence"], bins=bins)

print("=== Calibration check: does stated confidence match actual accuracy? ===")
summary = val.groupby("confidence_bucket", observed=True).agg(
    count=("correct", "size"),
    actual_accuracy=("correct", "mean"),
).reset_index()
print(summary.to_string(index=False))