import json
import joblib

MODEL_PATH = "app/ml/artifacts/sentiment_pipeline_v1.joblib"
METADATA_PATH = "app/ml/artifacts/metadata_v1.json"
LOW_CONFIDENCE_THRESHOLD = 0.6


class ModelService:
    def __init__(self):
        self.pipeline = None
        self.model_version = None

    def load(self):
        self.pipeline = joblib.load(MODEL_PATH)
        with open(METADATA_PATH) as f:
            metadata = json.load(f)
        self.model_version = metadata["model_version"]

    def is_ready(self) -> bool:
        return self.pipeline is not None

    def predict(self, text: str) -> dict:
        if not self.is_ready():
            raise RuntimeError("Model is not loaded yet")

        probs = self.pipeline.predict_proba([text])[0]
        classes = self.pipeline.classes_
        best_idx = probs.argmax()

        sentiment = classes[best_idx]
        confidence = float(probs[best_idx])

        return {
            "sentiment": sentiment,
            "confidence": round(confidence, 4),
            "model_version": self.model_version,
            "low_confidence": confidence < LOW_CONFIDENCE_THRESHOLD,
        }


# Single shared instance for the whole app
model_service = ModelService()