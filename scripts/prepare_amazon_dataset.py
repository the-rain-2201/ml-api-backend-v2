import pandas as pd

RAW_PATH = "data/raw/Reviews.csv"
OUTPUT_PATH = "data/processed/amazon_food.csv"
SAMPLE_SIZE = 36000
RANDOM_STATE = 42  # fixed seed so the sample is reproducible


def score_to_sentiment(score: int) -> str:
    if score <= 2:
        return "negative"
    elif score == 3:
        return "neutral"
    else:
        return "positive"


df = pd.read_csv(RAW_PATH, usecols=["Id", "Score", "Text", "Time"])

# Drop duplicate review texts
before = len(df)
df = df.drop_duplicates(subset=["Text"])
after = len(df)
print(f"Dropped {before - after} duplicate texts, {after} rows remain")

# Map star rating -> sentiment (documented assumption, not ground truth)
df["sentiment"] = df["Score"].apply(score_to_sentiment)

# Targeted sample sizes per class — Positive/Negative kept same as before,
# Neutral increased to test whether more (noisy) data helps that specific class
TARGET_COUNTS = {
    "positive": 28058,
    "negative": 5219,
    "neutral": 9000,
}

pieces = []
for label, target_n in TARGET_COUNTS.items():
    group = df[df["sentiment"] == label]
    n = min(len(group), target_n)
    print(f"{label}: requested {target_n}, available {len(group)}, taking {n}")
    pieces.append(group.sample(n=n, random_state=RANDOM_STATE))

sample = pd.concat(pieces, ignore_index=False)

print(f"\nSampled {len(sample)} rows")
print(sample["sentiment"].value_counts())

# Convert to common schema
sample = sample.rename(columns={"Id": "review_id", "Text": "text", "Time": "created_at"})
sample["source_dataset"] = "amazon_fine_food"
sample["language"] = "en"

# created_at in this dataset is a Unix timestamp; convert to a readable date
sample["created_at"] = pd.to_datetime(sample["created_at"], unit="s").astype(str)

sample = sample[["review_id", "text", "sentiment", "source_dataset", "language", "created_at"]]

sample.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved to {OUTPUT_PATH}")