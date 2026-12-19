import pandas as pd

RAW_PATH = "data/raw/Tweets.csv"
OUTPUT_PATH = "data/processed/twitter_airline.csv"

df = pd.read_csv(RAW_PATH)

# Keep only what we need
df = df[["tweet_id", "text", "airline_sentiment", "tweet_created"]].copy()

# Drop duplicate tweet texts (keep first occurrence)
before = len(df)
df = df.drop_duplicates(subset=["text"])
after = len(df)
print(f"Dropped {before - after} duplicate texts")

# Rename to our common schema
df = df.rename(columns={
    "tweet_id": "review_id",
    "airline_sentiment": "sentiment",
    "tweet_created": "created_at",
})

# Add source + language columns
df["source_dataset"] = "twitter_airline"
df["language"] = "en"

# Reorder columns to match common schema
df = df[["review_id", "text", "sentiment", "source_dataset", "language", "created_at"]]

df.to_csv(OUTPUT_PATH, index=False)
print(f"Saved {len(df)} rows to {OUTPUT_PATH}")
print(df["sentiment"].value_counts())