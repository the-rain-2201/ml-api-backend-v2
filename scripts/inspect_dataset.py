import pandas as pd

df = pd.read_csv("data/raw/Tweets.csv")

print("=== Shape ===")
print(df.shape)

print("\n=== Columns ===")
print(df.columns.tolist())

print("\n=== First 3 rows (text + sentiment only) ===")
print(df[["text", "airline_sentiment"]].head(3))

print("\n=== Missing values per column ===")
print(df.isnull().sum())

print("\n=== Duplicate rows (full) ===")
print(df.duplicated().sum())

print("\n=== Duplicate tweet texts ===")
print(df["text"].duplicated().sum())

print("\n=== Sentiment class distribution ===")
print(df["airline_sentiment"].value_counts())

print("\n=== Sentiment class distribution (%) ===")
print(df["airline_sentiment"].value_counts(normalize=True) * 100)