import pandas as pd

df = pd.read_csv(
    "data/raw/Reviews.csv",
    usecols=["Id", "Score", "Text", "Time"],
)

print("=== Shape ===")
print(df.shape)

print("\n=== First 3 rows ===")
print(df[["Text", "Score"]].head(3))

print("\n=== Missing values ===")
print(df.isnull().sum())

print("\n=== Duplicate texts ===")
print(df["Text"].duplicated().sum())

print("\n=== Score (star rating) distribution ===")
print(df["Score"].value_counts().sort_index())

print("\n=== Score distribution (%) ===")
print((df["Score"].value_counts(normalize=True) * 100).sort_index())