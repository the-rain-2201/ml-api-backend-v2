import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/processed/combined_reviews.csv")

# First split: 80% train+val, 20% test (test set is locked away until final evaluation)
train_val, test = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["sentiment"],  # keep sentiment proportions same in each split
)

# Second split: from the 80%, carve out validation (80% train / 20% val of that 80% => 64/16 overall)
train, val = train_test_split(
    train_val,
    test_size=0.20,
    random_state=42,
    stratify=train_val["sentiment"],
)

print(f"Train: {len(train)} rows ({len(train)/len(df)*100:.1f}%)")
print(f"Val:   {len(val)} rows ({len(val)/len(df)*100:.1f}%)")
print(f"Test:  {len(test)} rows ({len(test)/len(df)*100:.1f}%)")

print("\nTrain sentiment distribution:")
print(train["sentiment"].value_counts(normalize=True).round(3))
print("\nVal sentiment distribution:")
print(val["sentiment"].value_counts(normalize=True).round(3))
print("\nTest sentiment distribution:")
print(test["sentiment"].value_counts(normalize=True).round(3))

train.to_csv("data/processed/train.csv", index=False)
val.to_csv("data/processed/val.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)
print("\nSaved train.csv, val.csv, test.csv to data/processed/")