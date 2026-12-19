import pandas as pd

twitter = pd.read_csv("data/processed/twitter_airline.csv")
amazon = pd.read_csv("data/processed/amazon_food.csv")

combined = pd.concat([twitter, amazon], ignore_index=True)

# Shuffle so Twitter and Amazon rows are mixed, not in two separate blocks
combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Combined shape: {combined.shape}")
print(f"\nBy source:")
print(combined["source_dataset"].value_counts())
print(f"\nOverall sentiment distribution:")
print(combined["sentiment"].value_counts())
print(f"\nOverall sentiment distribution (%):")
print((combined["sentiment"].value_counts(normalize=True) * 100).round(2))

combined.to_csv("data/processed/combined_reviews.csv", index=False)
print("\nSaved to data/processed/combined_reviews.csv")