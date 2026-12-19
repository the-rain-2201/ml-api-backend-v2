# Dataset Documentation

## Sources

### 1. Twitter US Airline Sentiment
- **Source:** Kaggle (`crowdflower/twitter-airline-sentiment`), originally from CrowdFlower/Figure Eight
- **License:** CC-BY-NC-SA-4.0 (non-commercial, share-alike)
- **Size used:** 14,427 rows (after removing 213 duplicate texts from 14,640 original)
- **Labels:** Genuinely human-annotated 3-class sentiment (positive/negative/neutral) — no derivation needed
- **Class distribution:** negative 62.7%, neutral 21.2%, positive 16.1%

### 2. Amazon Fine Food Reviews
- **Source:** Kaggle (`snap/amazon-fine-food-reviews`), originally from Stanford SNAP
- **License:** CC0-1.0 (public domain)
- **Size used:** 35,998 rows, stratified sample from 393,579 rows (after removing 174,875 duplicate texts from 568,454 original)
- **Labels:** **Derived from star rating**, not human sentiment annotation. Mapping used:
  - 1-2 stars → Negative
  - 3 stars → Neutral
  - 4-5 stars → Positive
  - This is a documented assumption, not ground truth — a 3-star review is not necessarily emotionally "neutral," and this introduces some label noise.

## Combined Dataset
- **Total:** 50,425 rows (35,998 Amazon + 14,427 Twitter), shuffled
- **Overall sentiment distribution:** positive 60.2%, negative 28.4%, neutral 11.5%
- **Common schema:** `review_id, text, sentiment, source_dataset, language, created_at`

## Known Limitations
1. **Mixed domains:** Twitter data is airline complaints/praise (short, informal); Amazon data is food product reviews (longer, more structured). A model trained on this combination may not generalize perfectly to either domain alone.
2. **Label noise in Amazon subset:** star-rating-derived sentiment is an approximation, not verified human judgment.
3. **Class imbalance:** Neutral remains the minority class (11.5%) even after combining — will be addressed at training time (e.g., `class_weight='balanced'`), not by further oversampling at this stage.
4. **Non-commercial restriction:** The Twitter dataset's license (NC) means this project, as a whole, should not be used for commercial purposes.

## Train/Val/Test Split
- 64% / 16% / 20%, stratified by sentiment, `random_state=42`
- Test set is untouched until final model evaluation (Phase 4)