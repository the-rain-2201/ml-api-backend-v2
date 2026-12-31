# Model Evaluation Report — Sentiment Classifier v1

## Model
- **Type:** TF-IDF (unigrams + bigrams, max_features=40000) + Logistic Regression (class_weight=balanced)
- **Training data:** 36,290 rows
- **Validation data:** 9,073 rows
- **Dataset composition:** 42,277 Amazon Fine Food Reviews + 14,427 Twitter US Airline Sentiment (56,704 total)

## Validation Metrics (Final Model)
| Metric | Value |
|---|---|
| Accuracy | 0.75 |
| Macro F1 | 0.71 |
| Weighted F1 | 0.76 |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.75 | 0.75 | 0.75 |
| Neutral | 0.51 | 0.60 | 0.55 |
| Positive | 0.88 | 0.82 | 0.85 |

## Experiment: Does More Neutral Data Help?

**Initial model** (Amazon Neutral sample = 2,721 rows, stratified by original rating distribution):
- Accuracy 80%, Macro F1 0.70, **Neutral F1 only 0.44**

**Hypothesis tested:** Hyperparameter tuning (4 configs: varying `C` and `max_features`) did not meaningfully improve Neutral F1 (stayed at 0.42-0.45). Initial conclusion was that the weakness was purely a label-quality issue (3-star reviews are inherently ambiguous), not fixable by more data.

**Follow-up experiment:** Increased Amazon Neutral sample from 2,721 to 9,000 rows (Positive and Negative kept constant), to isolate the effect of sample size alone.

**Result:** Neutral F1 improved from 0.44 to **0.55** — a meaningful gain. **This corrects the earlier conclusion**: sample size for the minority class mattered more than initially assumed, even though the labels themselves (derived from 3-star ratings) remain imperfect. Overall accuracy dropped from 80% to 75%, because the dataset is now more class-balanced (harder task), but Macro F1 — which weighs all three classes equally — improved, indicating better overall balance across classes.

**Takeaway:** Both label quality and label quantity contribute to the Neutral class's weaker performance; this experiment separated the two factors and quantified the quantity effect.

## Confidence Calibration
Checked whether `predict_proba()` output matches real-world accuracy across confidence buckets (on validation data):

| Confidence Range | Actual Accuracy |
|---|---|
| 0.0-0.5 | 44.1% |
| 0.5-0.6 | 58.0% |
| 0.6-0.7 | 72.2% |
| 0.7-0.8 | 84.7% |
| 0.8-0.9 | 93.4% |
| 0.9-1.0 | 97.7% |

**Finding:** The model is mildly **underconfident** (not overconfident) in the 0.6-0.9 range — actual accuracy exceeds the stated confidence. This is a safer direction of miscalibration than overconfidence. No additional calibration method (e.g., Platt scaling) was applied.

**Low-confidence policy:** Predictions with confidence < 0.6 are flagged as `low_confidence: true` in the API response, since validation accuracy in that range is only 44-58%.

## Known Limitations
1. Neutral class remains the weakest (F1 0.55 vs 0.75/0.85 for Negative/Positive), due to a combination of label noise (ratings-derived labels) and inherent ambiguity in 3-star reviews
2. Domain mismatch: tweets (short, informal) vs. food reviews (longer, structured)
3. Twitter dataset license (CC-BY-NC-SA-4.0) restricts this project to non-commercial use
4. Model has not yet been evaluated on the held-out test set (reserved for final evaluation, not model selection)