# Amazon review sentiment

Can the text of a review distinguish a one- or two-star rating from a four- or five-star rating? This project uses TF-IDF and logistic regression to test that question on Amazon product reviews. It extends an exploratory Kaggle notebook into a reproducible classification experiment.

**The main trade-off** is visible in the negative reviews. A classifier that always predicts positive gets 91.37% accuracy and misses every negative review. The fitted model identifies 38 of the 72 negative reviews. It also flags 61 positive reviews incorrectly, so a flagged review still needs a human check.

## Results

Each review received one out-of-fold prediction from five stratified folds with seed 42. The tables pool those predictions. Both the vocabulary and the inverse document frequencies were fitted again using only the training portion of each fold.

| Method | Accuracy | Balanced accuracy | Macro F1 | Negative recall |
| --- | ---: | ---: | ---: | ---: |
| Majority class | 91.37% | 50.00% | 0.477 | 0.00% |
| TF-IDF + class-weighted logistic regression | 88.61% | 72.39% | 0.690 | 52.78% |

| Actual rating | Predicted negative | Predicted positive |
| --- | ---: | ---: |
| 1–2 stars | 38 | 34 |
| 4–5 stars | 61 | 701 |

Negative precision was 38.38%. Average precision for the negative class was 0.440, compared with its prevalence of 0.086. Fold-level macro F1 ranged from 0.647 to 0.748. The [full evaluation](reports/metrics.json) includes both confusion matrices and per-class metrics.

## Data and exclusions

The source file is `7817_1.csv` from the [Kaggle review dataset](https://www.kaggle.com/datasets/omarmohamedfathy/review). Use an authorized local copy of the same file. The repository contains aggregate results. No review excerpts, usernames, raw data or trained model are included.

| Processing step | Rows removed | Remaining |
| --- | ---: | ---: |
| Read the source | 0 | 1,597 |
| Exclude missing or invalid ratings | 420 | 1,177 |
| Exclude texts with no usable terms | 0 | 1,177 |
| Remove every row in a group with conflicting star ratings | 4 | 1,173 |
| Collapse repeated normalized texts to one document | 269 | 904 |
| Exclude three-star documents | 70 | 834 |

This leaves 72 negative and 762 positive documents. The program groups reviews before splitting so the same normalized text cannot occur in training and validation. Only the review body enters the model. The star rating supplies the label. Titles, recommendation flags, product metadata and reviewer information stay out of the features.

## Reproduce the run

Use Python 3.12 in a fresh virtual environment. The recorded run used NumPy 2.4.4 and scikit-learn 1.8.0. Put the source file under `data/`, then run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python sentiment.py data/7817_1.csv --report artifacts/metrics.json
```

The script also accepts a ZIP with `7817_1.csv` at its root. The optional export fits a final model on all 834 eligible documents after cross-validation. Keep the exported JSON local and review its vocabulary before sharing.

```bash
python sentiment.py data/review.zip --report artifacts/metrics.json --export artifacts/model.json
```

The export contains parallel arrays of vocabulary terms, IDF values and positive-class coefficients, plus the intercept and class order. Extract contiguous ASCII letters with `[A-Za-z]{2,}`, lowercase each match and count vocabulary terms. Multiply counts by the matching IDF values and divide the resulting vector by its Euclidean norm. The positive score is the sigmoid of the weighted sum plus the intercept. For text with no known terms, a demo should abstain because only the intercept contributes. Evaluation retains every held-out document and uses the model's default decision threshold.

## Limits

- The labels approximate sentiment through star ratings. Three-star and unrated reviews fall outside the task.
- The vocabulary includes only unigrams occurring in at least eight training documents. Word order, negation, sarcasm and mixed opinions can be lost. The model is intended for English text.
- Folds may share products, authors or similar wording across different reviews. The scores do not establish performance on a new product line or future reviews.
- Class weighting helps the minority class but changes the meaning of the scores. Treat them as model signals without assuming calibration. A useful next evaluation would group reviews by product and measure the precision of a fixed-size review queue.

**Omar Mohamed Fathy**
