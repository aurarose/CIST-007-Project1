# CIST-007 Project 1: Fraud Detection (Kaggle Playground S6E11)

My attempt at the Kaggle competition [Playground Series - Season 6, Episode 11](https://www.kaggle.com/competitions/playground-series-s6e11/), done as Project 1 for **CIST-007: Intro to Machine Learning** at West Valley College.

The task is to predict, for each transaction in the test set, the probability that it is fraudulent (`is_fraud`).

## Result

| Submission | Private score | Public score |
|---|---|---|
| `predictions.csv` (submitted after the deadline) | **0.89171** | **0.90160** |

## Repository contents

| File | Description |
|---|---|
| [project1.ipynb](project1.ipynb) | The full notebook: EDA, feature engineering, model comparisons, tuning, and the final predictions |
| [predictions.csv](predictions.csv) | The submission file (`id`, predicted fraud probability) for the 299,984 test rows |

## Data

The dataset is synthetic tabular transaction data: about 700K training rows and 300K test rows. Features include:

- **Numeric:** amount, hours since last transaction, 24h transaction count, distance from home, card age, customer age, account balance, CVV retries, velocity score, and more
- **Categorical:** merchant category, card type, auth method, channel, device type
- **Boolean (mostly missing):** new merchant, VPN use, IP country mismatch, billing/shipping mismatch, AI-generated scam attempt

Fraud is rare: only about **1.7%** of training rows are positive (11,689 of 699,960).

## Approach

1. **EDA and preprocessing.** There are no missing values in the core columns. I one-hot encoded the categorical columns (`drop_first=True`) and cast the sparse flag columns to booleans.
2. **Baseline.** I trained a quick Random Forest and tuned it with a grid search on a 1% sample, because a full grid search was too slow. Accuracy was about 98%, but fraud recall was only about 0.17, so accuracy was misleading here.
3. **Feature crosses.** I computed pairwise feature correlations on the training split only, to avoid leakage, and kept the 9 pairs with |r| > 0.2, such as `txn_count_last_24h × velocity_score` and `amount_usd × merchant_category_Travel`. Adding them as product features raised fraud recall from 0.17 to 0.52 and F1 from 0.27 to 0.68.
4. **Model comparison.** On the crossed features:

   | Model | Fraud precision | Fraud recall | Fraud F1 |
   |---|---|---|---|
   | Random Forest | 0.97 | 0.52 | 0.68 |
   | Logistic Regression | 0.94 | 0.57 | 0.71 |
   | KNN | 0.98 | 0.51 | 0.67 |
   | SVM (10% sample) | 0.73 | 0.09 | 0.16 |

   I kept going with Random Forest, though in hindsight logistic regression had the best recall and F1 here even untuned (see Reflections).
5. **Handling class imbalance.** Training on a 1:1 undersampled set gave high recall (about 0.86) but very low precision (about 0.14) on the real distribution. I then ran 5-fold stratified CV over fraud:non-fraud training ratios from 1:1 to 1:20, always evaluating on realistic imbalanced folds. Past a ratio of about **1:10**, F1 improved only slightly while recall kept falling, so I chose 1:10.
6. **Threshold tuning.** I plotted precision, recall, and F1 against the decision threshold. The F1-optimal threshold was 0.38 (F1 about 0.77). I leaned toward **0.3** (precision about 0.78, recall about 0.73) because a missed fraud is more costly than a false alarm.
7. **Submission.** I applied the same preprocessing and feature crosses to `test.csv` and submitted the model's predicted probabilities. Since the competition scores probabilities, the 0.3 threshold doesn't change the submitted values; it is only used for hard yes/no predictions.

## Running it

The notebook was written in Google Colab.

1. Download `train.csv` and `test.csv` from the [competition data page](https://www.kaggle.com/competitions/playground-series-s6e11/data).
2. Put them in the same directory as the notebook. The notebook reads `train.csv` and `test.csv` by relative path.
3. Install the dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
4. Run the cells in order. The ratio cross-validation cells train many forests on the full dataset and take a while.

## Reflections and next steps

- **Accuracy is the wrong metric for imbalanced data.** The first model was 98% accurate and still missed most fraud.
- **Feature engineering helped more than model choice.** The nine crossed features gave the biggest single improvement.
- **Resampling ratio and decision threshold are both precision/recall knobs.** Tuning them against a realistic validation set mattered more than tuning tree hyperparameters.
- **I dropped logistic regression too early.** Untuned, it beat the Random Forest on fraud recall (0.57 vs 0.52) and F1 (0.71 vs 0.68). Only the forest got undersampling, threshold tuning, and hyperparameter search, so the final comparison wasn't fair. The competition also scores submitted probabilities, which suits logistic regression: it gives every row a smooth probability, while a 100-tree forest outputs coarse steps of 0.01 with many ties at 0.0.
