# Pune House Price Prediction (Regression)

Predict the price of a Pune flat from its features and compare a mean baseline, Linear Regression, Random Forest and Gradient Boosting.
Task 4 of the VirtualWorks Data Science internship.

## Dataset used
**`house_prices_pune.csv`** (provided by VirtualWorks): 3,200 synthetic flat sales across 16 Pune localities, with size, BHK, bathrooms, floor, building age, furnishing, parking, gated society, metro and IT-park distance. The target is `price_lakh`.
The data is synthetic: prices are generated for practice and are **not market data**. I did not use the California housing data.

## Method
1. One-hot encode categoricals, then split 80% train / 20% test (`random_state=42`).
2. Baseline: always predict the mean training price.
3. Models: Linear Regression, Random Forest (300 trees), Gradient Boosting (scikit-learn defaults, no tuning).
4. 5-fold cross-validation on the **training set only** to compare models.
5. The **test set is scored once**, at the end, for all four models. No model or setting was changed afterwards.

## Results

**Units:** price, MAE and RMSE are in **lakh rupees** (1 lakh = ₹100,000). The average flat in the test set costs about 88.7 lakh.

### Test set (640 flats, used once)

| Model | MAE (lakh ₹) | RMSE (lakh ₹) | R² |
|---|---:|---:|---:|
| Baseline (always the mean) | 33.93 | 43.74 | 0.000 |
| Linear Regression | 9.34 | 12.91 | 0.913 |
| Random Forest | **7.14** | **9.69** | **0.951** |
| Gradient Boosting | 7.66 | 10.44 | 0.943 |

### 5-fold cross-validation (training set only, mean ± std across folds)

| Model | CV MAE (lakh ₹) | CV RMSE (lakh ₹) | CV R² |
|---|---:|---:|---:|
| Baseline (always the mean) | 34.44 ± 0.84 | 45.12 ± 1.91 | -0.005 |
| Linear Regression | 9.23 ± 0.57 | 12.95 ± 1.04 | 0.917 |
| Random Forest | 7.94 ± 0.46 | 11.88 ± 1.68 | 0.930 |
| Gradient Boosting | 7.99 ± 0.72 | **11.56 ± 1.27** | **0.934** |

Gradient Boosting had the best CV RMSE, so it is the model used for feature importance and error analysis. Random Forest scored slightly better on the test set; the two are close and I kept the choice made from cross-validation rather than picking by test score.

### What the metrics mean here
- **MAE** is the average size of a miss. Random Forest's MAE of 7.14 means a typical prediction is about **₹7.1 lakh** off the true price (about 8% of the average price). The baseline is off by about ₹34 lakh.
- **RMSE** squares the errors before averaging, so big misses count more. Random Forest's RMSE of 9.69 lakh is larger than its MAE, which tells us a minority of predictions are much further off than average.
- **R²** is the share of price variation explained: 0 means no better than the mean, 1 is perfect.

## Feature importance (Gradient Boosting)
Building **size (`area_sqft`) explains about 62%**, **locality about 22%**, then metro within 1 km (about 8%), distance to the IT park (about 4%) and building age (about 3%). Floor, parking, bathrooms and furnishing barely matter. See the notebook for the chart.

## Where the model makes its biggest errors
- **Expensive, large flats.** MAE grows from about 4 lakh (under 700 sq ft) to about 18 lakh (over 1,900 sq ft). Percentage error stays around 8 to 12%, so the rupee error scales with price. The model also under-predicts the highest prices (see the predicted-vs-actual plot).
- **Premium localities** (Aundh, Koregaon Park, Shivajinagar) have the largest errors and are under-predicted. Shivajinagar has only 71 flats in the data.
- **Cheaper outer localities** (Wagholi, Katraj, Undri, Pimple Saudagar) and **buildings 16+ years old** are over-predicted, and have the highest percentage errors (about 12 to 14%).
- **Likely reasons** (hypotheses): prices are multiplicative but the model minimises squared rupee error; rare combinations have few examples; some price variation is noise the features cannot capture. Predicting `log(price)` would be a natural next experiment.

Caveats: the test set is small (640), so per-locality numbers are noisy, and the data is synthetic. Full tables are in the notebook.

## Files
- `house_price_regression.ipynb`: the full analysis with outputs and plots
- `house_prices_pune.csv`: the dataset
- `requirements.txt`: Python dependencies

## Run it
```bash
pip install -r requirements.txt
jupyter notebook house_price_regression.ipynb
```
