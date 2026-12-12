# Car Price Prediction with Machine Learning

Regression project that predicts the selling price of used vehicles (cars and bikes) from features such as brand, new-vehicle price, age, kilometres driven, fuel type and transmission. Built with pandas and scikit-learn.

**Dataset:** `data/car data.csv` (CarDekho used-vehicle listings, 301 rows, 299 after removing duplicates). Prices are in **lakh INR**.

## What the script does
- **Cleaning:** strips whitespace, removes 2 duplicate rows, drops invalid prices
- **Feature engineering:**
  - **brand** extracted from the vehicle name (e.g. `swift` -> maruti, `fortuner` -> toyota, `bajaj pulsar 150` -> bajaj)
  - **vehicle_type** (car vs bike), since the data mixes both
  - **car_age** from the manufacturing year
  - heavily skewed features (new price, kilometres, age) are log-transformed
- **Preprocessing:** imputation, scaling for linear models, one-hot encoding of categorical features, and a log transform of the target price
- **Models:** Linear Regression, Ridge, Random Forest and Gradient Boosting, compared with shuffled 5-fold cross-validation and a held-out 20% test set
- **Evaluation:** R2, MAE, RMSE, actual-vs-predicted and residual plots
- **Interpretation:** permutation feature importance, correlations, brand and vehicle-type effects

## Results

| Model | CV R2 | Test R2 | MAE (lakh) | RMSE (lakh) |
|---|---|---|---|---|
| **Linear Regression** | **0.957** | 0.904 | 0.921 | 1.570 |
| Ridge Regression | 0.953 | 0.903 | 0.921 | 1.583 |
| Random Forest | 0.894 | 0.664 | 1.261 | 2.944 |
| Gradient Boosting | 0.899 | 0.836 | 0.935 | 2.059 |

**Best model: Linear Regression** (highest cross-validated R2). It explains about 90% of the variance in prices on unseen data, with an average error of about 0.92 lakh, roughly 20% of the average test price (4.59 lakh is the dataset's average price).

### Key insights
- **The vehicle's original (present) price is by far the strongest driver of resale price**, followed by **age**; the other features add much less.
- **Fuel type and brand** come next. Among cars only, diesel has a higher median selling price (7.75 lakh, 60 listings) than petrol (4.70 lakh, 138 listings). Overall petrol looks even cheaper (2.65 lakh) because every bike in the data is petrol.
- **Cars vs bikes:** median price is 5.25 lakh for cars (198 listings) and 0.50 lakh for bikes (101 listings).
- Automatic vehicles have a higher median selling price (5.8 lakh) than manual (3.25 lakh).
- The random forest scores worse on the test set because it cannot predict beyond the prices it saw in training, and the test split contains a 33-lakh car far above most training prices. The linear model extrapolates better here. With only about 60 test rows, a single outlier shifts test scores noticeably, which is why cross-validation is used to choose the best model.

![Actual vs predicted](outputs/4_actual_vs_predicted.png)
![Feature importance](outputs/6_feature_importance.png)
![Price by brand](outputs/3_price_by_brand.png)

Full numbers are in `outputs/results.md` and `outputs/model_comparison.csv`.

## Run it
```bash
pip install -r requirements.txt
python car_price_prediction.py "data/car data.csv"
```

## Real-world applications
Price models like this help dealerships price used vehicles, help buyers spot over- or under-priced listings, support insurance valuation, and show which features the market pays for.
