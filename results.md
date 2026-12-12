# Results (generated from the data)

- Dataset: **299 cars**, 9 features after cleaning and feature engineering.
- Average price: **4.59** (median 3.51) (price units as in the dataset, e.g. lakh INR).
- Best model: **Linear Regression** with test **R2 = 0.904**, MAE = 0.92, RMSE = 1.57.
- On average the predictions are off by about **20.0%** of the mean test price (MAE / mean price).

## Model comparison

| Model             |   CV R2 |   Test R2 |   MAE |   RMSE |
|:------------------|--------:|----------:|------:|-------:|
| Linear Regression |  0.9568 |    0.9043 | 0.921 |  1.57  |
| Ridge Regression  |  0.9534 |    0.9028 | 0.921 |  1.583 |
| Random Forest     |  0.8939 |    0.6638 | 1.261 |  2.944 |
| Gradient Boosting |  0.8992 |    0.8355 | 0.935 |  2.059 |

## Most important features (permutation importance)

1. **log_Present_Price** (1.341)
2. **log_car_age** (0.242)
3. **Fuel_Type** (0.048)
4. **brand** (0.037)
5. **log_Driven_kms** (0.006)

## Numeric features most correlated with price

- **log_Present_Price**: +0.80
- **log_car_age**: -0.23
- **log_Driven_kms**: +0.12
- **Owner**: -0.09

## Brand effect

- Most expensive brand (median price, 2+ cars): **toyota** (5.85)
- Cheapest: **hero** (0.38)

## Cars vs bikes

- **bike**: median price 0.50 (101 listings)
- **car**: median price 5.25 (198 listings)