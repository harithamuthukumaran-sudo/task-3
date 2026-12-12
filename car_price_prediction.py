"""
Task 3: Car Price Prediction with Machine Learning

Predicts car prices from features such as brand, horsepower and mileage.
Covers data cleaning, feature engineering, preprocessing, training several
regression models, evaluation and interpretation.

Usage:
    python car_price_prediction.py                  # auto-finds a CSV in ./data
    python car_price_prediction.py path/to/file.csv
Results go to outputs/ (charts + results.md).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sns.set_theme(style="whitegrid")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
SEED = 42

# Common spelling mistakes in car-name columns -> correct brand
BRAND_FIX = {
    "maxda": "mazda", "toyouta": "toyota", "vokswagen": "volkswagen", "vw": "volkswagen",
    "porcshce": "porsche", "alfa-romero": "alfa-romeo", "mercedes-benz": "mercedes",
    "chevy": "chevrolet", "mercedes benz": "mercedes",
}

# Model -> brand lookup for datasets that list only the model name (e.g. "swift", "fortuner")
MODEL_BRAND = {}
for _brand, _models in {
    "maruti": ["800", "alto 800", "alto k10", "baleno", "ciaz", "dzire", "ertiga", "ignis", "omni",
               "ritz", "s cross", "swift", "sx4", "vitara brezza", "wagon r"],
    "honda": ["amaze", "brio", "city", "jazz"],
    "toyota": ["camry", "corolla", "corolla altis", "etios cross", "etios g", "etios gd", "etios liva",
               "fortuner", "innova", "land cruiser"],
    "hyundai": ["creta", "elantra", "eon", "grand i10", "i10", "i20", "verna", "xcent"],
}.items():
    for _m in _models:
        MODEL_BRAND[_m] = _brand
# Two-wheeler prefixes (name starts with one of these) -> brand
BIKE_PREFIX = {"bajaj": "bajaj", "hero": "hero", "ktm": "ktm", "royal enfield": "royal enfield",
               "tvs": "tvs", "yamaha": "yamaha", "hyosung": "hyosung", "honda": "honda",
               "activa": "honda", "mahindra": "mahindra", "suzuki": "suzuki", "um ": "um"}


def brand_and_type(name):
    n = " ".join(str(name).lower().split())
    for prefix, brand in BIKE_PREFIX.items():
        if n.startswith(prefix):
            return brand, "bike"
    if n in MODEL_BRAND:
        return MODEL_BRAND[n], "car"
    first = n.split()[0] if n else "unknown"
    return BRAND_FIX.get(first, first), "car"


# ---------------------------------------------------------------- loading
def find_csv():
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    for folder in (Path("data"), Path(".")):
        files = sorted(folder.glob("*.csv"))
        if files:
            return files[0]
    sys.exit("No CSV found. Put the dataset in the 'data' folder or pass its path.")


def find_target(cols):
    low = {c: c.lower().replace(" ", "_") for c in cols}
    for c, l in low.items():
        if l in ("price", "selling_price", "sellingprice"):
            return c
    for c, l in low.items():
        if "price" in l and not any(w in l for w in ("present", "new", "ex_showroom")):
            return c
    sys.exit(f"Could not find a price column in: {list(cols)}")


def clean(df):
    df = df.copy()
    df.columns = df.columns.str.strip()
    for c in df.select_dtypes("object"):
        df[c] = df[c].astype(str).str.strip().replace({"nan": np.nan, "": np.nan})

    target = find_target(df.columns)
    df = df.rename(columns={target: "price"})
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    n0 = len(df)
    df = df.drop_duplicates()
    # ID columns carry no information
    id_cols = [c for c in df.columns if c.lower() in ("id", "car_id", "carid", "index", "unnamed: 0")]
    df = df.drop(columns=id_cols).drop_duplicates()
    df = df.dropna(subset=["price"])
    df = df[df["price"] > 0]
    print(f"Rows: {n0} -> {len(df)} after removing duplicates and rows without a valid price")

    # Brand ("brand goodwill"): first word of the car name
    name_col = next((c for c in df.columns if "name" in c.lower()), None)
    if name_col:
        bt = df[name_col].apply(brand_and_type)
        df["brand"] = bt.str[0]
        vtype = bt.str[1]
        if vtype.nunique() > 1:          # dataset mixes cars and bikes
            df["vehicle_type"] = vtype
        df = df.drop(columns=name_col)

    # Feature engineering
    if "year" in (c.lower() for c in df.columns):
        ycol = next(c for c in df.columns if c.lower() == "year")
        df["car_age"] = df[ycol].max() - df[ycol]
        df = df.drop(columns=ycol)
    cols = {c.lower(): c for c in df.columns}
    if "horsepower" in cols and "curbweight" in cols:
        df["power_to_weight"] = df[cols["horsepower"]] / df[cols["curbweight"]]
    if "citympg" in cols and "highwaympg" in cols:
        df["avg_mpg"] = (df[cols["citympg"]] + df[cols["highwaympg"]]) / 2
    if {"carlength", "carwidth", "carheight"} <= set(cols):
        df["volume"] = df[cols["carlength"]] * df[cols["carwidth"]] * df[cols["carheight"]]
    # Log-transform heavily skewed numeric features (e.g. kilometres driven, new price)
    for c in [c for c in df.select_dtypes("number").columns if c != "price"]:
        if df[c].nunique() > 10 and df[c].min() >= 0 and df[c].skew() > 1:
            df["log_" + c] = np.log1p(df[c])
            df = df.drop(columns=c)
            print(f"Log-transformed skewed feature: {c}")
    return df.reset_index(drop=True)


# ----------------------------------------------------------------- model
def build_models(num_cols, cat_cols):
    def prep(scale):
        num = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
        return ColumnTransformer([
            ("num", Pipeline(num), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ])

    def wrap(model, scale):
        # Model log(price): prices are right-skewed, errors become relative
        return TransformedTargetRegressor(
            regressor=Pipeline([("prep", prep(scale)), ("model", model)]),
            func=np.log1p, inverse_func=np.expm1)

    return {
        "Linear Regression": wrap(LinearRegression(), True),
        "Ridge Regression": wrap(Ridge(alpha=1.0), True),
        "Random Forest": wrap(RandomForestRegressor(n_estimators=300, random_state=SEED), False),
        "Gradient Boosting": wrap(GradientBoostingRegressor(random_state=SEED), False),
    }


# ----------------------------------------------------------------- plots
def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)


def eda_plots(df, num_cols):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.histplot(df["price"], kde=True, ax=ax, color="#457b9d")
    ax.set(title="Price Distribution", xlabel="Price")
    savefig(fig, "1_price_distribution.png")

    corr = df[num_cols + ["price"]].corr()
    fig, ax = plt.subplots(figsize=(max(7, len(corr) * 0.5), max(6, len(corr) * 0.45)))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, annot=len(corr) <= 14, fmt=".2f")
    ax.set_title("Correlation Heatmap")
    savefig(fig, "2_correlation.png")

    if "brand" in df:
        top = df.groupby("brand")["price"].agg(["median", "count"])
        top = top[top["count"] >= 2].sort_values("median").tail(15)
        fig, ax = plt.subplots(figsize=(8, 6))
        top["median"].plot.barh(ax=ax, color="#2a9d8f")
        ax.set(title="Median Price by Brand (brands with 2+ cars)", xlabel="Median price", ylabel="")
        savefig(fig, "3_price_by_brand.png")


def result_plots(name, y_test, pred):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, pred, alpha=0.6, color="#1d3557")
    lim = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
    ax.plot(lim, lim, "r--", label="Perfect prediction")
    ax.set(title=f"Actual vs Predicted - {name}", xlabel="Actual price", ylabel="Predicted price")
    ax.legend()
    savefig(fig, "4_actual_vs_predicted.png")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(pred, y_test - pred, alpha=0.6, color="#e76f51")
    ax.axhline(0, color="k", ls="--")
    ax.set(title="Residuals", xlabel="Predicted price", ylabel="Actual - predicted")
    savefig(fig, "5_residuals.png")


# ------------------------------------------------------------------ main
def main():
    path = find_csv()
    print("Loading:", path)
    df = clean(pd.read_csv(path))
    print(df.head(), "\n")
    print("Missing values:\n", df.isna().sum()[df.isna().sum() > 0], "\n")

    X, y = df.drop(columns="price"), df["price"]
    num_cols = X.select_dtypes("number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    print(f"{len(num_cols)} numeric and {len(cat_cols)} categorical features")
    eda_plots(df, num_cols)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    models = build_models(num_cols, cat_cols)

    rows, fitted = [], {}
    for name, model in models.items():
        # shuffled folds: files are often sorted (e.g. cars first, then bikes)
        cv = cross_val_score(model, X_train, y_train, scoring="r2",
                             cv=KFold(5, shuffle=True, random_state=SEED)).mean()
        model.fit(X_train, y_train)
        p = model.predict(X_test)
        fitted[name] = (model, p)
        rows.append({"Model": name, "CV R2": round(cv, 4),
                     "Test R2": round(r2_score(y_test, p), 4),
                     "MAE": round(mean_absolute_error(y_test, p), 3),
                     "RMSE": round(float(np.sqrt(mean_squared_error(y_test, p))), 3)})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    res.to_csv(OUT / "model_comparison.csv", index=False)

    best = res.sort_values("CV R2", ascending=False).iloc[0]["Model"]
    best_model, best_pred = fitted[best]
    print("\nBest model (by cross-validated R2):", best)
    result_plots(best, y_test, best_pred)

    # What drives price? permutation importance on the original columns
    imp = permutation_importance(best_model, X_test, y_test, n_repeats=10, random_state=SEED, scoring="r2")
    imp = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)
    top = imp.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    top.plot.barh(ax=ax, color="#8d99ae")
    ax.set(title=f"Feature Importance (permutation) - {best}", xlabel="Drop in R2 when shuffled")
    savefig(fig, "6_feature_importance.png")

    write_results(df, num_cols, res, best, imp, y_test)
    print(f"\nDone. Charts and results saved in ./{OUT}/")


def write_results(df, num_cols, res, best, imp, y_test):
    r = res[res["Model"] == best].iloc[0]
    big = df["price"].mean() >= 1000
    f = (lambda v: f"{v:,.0f}") if big else (lambda v: f"{v:,.2f}")
    unit = "" if big else " (price units as in the dataset, e.g. lakh INR)"
    corr = df[num_cols + ["price"]].corr()["price"].drop("price").sort_values(key=abs, ascending=False).head(5)
    L = ["# Results (generated from the data)\n",
         f"- Dataset: **{len(df):,} cars**, {df.shape[1] - 1} features after cleaning and feature engineering.",
         f"- Average price: **{f(df['price'].mean())}** (median {f(df['price'].median())}){unit}.",
         f"- Best model: **{best}** with test **R2 = {r['Test R2']:.3f}**, MAE = {f(r['MAE'])}, RMSE = {f(r['RMSE'])}.",
         f"- On average the predictions are off by about **{r['MAE'] / y_test.mean() * 100:.1f}%** of the mean test price (MAE / mean price).",
         "\n## Model comparison\n", res.to_markdown(index=False),
         "\n## Most important features (permutation importance)\n"]
    L += [f"{i + 1}. **{k}** ({v:.3f})" for i, (k, v) in enumerate(imp.head(5).items())]
    L.append("\n## Numeric features most correlated with price\n")
    L += [f"- **{k}**: {v:+.2f}" for k, v in corr.items()]
    if "brand" in df:
        b = df.groupby("brand")["price"].agg(["median", "count"])
        b = b[b["count"] >= 2].sort_values("median")
        if len(b) >= 2:
            L.append("\n## Brand effect\n")
            L.append(f"- Most expensive brand (median price, 2+ cars): **{b.index[-1]}** ({f(b['median'].iloc[-1])})")
            L.append(f"- Cheapest: **{b.index[0]}** ({f(b['median'].iloc[0])})")
    if "vehicle_type" in df:
        v = df.groupby("vehicle_type")["price"].agg(["median", "count"])
        L.append("\n## Cars vs bikes\n")
        L += [f"- **{k}**: median price {f(row['median'])} ({int(row['count'])} listings)" for k, row in v.iterrows()]
    (OUT / "results.md").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
