from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.regression import LinearRegression
from pyspark.sql import functions as F
from functools import reduce
from pyspark.sql import DataFrame


import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


_ENSEMBLE_FEATURES = [
    "lag_7", "lag_14", "lag_30",
    "rolling_avg_7", "rolling_avg_14", "rolling_avg_30",
    "day_of_week_sin", "day_of_week_cos", "day_of_year_sin", "day_of_year_cos",
    "demand_forecast",
]


def _metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    nonzero = actual != 0
    mape = float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100) if nonzero.any() else None
    return {
        "r2": float(r2_score(actual, predicted)) if len(actual) >= 2 else None,
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": rmse,
        "mape": mape,
        "forecast_accuracy_percent": float(100 - mape) if mape is not None else None,
    }


def train_ensemble_forecaster(frame):
    """Train and validate a linear, random-forest, and XGBoost demand ensemble."""
    if len(frame) < 3:
        raise ValueError("At least 3 usable dated demand records are required for time-based validation.")
    features = [name for name in _ENSEMBLE_FEATURES if name in frame.columns]
    if "price" in frame.columns:
        features.append("price")
    data = frame.sort_values("date").reset_index(drop=True)
    unique_dates = data["date"].drop_duplicates().sort_values().tolist()
    if len(unique_dates) < 2:
        raise ValueError("At least 2 distinct dates are required for time-based validation.")
    train_date_count = min(max(int(len(unique_dates) * 0.8), 1), len(unique_dates) - 1)
    validation_start = unique_dates[train_date_count]
    train = data[data["date"] < validation_start]
    validation = data[data["date"] >= validation_start]
    if train.empty or validation.empty:
        raise ValueError("Not enough records to create a time-based validation split.")

    def build_models():
        return {
            "model_1": SklearnLinearRegression(),
            "model_2": RandomForestRegressor(n_estimators=120, min_samples_leaf=2, random_state=42, n_jobs=-1),
            "model_3": XGBRegressor(
                n_estimators=100, max_depth=4, learning_rate=0.05,
                objective="reg:squarederror", random_state=42, n_jobs=2,
                verbosity=0,
            ),
        }

    validation_models = build_models()
    for model in validation_models.values():
        model.fit(train[features], train["daily_units_sold"])
    validation_predictions = {
        name: np.maximum(model.predict(validation[features]), 0)
        for name, model in validation_models.items()
    }
    model_metrics = {
        name: _metrics(validation["daily_units_sold"], prediction)
        for name, prediction in validation_predictions.items()
    }
    rmse_values = np.array([model_metrics[name]["rmse"] for name in validation_models], dtype=float)
    inverse = 1 / np.maximum(rmse_values, 1e-8)
    weights = inverse / inverse.sum()
    ensemble_validation = sum(
        weight * validation_predictions[name]
        for name, weight in zip(validation_models, weights)
    )
    model_metrics["ensemble"] = _metrics(validation["daily_units_sold"], ensemble_validation)

    fitted_models = build_models()
    for model in fitted_models.values():
        model.fit(data[features], data["daily_units_sold"])
    return {
        "models": fitted_models,
        "features": features,
        "weights": dict(zip(fitted_models, weights.tolist())),
        "metrics": model_metrics,
        "validation_rows": len(validation),
    }


def forecast_ensemble(trained, frame, horizon=7):
    """Recursively forecast future daily demand for each store/product."""
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least one day.")
    output = []
    feature_columns = trained["features"]
    models = trained["models"]
    for (store_id, product_id), group in frame.groupby(["store_id", "product_id"], sort=False):
        group = group.sort_values("date")
        history = group["daily_units_sold"].astype(float).tolist()
        last = group.iloc[-1]
        for offset in range(1, horizon + 1):
            date = last["date"] + pd.Timedelta(days=offset)
            row = {
                "lag_7": history[-7] if len(history) >= 7 else 0,
                "lag_14": history[-14] if len(history) >= 14 else 0,
                "lag_30": history[-30] if len(history) >= 30 else 0,
                "rolling_avg_7": float(np.mean(history[-7:])) if history else 0,
                "rolling_avg_14": float(np.mean(history[-14:])) if history else 0,
                "rolling_avg_30": float(np.mean(history[-30:])) if history else 0,
                "day_of_week_sin": float(np.sin(2 * np.pi * date.dayofweek / 7)),
                "day_of_week_cos": float(np.cos(2 * np.pi * date.dayofweek / 7)),
                "day_of_year_sin": float(np.sin(2 * np.pi * date.dayofyear / 365.25)),
                "day_of_year_cos": float(np.cos(2 * np.pi * date.dayofyear / 365.25)),
            }
            if "price" in feature_columns:
                row["price"] = float(last.get("price", 0))
            if "demand_forecast" in feature_columns:
                row["demand_forecast"] = float(last.get("demand_forecast", 0))
            values = pd.DataFrame([{name: row.get(name, 0) for name in feature_columns}])
            predictions = {
                name: max(0.0, float(model.predict(values)[0]))
                for name, model in models.items()
            }
            predictions["ensemble"] = sum(
                trained["weights"][name] * predictions[name] for name in models
            )
            output.append({
                "date": date,
                "store_id": store_id,
                "product_id": product_id,
                **{f"{name}_prediction": value for name, value in predictions.items()},
            })
            history.append(predictions["ensemble"])
    return pd.DataFrame(output)


def train_demand_model(df):
    """
    Train a Spark ML model to forecast demand using numeric + encoded categorical features.
    Handles nulls and non-numeric columns robustly.
    """

    # --- Step 1: Fill remaining nulls ---
    df = df.fillna(0)

    # --- Step 2: Encode categorical columns ---
    categorical_cols = ["category", "region", "weather_condition", "holiday_promotion", "seasonality"]
    indexers = []

    for col in categorical_cols:
        if col in df.columns:
            index_col = f"{col}_index"
            indexer = StringIndexer(inputCol=col, outputCol=index_col, handleInvalid="keep")
            df = indexer.fit(df).transform(df)
            indexers.append(index_col)

    # --- Step 3: Feature columns ---
    feature_cols = [
        "price", "discount", "competitor_pricing", "inventory_level",
        "demand_forecast", "units_ordered", "ma_7"
    ] + indexers

    # Ensure only existing columns are used
    feature_cols = [c for c in feature_cols if c in df.columns]

    # --- Step 4: Drop NaN/Inf/Null again (safety) ---
    df = df.na.drop(subset=feature_cols + ["daily_units_sold"])

    # --- Step 5: Assemble features vector ---
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    assembled = assembler.transform(df)

    # --- Step 6: Define and train model ---
    lr = LinearRegression(featuresCol="features", labelCol="daily_units_sold")
    model = lr.fit(assembled)

    # ✅ Store used feature and categorical columns for later reuse
    model.feature_columns = feature_cols
    model.categorical_cols = categorical_cols

    return model




def forecast_next_days(model, df, days_ahead=7):
    """
    Generate a forecast for the next N days for each product using the trained model.
    """

    # --- Step 1: Robust Date Conversion ---
    df = df.withColumn(
        "date",
        F.coalesce(
            F.to_date(F.col("date"), "dd-MM-yyyy"),
            F.to_date(F.col("date"), "yyyy-MM-dd"),
            F.to_date(F.col("date"), "MM-dd-yyyy")
        )
    ).filter(F.col("date").isNotNull())


     # --- Step 2: Ensure categorical index columns exist ---
    categorical_cols = getattr(model, "categorical_cols", [])
    for col in categorical_cols:
        index_col = f"{col}_index"
        if index_col not in df.columns and col in df.columns:
            indexer = StringIndexer(inputCol=col, outputCol=index_col, handleInvalid="keep")
            df = indexer.fit(df).transform(df)

    # --- Step 2: Get most recent date ---
    recent_df = df.orderBy(F.col("date").desc()).limit(1)



    # --- Step 3: Forecast for each product ---
    product_ids = [r["product_id"] for r in df.select("product_id").distinct().collect()]
    forecast_list = []

    for pid in product_ids:
        product_df = df.filter(F.col("product_id") == pid)
        recent_df = product_df.orderBy(F.col("date").desc()).limit(1)

        forecasts = []
        for i in range(1, days_ahead + 1):
            next_day = recent_df.withColumn("date", F.date_add(F.col("date"), i))
            next_day = next_day.withColumn(
                "demand_forecast", F.col("demand_forecast") * (1 + F.lit(0.02 * i))
            )
            forecasts.append(next_day)

        forecast_df = forecasts[0]
        for f in forecasts[1:]:
            forecast_df = forecast_df.union(f)

# Assemble features
        feature_cols = getattr(model, "feature_columns", [])
        feature_cols = [c for c in feature_cols if c in forecast_df.columns]
        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
        forecast_df = assembler.transform(forecast_df)

        # Predict
        pred_df = model.transform(forecast_df)
        pred_df = pred_df.withColumnRenamed("prediction", "forecasted_sales")
        forecast_list.append(pred_df.select("date", "store_id", "product_id", "forecasted_sales"))

         # --- Step 4: Combine all forecasts ---
    if forecast_list:
        final_forecast_df = reduce(lambda df1, df2: df1.unionByName(df2), forecast_list)
        return final_forecast_df
    else:
        return df.limit(0)  # Return empty DataFrame if no forecasts

    


    return pred_df.select("date", "store_id", "product_id", "forecasted_sales")
