from pyspark.sql import functions as F
from pyspark.sql.window import Window
import numpy as np
import pandas as pd


def _preprocess_pandas_inventory(df, column_mapping=None):
    from src.data_ingestion import detect_schema

    schema = detect_schema(df.columns, overrides=column_mapping)
    rename_map = {source: canonical for canonical, source in schema.items()}
    frame = df.rename(columns=rename_map).copy()
    frame["date"] = pd.to_datetime(frame["date"], format="mixed", dayfirst=True, errors="coerce")
    frame["daily_units_sold"] = pd.to_numeric(frame["daily_units_sold"], errors="coerce")
    frame["inventory_level"] = pd.to_numeric(frame["inventory_level"], errors="coerce")
    frame = frame.dropna(subset=["date", "daily_units_sold"])
    frame["daily_units_sold"] = frame["daily_units_sold"].clip(lower=0)
    frame["inventory_level"] = frame["inventory_level"].fillna(0).clip(lower=0)
    if "store_id" not in frame:
        frame["store_id"] = "default"
    else:
        frame["store_id"] = frame["store_id"].fillna("default").astype(str)
    frame["product_id"] = frame["product_id"].fillna("unknown").astype(str)
    for column in ("lead_time_days", "price", "demand_forecast"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            frame[column] = frame[column].fillna(frame[column].median() if frame[column].notna().any() else 0)
    keys = ["store_id", "product_id", "date"]
    aggregations = {
        "daily_units_sold": "sum",
        "inventory_level": "last",
    }
    if "lead_time_days" in frame:
        aggregations["lead_time_days"] = "last"
    if "price" in frame:
        aggregations["price"] = "mean"
    if "demand_forecast" in frame:
        aggregations["demand_forecast"] = "mean"
    frame = frame.groupby(keys, as_index=False, sort=True).agg(aggregations)
    frame = frame.sort_values(keys).reset_index(drop=True)

    groups = frame.groupby(["store_id", "product_id"], sort=False)["daily_units_sold"]
    for lag in (7, 14, 30):
        frame[f"lag_{lag}"] = groups.shift(lag).fillna(0)
    for window in (7, 14, 30):
        frame[f"rolling_avg_{window}"] = (
            groups.transform(
                lambda values: values.shift(1).rolling(window=window, min_periods=1).mean()
            ).fillna(0)
        )
    frame["day_of_week"] = frame["date"].dt.dayofweek
    frame["day_of_week_sin"] = np.sin(2 * np.pi * frame["day_of_week"] / 7)
    frame["day_of_week_cos"] = np.cos(2 * np.pi * frame["day_of_week"] / 7)
    frame["day_of_year_sin"] = np.sin(2 * np.pi * frame["date"].dt.dayofyear / 365.25)
    frame["day_of_year_cos"] = np.cos(2 * np.pi * frame["date"].dt.dayofyear / 365.25)
    frame.attrs["detected_schema"] = schema
    return frame


def preprocess_inventory_sales(df, column_mapping=None):
    """Prepare inventory sales data from either Pandas or the legacy Spark pipeline."""
    if isinstance(df, pd.DataFrame):
        return _preprocess_pandas_inventory(df, column_mapping=column_mapping)

    """
    Preprocess StockWise dataset for forecasting & stock analysis.
    Adjusted for columns: Date, Store ID, Product ID, Category, Region, etc.
    """

    # Rename columns to standardized lowercase snake_case
    df = (
        df
        .withColumnRenamed("Date", "date")
        .withColumnRenamed("Store ID", "store_id")
        .withColumnRenamed("Product ID", "product_id")
        .withColumnRenamed("Category", "category")
        .withColumnRenamed("Region", "region")
        .withColumnRenamed("Inventory Level", "inventory_level")
        .withColumnRenamed("Units Sold", "daily_units_sold")
        .withColumnRenamed("Units Ordered", "units_ordered")
        .withColumnRenamed("Demand Forecast", "demand_forecast")
        .withColumnRenamed("Price", "price")
        .withColumnRenamed("Discount", "discount")
        .withColumnRenamed("Weather Condition", "weather_condition")
        .withColumnRenamed("Holiday/Promotion", "holiday_promotion")
        .withColumnRenamed("Competitor Pricing", "competitor_pricing")
        .withColumnRenamed("Seasonality", "seasonality")
    )

    # Fill missing values with defaults
    df = df.fillna({
        "daily_units_sold": 0,
        "units_ordered": 0,
        "demand_forecast": 0,
        "price": 0,
        "discount": 0,
        "competitor_pricing": 0,
        "inventory_level": 0,
        "seasonality": "Unknown"
    })

    # Convert numeric columns to correct type
    numeric_cols = [
        "daily_units_sold", "units_ordered", "demand_forecast",
        "price", "discount", "competitor_pricing", "inventory_level"
    ]
    for col in numeric_cols:
        df = df.withColumn(col, F.col(col).cast("float"))

    # --- FIX: Encode Seasonality (string → numeric) ---
    seasonality_map = {
        "Spring": 1.0,
        "Summer": 2.0,
        "Autumn": 3.0,
        "Winter": 4.0
    }
    mapping_expr = F.create_map([F.lit(x) for x in sum(seasonality_map.items(), ())])
    df = df.withColumn(
        "seasonality_num",
        mapping_expr.getItem(F.col("seasonality")).cast("float")
    )

    # Add moving average feature for smoother trend
    window_spec = Window.partitionBy("store_id", "product_id").orderBy("date")
    df = df.withColumn("ma_7", F.avg("daily_units_sold").over(window_spec.rowsBetween(-6, 0)))

    return df
