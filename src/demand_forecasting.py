from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.regression import LinearRegression
from pyspark.sql import functions as F
from functools import reduce
from pyspark.sql import DataFrame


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
