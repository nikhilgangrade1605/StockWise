from pyspark.sql import functions as F
from pyspark.sql.window import Window

def preprocess_inventory_sales(df):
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
