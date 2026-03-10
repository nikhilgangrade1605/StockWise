import pyspark.sql.functions as F

def compute_alerts(inventory_df, forecast_df):
    """
    Compare inventory level to forecasted demand.
    Generates STOCKOUT_RISK, OVERSTOCK, or OK status.
    Works whether forecast_df has store_id/product_id or not.
    """

    forecast_cols = forecast_df.columns

    # ✅ Case 1: Detailed forecast with store_id & product_id
    if "store_id" in forecast_cols and "product_id" in forecast_cols:
        joined = inventory_df.join(forecast_df, ["store_id", "product_id"], "inner")
    
    # ✅ Case 2: Aggregated forecast (no store_id/product_id)
    else:
        # Cross join to apply same forecast_horizon_demand to all items
        joined = inventory_df.crossJoin(forecast_df)

    # ✅ Compute alert statuses
    result = joined.withColumn(
        "status",
        F.when(F.col("inventory_level") < F.col("forecast_horizon_demand") * 0.8, "STOCKOUT_RISK")
         .when(F.col("inventory_level") > F.col("forecast_horizon_demand") * 1.2, "OVERSTOCK")
         .otherwise("OK")
    )

    # ✅ Select clean columns
    return result.select(
        "store_id", "product_id", "inventory_level", "forecast_horizon_demand", "status"
    )
