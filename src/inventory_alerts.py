import pyspark.sql.functions as F
import pandas as pd

def compute_alerts(inventory_df, forecast_df):
    """
    Compare inventory level to forecasted demand.
    Generates STOCKOUT_RISK, OVERSTOCK, or OK status.
    Works whether forecast_df has store_id/product_id or not.
    """

    if isinstance(inventory_df, pd.DataFrame):
        result = inventory_df.merge(forecast_df, on=["store_id", "product_id"], how="left")
        horizon_days = result.get("forecast_horizon_days", pd.Series(7, index=result.index)).fillna(7)
        lead_time = result.get("lead_time_days", pd.Series(3, index=result.index)).fillna(3).clip(lower=1)
        daily_mean = result.get("daily_demand_mean", pd.Series(0, index=result.index)).fillna(0)
        daily_std = result.get("daily_demand_std", pd.Series(0, index=result.index)).fillna(0)
        average_daily_forecast = result["forecast_horizon_demand"] / horizon_days.clip(lower=1)
        result["safety_stock"] = 1.65 * daily_std * lead_time.pow(0.5)
        result["reorder_point"] = average_daily_forecast * lead_time + result["safety_stock"]
        result["status"] = "OPTIMAL"
        result.loc[result["inventory_level"] <= 0, "status"] = "CRITICAL STOCKOUT"
        result.loc[
            (result["inventory_level"] > 0) & (result["inventory_level"] < result["reorder_point"]),
            "status",
        ] = "LOW STOCK"
        overstock_threshold = (result["forecast_horizon_demand"] + result["safety_stock"]) * 1.5
        result.loc[result["inventory_level"] > overstock_threshold, "status"] = "OVERSTOCK"
        return result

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
