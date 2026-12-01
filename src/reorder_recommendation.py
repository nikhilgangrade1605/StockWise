import pyspark.sql.functions as F
import pandas as pd

def recommend_reorder(alerts_df, lead_time_days=3, safety_stock_days=2):
    """
    Recommend reorder quantities based on lead time and safety stock.
    Only recommend if status is STOCKOUT_RISK.
    """
    if isinstance(alerts_df, pd.DataFrame):
        result = alerts_df.copy()
        if "lead_time_days" not in result:
            result["lead_time_days"] = lead_time_days
        if "forecast_horizon_days" not in result:
            result["forecast_horizon_days"] = 7
        daily_forecast = result["forecast_horizon_demand"] / result["forecast_horizon_days"].clip(lower=1)
        target_stock = daily_forecast * result["lead_time_days"].clip(lower=1) + result.get("safety_stock", 0)
        result["recommended_reorder_qty"] = (target_stock - result["inventory_level"]).clip(lower=0)
        result.loc[result["status"].eq("OVERSTOCK"), "recommended_reorder_qty"] = 0
        return result

    reorder_df = alerts_df.withColumn(
        "recommended_reorder_qty",
        F.when(
            F.col("status") == "STOCKOUT_RISK",
            (F.col("forecast_horizon_demand") * (lead_time_days + safety_stock_days))
        ).otherwise(0)
    )
    return reorder_df
