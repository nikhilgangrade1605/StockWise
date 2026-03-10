import pyspark.sql.functions as F

def recommend_reorder(alerts_df, lead_time_days=3, safety_stock_days=2):
    """
    Recommend reorder quantities based on lead time and safety stock.
    Only recommend if status is STOCKOUT_RISK.
    """
    reorder_df = alerts_df.withColumn(
        "recommended_reorder_qty",
        F.when(
            F.col("status") == "STOCKOUT_RISK",
            (F.col("forecast_horizon_demand") * (lead_time_days + safety_stock_days))
        ).otherwise(0)
    )
    return reorder_df
