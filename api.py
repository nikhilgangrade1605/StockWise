import json
import os

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.data_ingestion import read_inventory_csv
from src.data_preprocessing import preprocess_inventory_sales
from src.demand_forecasting import forecast_ensemble, train_ensemble_forecaster
from src.inventory_alerts import compute_alerts
from src.reorder_recommendation import recommend_reorder


app = FastAPI(title="StockWise Inventory Analysis API", version="1.0.0")
cors_origins = [
    origin.strip()
    for origin in os.getenv("STOCKWISE_CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/api/analyze")
async def analyze_inventory(
    file: UploadFile = File(...),
    column_mapping: str | None = Form(default=None),
    horizon: int = Form(default=7, ge=1, le=90),
):
    file.file.seek(0, 2)
    upload_size = file.file.tell()
    file.file.seek(0)
    if upload_size > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="CSV uploads are limited to 50 MB.")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded CSV is empty.")
    try:
        overrides = json.loads(column_mapping) if column_mapping else None
        if overrides is not None and not isinstance(overrides, dict):
            raise ValueError("column_mapping must be a JSON object of canonical names to CSV headers.")
        raw_frame, detected_schema = read_inventory_csv(content, overrides=overrides)
        processed = preprocess_inventory_sales(raw_frame, column_mapping=overrides)
        if len(processed) < 3:
            raise ValueError("The CSV must contain at least 3 valid dated demand records.")
        trained = train_ensemble_forecaster(processed)
        forecasts = forecast_ensemble(trained, processed, horizon=horizon)

        group_keys = ["store_id", "product_id"]
        latest_inventory = (
            processed.sort_values("date").groupby(group_keys, as_index=False)
            .tail(1)[group_keys + ["inventory_level"]]
        )
        demand_stats = processed.groupby(group_keys)["daily_units_sold"].agg(
            daily_demand_mean="mean", daily_demand_std="std"
        ).reset_index()
        inventory = latest_inventory.merge(demand_stats, on=group_keys, how="left")
        if "lead_time_days" in processed:
            lead_times = processed.sort_values("date").groupby(group_keys, as_index=False).tail(1)[
                group_keys + ["lead_time_days"]
            ]
            inventory = inventory.merge(lead_times, on=group_keys, how="left")
        else:
            inventory["lead_time_days"] = 3
        inventory["lead_time_days"] = inventory["lead_time_days"].fillna(3).clip(lower=1)

        prediction_columns = [f"{name}_prediction" for name in ("model_1", "model_2", "model_3", "ensemble")]
        forecast_summary = forecasts.groupby(group_keys, as_index=False)[prediction_columns].sum()
        forecast_summary = forecast_summary.rename(columns={"ensemble_prediction": "forecast_horizon_demand"})
        forecast_summary["forecast_horizon_days"] = horizon
        alerts = compute_alerts(inventory, forecast_summary[group_keys + [
            "forecast_horizon_demand", "forecast_horizon_days"
        ]])
        recommendations = recommend_reorder(alerts)
        confidence = trained["metrics"]["ensemble"]["forecast_accuracy_percent"]
        recommendations["accuracy_confidence"] = confidence

        chart = forecasts.groupby("date", as_index=False)[prediction_columns].sum()
        historical = processed.groupby("date", as_index=False)["daily_units_sold"].sum().tail(30)
        historical_chart_data = [
            {
                "date": row["date"].date().isoformat(),
                "historical_demand": float(row["daily_units_sold"]),
                "model_1": None,
                "model_2": None,
                "model_3": None,
                "ensemble": None,
            }
            for _, row in historical.iterrows()
        ]
        forecast_chart_data = historical_chart_data + [
            {
                "date": row["date"].date().isoformat(),
                "historical_demand": None,
                "model_1": float(row["model_1_prediction"]),
                "model_2": float(row["model_2_prediction"]),
                "model_3": float(row["model_3_prediction"]),
                "ensemble": float(row["ensemble_prediction"]),
            }
            for _, row in chart.iterrows()
        ]
        table_columns = [
            "store_id", "product_id", "inventory_level", "forecast_horizon_demand",
            "accuracy_confidence", "status", "recommended_reorder_qty",
        ]
        inventory_table = recommendations[table_columns].rename(columns={
            "inventory_level": "current_stock",
            "forecast_horizon_demand": "ensemble_predicted_demand",
            "recommended_reorder_qty": "reorder_quantity",
        }).to_dict(orient="records")
        for row in inventory_table:
            row["accuracy_confidence"] = None if pd.isna(row["accuracy_confidence"]) else float(row["accuracy_confidence"])
            for key, value in list(row.items()):
                if pd.isna(value):
                    row[key] = None
                elif hasattr(value, "item"):
                    row[key] = value.item()

        return {
            "detected_schema": detected_schema,
            "model_metrics": trained["metrics"],
            "kpis": {
                "total_skus": int(processed["product_id"].nunique()),
                "stockout_alerts_count": int(recommendations["status"].isin(["CRITICAL STOCKOUT", "LOW STOCK"]).sum()),
                "overstock_count": int(recommendations["status"].eq("OVERSTOCK").sum()),
                "total_recommended_reorder_units": float(recommendations["recommended_reorder_qty"].sum()),
            },
            "forecast_chart_data": forecast_chart_data,
            "inventory_table": inventory_table,
        }
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
