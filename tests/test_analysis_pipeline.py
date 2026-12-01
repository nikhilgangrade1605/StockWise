import unittest

import pandas as pd

from src.data_ingestion import detect_schema
from src.data_preprocessing import preprocess_inventory_sales
from src.demand_forecasting import forecast_ensemble, train_ensemble_forecaster
from src.inventory_alerts import compute_alerts
from src.reorder_recommendation import recommend_reorder


class AnalysisPipelineTests(unittest.TestCase):
    def setUp(self):
        self.raw = pd.DataFrame({
            "Transaction Timestamp": pd.date_range("2025-01-01", periods=35).strftime("%d-%m-%Y"),
            "Product SKU": ["item-1"] * 35,
            "Sold Units": [float((day % 7) + 2) for day in range(35)],
            "Stock On Hand": [40] * 35,
            "Supplier Lead Days": [3] * 35,
            "Unit Cost": [5.0] * 35,
        })

    def test_detects_overrides_and_builds_ensemble_forecast(self):
        schema = detect_schema(
            self.raw.columns,
            overrides={"product_id": "Product SKU"},
        )
        self.assertEqual(schema["daily_units_sold"], "Sold Units")
        self.assertEqual(schema["lead_time_days"], "Supplier Lead Days")

        processed = preprocess_inventory_sales(self.raw)
        self.assertEqual(processed.loc[7, "lag_7"], processed.loc[0, "daily_units_sold"])
        self.assertIn("rolling_avg_30", processed.columns)

        trained = train_ensemble_forecaster(processed)
        self.assertEqual(set(trained["metrics"]), {"model_1", "model_2", "model_3", "ensemble"})
        self.assertAlmostEqual(sum(trained["weights"].values()), 1.0)
        forecast = forecast_ensemble(trained, processed, horizon=2)
        self.assertEqual(len(forecast), 2)
        self.assertTrue((forecast["ensemble_prediction"] >= 0).all())
        self.assertEqual(
            set(trained["metrics"]["ensemble"]),
            {"r2", "mae", "rmse", "mape", "forecast_accuracy_percent"},
        )

    def test_alerts_use_dynamic_safety_stock_and_reorder_point(self):
        inventory = pd.DataFrame({
            "store_id": ["store", "store"],
            "product_id": ["empty", "overstock"],
            "inventory_level": [0, 150],
            "daily_demand_mean": [10, 10],
            "daily_demand_std": [4, 4],
            "lead_time_days": [4, 4],
        })
        forecast = pd.DataFrame({
            "store_id": ["store", "store"],
            "product_id": ["empty", "overstock"],
            "forecast_horizon_demand": [70, 70],
            "forecast_horizon_days": [7, 7],
        })
        alerts = compute_alerts(inventory, forecast)
        self.assertAlmostEqual(alerts.loc[0, "safety_stock"], 1.65 * 4 * (4 ** 0.5))
        self.assertEqual(alerts["status"].tolist(), ["CRITICAL STOCKOUT", "OVERSTOCK"])
        recommendations = recommend_reorder(alerts)
        self.assertGreater(recommendations.loc[0, "recommended_reorder_qty"], 0)
        self.assertEqual(recommendations.loc[1, "recommended_reorder_qty"], 0)

    def test_existing_demand_forecast_is_used_as_a_separate_predictor(self):
        raw = self.raw.copy()
        raw["Sales Forecast"] = raw["Sold Units"] * 1.04 + 1
        schema = detect_schema(raw.columns)
        self.assertEqual(schema["daily_units_sold"], "Sold Units")
        self.assertEqual(schema["demand_forecast"], "Sales Forecast")

        processed = preprocess_inventory_sales(raw)
        self.assertIn("demand_forecast", processed.columns)
        trained = train_ensemble_forecaster(processed)
        self.assertGreater(trained["metrics"]["model_1"]["r2"], 0.95)


if __name__ == "__main__":
    unittest.main()
