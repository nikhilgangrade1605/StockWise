# StockWise – Predictive Inventory & Supply Chain Analytics

## Overview
StockWise is a Python-based inventory intelligence project focused on forecasting demand, reducing stockouts, and improving inventory efficiency across retail operations. The workflow combines data preprocessing, statistical analysis, machine learning, and alert generation to support smarter purchasing and replenishment decisions.

## Business Problem
Retail teams often face two costly challenges:
- stockouts that disrupt sales and customer trust
- overstock that increases carrying costs and reduces profitability

StockWise addresses this by analyzing historical inventory and sales patterns to forecast demand, monitor risk, and recommend reorder actions.

## Core Features
- End-to-end inventory data preprocessing in PySpark
- Dynamic CSV schema detection and time-series feature engineering
- Demand forecasting using a linear model, random forest, and XGBoost ensemble
- Inventory alerts for stockout, normal, and overstock conditions
- Reorder quantity recommendations based on lead time and safety stock
- FastAPI upload-analysis backend with CORS support
- Interactive dashboard with demand trends, risk distribution, stock-vs-demand, and reorder charts

## Technologies Used
- Python
- PySpark
- Pandas, NumPy
- FastAPI
- Machine Learning (Spark ML, scikit-learn, XGBoost)
- Streamlit for dashboard experience
- SQL-friendly data modeling concepts for analytical workflows

## Resume-Aligned Summary
StockWise is an end-to-end Python pipeline designed to forecast inventory demand, minimize simulated out-of-stock risks, and support better replenishment planning. The project applies machine learning and analytical modeling to historical transaction data, evaluates inventory thresholds and turnover trends, and helps detect stock imbalance opportunities before they impact operations.

## Project Structure
```text
retail_inventory/
├── README.md
├── PROJECT_INFO.md
├── requirements.txt
├── api.py
├── app.py
├── data/
│   └── retail_store_inventory.csv
└── src/
    ├── data_ingestion.py
    ├── data_preprocessing.py
    ├── demand_forecasting.py
    ├── inventory_alerts.py
    └── reorder_recommendation.py
```

## Setup
1. Create a virtual environment:
   ```bash
   python -m venv venv
   ```
2. Activate it:
   ```bash
   # Windows
   venv\Scripts\activate

   # macOS/Linux
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
   The dashboard does not load the bundled CSV automatically. Upload a CSV in the dashboard and select **Analyze CSV**. Automatic column detection is available, with an optional JSON column-mapping override.
5. Or start the upload-analysis API:
   ```bash
   uvicorn api:app --host 127.0.0.1 --port 8000
   ```

## FastAPI upload API
`POST /api/analyze` accepts a multipart `file` CSV upload and returns detected column mappings, time-based validation metrics for a linear regressor, random forest, XGBoost, and their inverse-RMSE-weighted ensemble, inventory KPIs, forecast chart data, and item-level reorder recommendations.

Optional multipart fields:
- `horizon`: forecast length in days (1–90, default 7)
- `column_mapping`: JSON object mapping canonical names (`date`, `product_id`, `daily_units_sold`, `inventory_level`, `lead_time_days`, `price`, `store_id`) to CSV headers

The four required fields (`date`, `product_id`, `daily_units_sold`, `inventory_level`) are detected from common header names. Use `GET /health` for a service health check and `/docs` for interactive API documentation.

## Forecasting ensemble
The upload API trains three regressors on engineered demand-history and calendar features:
- **Linear Regression** (scikit-learn)
- **Random Forest Regressor** (scikit-learn)
- **XGBoost Regressor**

Validation uses a chronological 80/20 holdout split by date. The final ensemble combines the three model predictions with weights inversely proportional to each model's validation RMSE. The API reports R², MAE, RMSE, MAPE, and forecast accuracy (`100 - MAPE`) for every model and the ensemble. The legacy Streamlit pipeline continues to use its PySpark Linear Regression model.

When an uploaded CSV contains a separate `Demand Forecast` column, it is retained as a predictor. For valid evaluation, this value must have been available before the corresponding actual sales; a forecast computed from actual sales would leak target information and inflate validation scores.

## Expected Outputs
- cleaned and transformed inventory data
- forecasted sales and demand patterns
- inventory risk alerts
- reorder recommendations based on demand and stock levels

## StockWise Streamlit UI

![StockWise inventory analysis dashboard](docs/stockwise-dashboard.png)

This illustrative screenshot uses synthetic data. The updated UI separates the StockWise brand from the inventory analysis workspace and highlights the summary and KPI cards.

## Documentation
For a detailed project summary, see [PROJECT_INFO.md](PROJECT_INFO.md).
