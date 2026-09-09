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
- Demand forecasting using machine learning and time-based features
- Inventory alerts for stockout, normal, and overstock conditions
- Reorder quantity recommendations based on lead time and safety stock
- Interactive dashboard for operational monitoring and analysis

## Technologies Used
- Python
- PySpark
- Pandas, NumPy
- Machine Learning (Spark ML / regression-based forecasting)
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
├── streamlit_app.py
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
   streamlit run streamlit_app.py
   ```

## Expected Outputs
- cleaned and transformed inventory data
- forecasted sales and demand patterns
- inventory risk alerts
- reorder recommendations based on demand and stock levels

## Model Output Snapshot

![StockWise dashboard preview](docs/stockwise-dashboard.png)

This dashboard shows the live Streamlit model interface for inventory forecasting, alert generation, and reorder recommendations.

## Documentation
For a detailed project summary, see [PROJECT_INFO.md](PROJECT_INFO.md).
