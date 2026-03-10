# StockWise — Inventory Management (PySpark + ML + Streamlit)

## Overview
This project uses a provided dataset `data/retail_store_inventory.csv` to:
- preprocess sales & inventory
- train a demand forecasting model (Random Forest via Spark ML)
- forecast next N days demand per store + product
- compute inventory alerts (STOCKOUT_RISK, NORMAL, OVERSTOCK)
- produce recommended reorder quantities
- show results in a Streamlit dashboard

## Setup
1. Create venv and activate:
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # mac/linux
   source venv/bin/activate
