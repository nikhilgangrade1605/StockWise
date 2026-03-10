import streamlit as st
import pyspark.sql.functions as F
from src.data_ingestion import create_spark_session, load_data
from src.data_preprocessing import preprocess_inventory_sales
from src.demand_forecasting import train_demand_model, forecast_next_days
from src.inventory_alerts import compute_alerts
from src.reorder_recommendation import recommend_reorder

st.set_page_config(page_title="StockWise", layout="wide")
st.title("📊 StockWise (Forecasting + Alerts)")

# --- Spark Session
spark = create_spark_session()

# --- Load Data
st.info("Loading dataset: data/retail_store_inventory.csv")
raw_df = load_data(spark, "data/retail_store_inventory.csv")

st.subheader("Raw Data Sample")
try:
    st.dataframe(raw_df.limit(70000).toPandas())
except Exception:
    st.warning("⚠️ Could not preview raw data.")




# --- Preprocessing
st.write("Preprocessing data...")
sales_df = preprocess_inventory_sales(raw_df)
st.info(f"✅ Preprocessed rows: {sales_df.count()}")
sales_df.printSchema()


st.subheader("Preprocessed Data Sample")

try:
    # Try to preview normally
    st.dataframe(sales_df.limit(20000).toPandas())
except Exception as e:
    st.warning("⚠️ Could not preview preprocessed data (Spark → pandas issue).")
    st.text(f"Error: {str(e)}")
    st.text("Available columns:")
    st.write(sales_df.columns)

    # Log small preview to terminal for debugging
    st.info("Showing 5 rows in terminal (check your console logs):")
    sales_df.show(5, truncate=False)


 # --- Sidebar Controls
if "store_id" in sales_df.columns:
    try:
        stores = [r["store_id"] for r in sales_df.select("store_id").distinct().limit(1000).collect()]
    except Exception:
        stores = []
else:
    stores = []
selected_store = st.sidebar.selectbox("Select Store", stores)
# --- Filter by selected store
filtered_df = sales_df
if selected_store:
    filtered_df = sales_df.filter(F.col("store_id") == selected_store)





horizon = st.sidebar.slider("Forecast Horizon (days)", 1, 14, 7)
lead_time = st.sidebar.slider("Lead Time (days)", 1, 10, 3)
safety_stock = st.sidebar.slider("Safety Stock (days)", 0, 7, 2)

# --- Filter

# --- Train Model
st.write("Training model...")
try:
    model = train_demand_model(filtered_df)
    st.success("✅ Model trained successfully.")
except Exception as e:
    st.error("Model training failed.")
    st.exception(e)
    st.stop()

# --- Forecast
st.write(f"Forecasting next {horizon} days...")
try:
    forecast_df = forecast_next_days(model, filtered_df, horizon)
    st.subheader("Forecast Results (sample)")
    st.dataframe(forecast_df.limit(10).toPandas())
except Exception as e:
    st.error("⚠️ Forecasting failed.")
    st.exception(e)
    st.stop()

# --- Alerts

try:
    latest_inventory = filtered_df.groupBy("store_id", "product_id").agg(F.last("inventory_level").alias("inventory_level"))
    forecast_agg = forecast_df.groupBy("store_id", "product_id").agg(
    F.sum("forecasted_sales").alias("forecast_horizon_demand")
)


 

    alerts_df = compute_alerts(latest_inventory, forecast_agg)



    st.subheader("Inventory Alerts")
    st.dataframe(alerts_df.limit(20).toPandas())
except Exception as e:
    st.error("⚠️ Could not compute alerts.")
    st.exception(e)
    st.stop()

# --- Reorder Recommendation

try:
    reorder_df = recommend_reorder(alerts_df, lead_time_days=lead_time, safety_stock_days=safety_stock)
    st.subheader("Reorder Recommendations")
    st.dataframe(reorder_df.limit(20).toPandas())
    st.success("✅ Reorder recommendations computed successfully.")
except Exception as e:
    st.error("⚠️ Reorder recommendation failed.")
    st.exception(e)
