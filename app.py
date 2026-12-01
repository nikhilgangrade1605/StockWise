import io
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_ingestion import read_inventory_csv
from src.data_preprocessing import preprocess_inventory_sales
from src.demand_forecasting import forecast_ensemble, train_ensemble_forecaster
from src.inventory_alerts import compute_alerts
from src.reorder_recommendation import recommend_reorder


st.set_page_config(page_title="StockWise", layout="wide")
st.markdown(
    """
    <style>
    .brand-header {
        display: flex;
        align-items: center;
        gap: 0.9rem;
        margin: 0.25rem 0 1.7rem;
        padding: 1rem 1.15rem;
        border: 1px solid rgba(15, 82, 87, 0.12);
        border-radius: 1rem;
        background: linear-gradient(110deg, rgba(15, 82, 87, 0.09), rgba(255, 255, 255, 0.92) 68%);
    }
    .brand-mark {
        display: grid;
        width: 3.25rem;
        height: 3.25rem;
        flex: 0 0 3.25rem;
        place-items: center;
        border-radius: 1rem;
        background: linear-gradient(145deg, #0F5257, #16747a);
        box-shadow: 0 0.35rem 0.9rem rgba(15, 82, 87, 0.2);
    }
    .brand-mark svg { width: 2rem; height: 2rem; }
    .brand-name {
        color: #123b3d;
        font-size: 1.65rem;
        font-weight: 750;
        letter-spacing: -0.045em;
        line-height: 1.1;
    }
    .brand-tagline {
        margin-top: 0.2rem;
        color: #527477;
        font-size: 0.69rem;
        font-weight: 700;
        letter-spacing: 0.13em;
    }
    .workspace-heading {
        margin: 0 0 1.35rem;
        padding: 0.2rem 0 0.25rem 1rem;
        border-left: 4px solid #0F5257;
    }
    .workspace-kicker {
        color: #0F5257;
        font-size: 0.7rem;
        font-weight: 750;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .workspace-title {
        margin: 0.2rem 0 0.25rem;
        color: #17252a;
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.035em;
    }
    .workspace-description {
        margin: 0;
        color: #52616b;
        font-size: 0.95rem;
    }
    .kpi-card {
        border-left: 4px solid #0F5257;
        border-radius: 0.35rem;
        padding: 0.65rem 0.9rem;
        background: rgba(15, 82, 87, 0.06);
        min-height: 5rem;
    }
    .kpi-alert { border-left-color: #dc2626; }
    .kpi-label { color: #52616b; font-size: 0.85rem; }
    .kpi-value { color: #17252a; font-size: 1.45rem; font-weight: 650; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _normalize_header(value):
    return " ".join(
        "".join(character.lower() if character.isalnum() else " " for character in str(value)).split()
    )


def _matching_header(columns, aliases):
    normalized_aliases = [_normalize_header(alias) for alias in aliases]
    normalized_columns = {column: _normalize_header(column) for column in columns}
    for alias in normalized_aliases:
        for column, normalized in normalized_columns.items():
            if normalized == alias:
                return column
    for alias in normalized_aliases:
        matches = [
            column for column, normalized in normalized_columns.items()
            if alias and alias in normalized
        ]
        if matches:
            return min(matches, key=lambda column: len(normalized_columns[column]))
    return None


def _read_csv_headers(uploaded_file):
    if uploaded_file is None:
        return []
    try:
        headers = pd.read_csv(
            io.BytesIO(uploaded_file.getvalue()),
            sep=None,
            engine="python",
            encoding="utf-8-sig",
            nrows=0,
        )
    except UnicodeDecodeError:
        headers = pd.read_csv(
            io.BytesIO(uploaded_file.getvalue()),
            sep=None,
            engine="python",
            encoding="latin-1",
            nrows=0,
        )
    return list(headers.columns)


def _run_analysis(uploaded_file, overrides, horizon):
    raw_frame, detected_schema = read_inventory_csv(
        uploaded_file.getvalue(),
        overrides=overrides,
    )
    sales_frame = preprocess_inventory_sales(
        raw_frame,
        column_mapping=overrides,
    )
    if len(sales_frame) < 3:
        raise ValueError("The CSV must contain at least 3 valid dated demand records.")

    trained = train_ensemble_forecaster(sales_frame)
    forecasts = forecast_ensemble(trained, sales_frame, horizon=horizon)

    item_keys = ["store_id", "product_id"]
    latest_inventory = (
        sales_frame.sort_values("date")
        .groupby(item_keys, as_index=False)
        .tail(1)[item_keys + ["inventory_level"]]
    )
    demand_stats = sales_frame.groupby(item_keys)["daily_units_sold"].agg(
        daily_demand_mean="mean",
        daily_demand_std="std",
    ).reset_index()
    inventory = latest_inventory.merge(demand_stats, on=item_keys, how="left")
    if "lead_time_days" in sales_frame:
        latest_lead_time = (
            sales_frame.sort_values("date")
            .groupby(item_keys, as_index=False)
            .tail(1)[item_keys + ["lead_time_days"]]
        )
        inventory = inventory.merge(latest_lead_time, on=item_keys, how="left")
    else:
        inventory["lead_time_days"] = 3
    inventory["lead_time_days"] = inventory["lead_time_days"].fillna(3).clip(lower=1)

    prediction_columns = [
        f"{name}_prediction"
        for name in ("model_1", "model_2", "model_3", "ensemble")
    ]
    forecast_summary = forecasts.groupby(item_keys, as_index=False)[prediction_columns].sum()
    forecast_summary = forecast_summary.rename(
        columns={"ensemble_prediction": "forecast_horizon_demand"}
    )
    forecast_summary["forecast_horizon_days"] = horizon
    alerts = compute_alerts(
        inventory,
        forecast_summary[item_keys + ["forecast_horizon_demand", "forecast_horizon_days"]],
    )
    recommendations = recommend_reorder(alerts)
    recommendations["accuracy_confidence"] = trained["metrics"]["ensemble"][
        "forecast_accuracy_percent"
    ]
    return {
        "filename": uploaded_file.name,
        "raw_frame": raw_frame,
        "detected_schema": detected_schema,
        "sales_frame": sales_frame,
        "trained": trained,
        "forecasts": forecasts,
        "prediction_columns": prediction_columns,
        "recommendations": recommendations,
        "horizon": horizon,
    }


def _display_status(value):
    status = str(value).strip().upper()
    if "STOCKOUT" in status or "LOW STOCK" in status:
        return "Low stock"
    if "OVERSTOCK" in status:
        return "Overstock"
    return "OK"


def _status_styles(statuses):
    colors = {
        "Low stock": "color: #b91c1c; font-weight: 700;",
        "Overstock": "color: #b45309; font-weight: 700;",
        "OK": "color: #15803d; font-weight: 700;",
    }
    return [colors.get(status, "") for status in statuses]


def _kpi_card(label, value, alert=False):
    card_class = "kpi-card kpi-alert" if alert else "kpi-card"
    st.markdown(
        f'<div class="{card_class}"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def _sample_csv():
    rows = []
    dates = pd.date_range("2025-01-01", periods=30, freq="D")
    for product_id, base_demand, stock in (("SKU-100", 18, 110), ("SKU-200", 11, 80)):
        for day_index, date in enumerate(dates):
            units = base_demand + (day_index % 5) - 2
            rows.append({
                "date": date.strftime("%d-%m-%Y"),
                "store_id": "STORE-01",
                "product_id": product_id,
                "daily_units_sold": units,
                "inventory_level": stock,
                "lead_time_days": 4,
            })
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


st.markdown(
    """
    <div class="brand-header">
        <div class="brand-mark" role="img" aria-label="StockWise logo">
            <svg viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
                <path d="M11 36V27h7v9M21 36V21h7v15M31 36V15h7v21" stroke="#F0FFFC" stroke-width="2.8" stroke-linejoin="round"/>
                <path d="m11 20 9-6 7 3 11-8" stroke="#8DE3C7" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
                <path d="M32 9h6v6" stroke="#8DE3C7" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
        </div>
        <div>
            <div class="brand-name">StockWise</div>
            <div class="brand-tagline">INVENTORY INTELLIGENCE</div>
        </div>
    </div>
    <section class="workspace-heading">
        <div class="workspace-kicker">Analytics workspace</div>
        <h1 class="workspace-title">Inventory analysis</h1>
        <p class="workspace-description">Forecast demand, assess stock health, and plan replenishment.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

has_results = st.session_state.get("analysis_result") is not None
with st.expander("Upload or replace inventory CSV", expanded=not has_results):
    uploaded_file = st.file_uploader("Upload an inventory CSV", type=["csv"])
    try:
        csv_columns = _read_csv_headers(uploaded_file)
    except (UnicodeDecodeError, pd.errors.ParserError) as exc:
        csv_columns = []
        st.warning(f"Could not read the CSV headers: {exc}")

    with st.form("inventory_upload_form"):
        selectors = (
            ("date", "Date", ("date", "datetime", "timestamp", "time", "day")),
            ("product_id", "Product ID", ("sku", "product id", "product", "item", "item id")),
            (
                "daily_units_sold",
                "Daily units sold",
                ("units sold", "daily units sold", "sales", "demand", "quantity sold"),
            ),
            (
                "inventory_level",
                "Inventory level",
                ("inventory level", "stock level", "inventory", "stock", "on hand"),
            ),
        )
        selected_columns = {}
        unmatched_fields = []
        for canonical, label, aliases in selectors:
            options = ["Auto-detect"] + csv_columns
            match = _matching_header(csv_columns, aliases)
            if csv_columns and match is None:
                unmatched_fields.append(label)
            default_index = options.index(match) if match in options else 0
            selected_columns[canonical] = st.selectbox(
                label,
                options,
                index=default_index,
                help="Choose a CSV header or leave Auto-detect selected.",
            )
        if unmatched_fields:
            st.warning(
                "No obvious header match for "
                + ", ".join(unmatched_fields)
                + ". Select the correct CSV column or verify the file headers."
            )

        with st.expander("Advanced: JSON column mapping"):
            advanced_mapping_text = st.text_area(
                "Optional overrides (JSON)",
                placeholder='{"date":"Date","product_id":"SKU","daily_units_sold":"Units Sold","inventory_level":"Stock"}',
                help="Advanced overrides are merged with the selectbox mappings.",
            )

        horizon = st.slider("Forecast horizon (days)", 1, 90, 7)
        analyze_clicked = st.form_submit_button("Analyze CSV", type="primary")

    st.download_button(
        "Download sample CSV",
        data=_sample_csv(),
        file_name="stockwise_sample.csv",
        mime="text/csv",
    )

    if analyze_clicked:
        if uploaded_file is None:
            st.error("Choose a CSV file before starting the analysis.")
        else:
            overrides = {
                canonical: selected
                for canonical, selected in selected_columns.items()
                if selected != "Auto-detect"
            }
            try:
                advanced_overrides = (
                    json.loads(advanced_mapping_text)
                    if advanced_mapping_text.strip()
                    else {}
                )
                if not isinstance(advanced_overrides, dict):
                    raise ValueError("Advanced column mapping must be a JSON object.")
                overrides.update(advanced_overrides)
                st.session_state["analysis_result"] = None
                with st.spinner("Analyzing the uploaded inventory file..."):
                    st.session_state["analysis_result"] = _run_analysis(
                        uploaded_file,
                        overrides or None,
                        horizon,
                    )
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error("Analysis failed. See the details below.")
                st.exception(exc)

if not st.session_state.get("analysis_result"):
    st.info("Upload a CSV and select Analyze CSV to view your inventory analysis.")
    st.stop()

result = st.session_state["analysis_result"]
recommendations = result["recommendations"].copy()
horizon = result["horizon"]
recommendations["display_status"] = recommendations["status"].map(_display_status)
recommendations["display_reorder_qty"] = np.ceil(
    recommendations["recommended_reorder_qty"].clip(lower=0)
)
daily_forecast = recommendations["forecast_horizon_demand"] / max(horizon, 1)
recommendations["days_of_cover"] = np.nan
has_demand = daily_forecast > 0
recommendations.loc[has_demand, "days_of_cover"] = (
    recommendations.loc[has_demand, "inventory_level"] / daily_forecast.loc[has_demand]
)

risk_statuses = {"Low stock", "Overstock"}
risk_count = int(recommendations["display_status"].isin(risk_statuses).sum())
item_count = len(recommendations)
low_stock_count = int(recommendations["display_status"].eq("Low stock").sum())
overstock_count = int(recommendations["display_status"].eq("Overstock").sum())
reorder_units = int(recommendations["display_reorder_qty"].sum())
forecast_accuracy = recommendations["accuracy_confidence"].iloc[0]

st.markdown(
    f"**{risk_count} of {item_count} items at risk. "
    f"Order about {reorder_units:,} units.**"
)
kpi_columns = st.columns(5)
with kpi_columns[0]:
    _kpi_card("SKUs", f"{recommendations['product_id'].nunique():,}")
with kpi_columns[1]:
    _kpi_card("Low stock", f"{low_stock_count:,}", alert=low_stock_count > 0)
with kpi_columns[2]:
    _kpi_card("Overstock", f"{overstock_count:,}")
with kpi_columns[3]:
    _kpi_card("Recommended reorder units", f"{reorder_units:,}")
with kpi_columns[4]:
    accuracy_text = "N/A" if pd.isna(forecast_accuracy) else f"{forecast_accuracy:.2f}%"
    _kpi_card("Forecast accuracy (100 − MAPE)", accuracy_text)

overview_tab, inventory_tab, quality_tab, data_tab = st.tabs(
    ["Overview", "Inventory table", "Model quality", "Data"]
)

with overview_tab:
    st.subheader("Demand forecast")
    sales_frame = result["sales_frame"]
    forecasts = result["forecasts"]
    prediction_columns = result["prediction_columns"]
    history = (
        sales_frame.groupby("date", as_index=False)["daily_units_sold"]
        .sum()
        .tail(30)
        .sort_values("date")
    )
    future = (
        forecasts.groupby("date", as_index=False)[prediction_columns]
        .sum()
        .sort_values("date")
    )
    history["daily_units_sold"] = np.rint(history["daily_units_sold"])
    future[prediction_columns] = future[prediction_columns].apply(np.rint)
    model_labels = {
        "model_1_prediction": "Linear Regression",
        "model_2_prediction": "Random Forest",
        "model_3_prediction": "XGBoost",
        "ensemble_prediction": "Weighted Ensemble",
    }
    optional_models = ["Linear Regression", "Random Forest", "XGBoost"]
    selected_models = st.multiselect(
        "Additional forecast models",
        optional_models,
        default=[],
        help="Historical demand and the weighted ensemble are always shown.",
    )
    forecast_figure = go.Figure()
    forecast_figure.add_trace(go.Scatter(
        x=history["date"],
        y=history["daily_units_sold"],
        mode="lines",
        name="Historical demand",
    ))
    for column, label in model_labels.items():
        if label == "Weighted Ensemble" or label in selected_models:
            forecast_figure.add_trace(go.Scatter(
                x=future["date"],
                y=future[column],
                mode="lines",
                name=label,
            ))
    if not future.empty:
        forecast_figure.add_vline(
            x=future["date"].min(),
            line_dash="dash",
            line_color="#64748b",
            annotation_text="Forecast starts",
            annotation_position="top",
        )
    date_format = "%b %d, %Y"
    forecast_figure.update_layout(
        xaxis=dict(tickformat=date_format, hoverformat=date_format, title=None),
        yaxis_title="Units",
        legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="center", x=0.5),
        margin=dict(b=90),
        hovermode="x unified",
    )
    st.plotly_chart(
        forecast_figure,
        use_container_width=True,
        config={"scrollZoom": False},
    )

    left_chart, right_chart = st.columns(2)
    with left_chart:
        st.markdown("**Current Stock vs Forecast Demand (Top 10 Items)**")
        stock_items = (
            recommendations.assign(
                item=recommendations["store_id"].astype(str)
                + " / "
                + recommendations["product_id"].astype(str)
            )
            .nlargest(10, "forecast_horizon_demand")
            .sort_values("forecast_horizon_demand")
        )
        stock_figure = go.Figure()
        stock_figure.add_trace(go.Bar(
            x=np.rint(stock_items["inventory_level"]),
            y=stock_items["item"],
            name="Current stock",
            orientation="h",
        ))
        stock_figure.add_trace(go.Bar(
            x=np.rint(stock_items["forecast_horizon_demand"]),
            y=stock_items["item"],
            name="Forecast demand",
            orientation="h",
        ))
        stock_figure.update_layout(
            barmode="group",
            xaxis_title="Units",
            yaxis_title=None,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=110),
        )
        st.plotly_chart(
            stock_figure,
            use_container_width=True,
            config={"scrollZoom": False},
        )

    with right_chart:
        st.markdown("**Top Reorder Recommendations**")
        reorder_items = (
            recommendations.assign(
                item=recommendations["store_id"].astype(str)
                + " / "
                + recommendations["product_id"].astype(str),
                reorder_units=np.ceil(
                    recommendations["recommended_reorder_qty"].clip(lower=0)
                ),
            )
            .loc[lambda frame: frame["reorder_units"] > 0]
            .nlargest(10, "reorder_units")
            .sort_values("reorder_units")
        )
        if reorder_items.empty:
            st.info("No items currently have a positive reorder recommendation.")
        else:
            reorder_figure = go.Figure(go.Bar(
                x=reorder_items["reorder_units"],
                y=reorder_items["item"],
                name="Reorder units",
                orientation="h",
                marker_color="#0F5257",
            ))
            max_reorder = float(reorder_items["reorder_units"].max())
            reorder_figure.update_layout(
                xaxis=dict(title="Units", range=[0, max_reorder * 1.05]),
                yaxis_title=None,
                margin=dict(l=110),
            )
            st.plotly_chart(
                reorder_figure,
                use_container_width=True,
                config={"scrollZoom": False},
            )

with inventory_tab:
    st.subheader("Inventory table")
    table = recommendations[[
        "store_id",
        "product_id",
        "inventory_level",
        "forecast_horizon_demand",
        "display_status",
        "display_reorder_qty",
        "days_of_cover",
    ]].rename(columns={
        "store_id": "Store",
        "product_id": "SKU",
        "inventory_level": "Current stock",
        "forecast_horizon_demand": "Forecast demand",
        "display_status": "Status",
        "display_reorder_qty": "Reorder qty",
        "days_of_cover": "Days of cover",
    })
    table["Current stock"] = np.rint(table["Current stock"]).astype("int64")
    table["Forecast demand"] = np.rint(table["Forecast demand"]).astype("int64")
    table["Reorder qty"] = np.ceil(table["Reorder qty"]).astype("int64")
    table = table.sort_values("Days of cover", ascending=True, na_position="last")
    styled_table = (
        table.style
        .apply(_status_styles, subset=["Status"])
        .format({"Days of cover": lambda value: "—" if pd.isna(value) else f"{value:.1f}"})
    )
    st.dataframe(styled_table, use_container_width=True, hide_index=True)

with quality_tab:
    st.subheader("Model Validation Metrics")
    model_names = {
        "model_1": "Linear Regression",
        "model_2": "Random Forest",
        "model_3": "XGBoost",
        "ensemble": "Weighted Ensemble",
    }
    metrics_frame = pd.DataFrame(result["trained"]["metrics"]).T
    metrics_frame = metrics_frame.reindex(model_names).rename(index=model_names)
    metrics_frame = metrics_frame.rename(columns={
        "r2": "R²",
        "mae": "MAE",
        "rmse": "RMSE",
        "mape": "MAPE (%)",
        "forecast_accuracy_percent": "Forecast accuracy (%)",
    }).round(2)
    metric_style = (
        metrics_frame.style
        .highlight_max(subset=["R²", "Forecast accuracy (%)"], color="#d9ead3")
        .highlight_min(subset=["MAE", "RMSE", "MAPE (%)"], color="#d9ead3")
        .format("{:.2f}", na_rep="—")
    )
    st.dataframe(metric_style, use_container_width=True, hide_index=False)
    if "demand_forecast" in result["trained"]["features"]:
        st.caption(
            "Validation uses the uploaded Demand Forecast column as an input. "
            "Treat these scores as predictive only if that forecast was available before actual sales."
        )

with data_tab:
    st.subheader("Uploaded data")
    with st.expander("Detected schema", expanded=False):
        st.json(result["detected_schema"])
    with st.expander("Uploaded data preview", expanded=False):
        st.dataframe(result["raw_frame"].head(10), use_container_width=True, hide_index=True)
