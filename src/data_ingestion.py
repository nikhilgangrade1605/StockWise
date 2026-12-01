from pyspark.sql import SparkSession
import os
import re
from difflib import SequenceMatcher


_COLUMN_ALIASES = {
    "date": ("date", "datetime", "timestamp", "time", "day", "transaction date", "sales date"),
    "product_id": ("sku", "product id", "product", "item", "item id", "item code", "product code"),
    "daily_units_sold": ("sales", "sale", "demand", "units sold", "sold units", "units_sold", "quantity sold", "qty sold", "units"),
    "demand_forecast": ("demand forecast", "forecast demand", "sales forecast", "predicted demand", "projected demand", "forecasted sales"),
    "inventory_level": ("stock", "inventory", "on hand", "on_hand", "stock level", "inventory level", "quantity on hand", "available quantity"),
    "lead_time_days": ("lead time", "lead_time", "lead days", "replenishment lead time"),
    "price": ("price", "unit price", "cost", "unit cost", "selling price"),
    "store_id": ("store", "store id", "location", "location id", "warehouse", "warehouse id"),
}
_REQUIRED_COLUMNS = ("date", "product_id", "daily_units_sold", "inventory_level")


def _normalize_column_name(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value).strip().lower()).strip()


def detect_schema(columns, overrides=None, required_columns=_REQUIRED_COLUMNS):
    """Map common inventory CSV headers to StockWise's canonical column names."""
    available = list(columns)
    normalized = {column: _normalize_column_name(column) for column in available}
    overrides = overrides or {}
    unknown_overrides = set(overrides) - set(_COLUMN_ALIASES)
    if unknown_overrides:
        raise ValueError(f"Unknown schema mapping keys: {', '.join(sorted(unknown_overrides))}")

    detected = {}
    used_columns = set()
    for canonical, source in overrides.items():
        if source not in available:
            raise ValueError(f"Mapped column {source!r} for {canonical!r} does not exist in the CSV.")
        if source in used_columns:
            raise ValueError(f"CSV column {source!r} cannot map to multiple fields.")
        detected[canonical] = source
        used_columns.add(source)

    for canonical, aliases in _COLUMN_ALIASES.items():
        if canonical in detected:
            continue
        alias_names = [_normalize_column_name(alias) for alias in aliases]
        best_column = None
        best_score = 0.0
        for column, name in normalized.items():
            if column in used_columns:
                continue
            if canonical == "daily_units_sold" and "forecast" in name:
                continue
            score = max(
                1.0 if name == alias else
                0.88 if alias in name or name in alias else
                SequenceMatcher(None, name, alias).ratio()
                for alias in alias_names
            )
            if score > best_score:
                best_column, best_score = column, score
        if best_column is not None and best_score >= 0.72:
            detected[canonical] = best_column
            used_columns.add(best_column)

    missing = [column for column in required_columns if column not in detected]
    if missing:
        raise ValueError(
            "Could not detect required CSV columns: "
            + ", ".join(missing)
            + ". Provide them in column_mapping."
        )
    return detected


def read_inventory_csv(source, overrides=None):
    """Read an uploaded CSV and detect its input schema without starting Spark."""
    from io import BytesIO
    import pandas as pd

    try:
        if isinstance(source, bytes):
            source = BytesIO(source)
        try:
            frame = pd.read_csv(source, sep=None, engine="python", encoding="utf-8-sig")
        except UnicodeDecodeError:
            if hasattr(source, "seek"):
                source.seek(0)
            frame = pd.read_csv(source, sep=None, engine="python", encoding="latin-1")
    except (UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise ValueError(f"Unable to read inventory CSV: {exc}") from exc
    schema = detect_schema(frame.columns, overrides=overrides)
    return frame, schema



def create_spark_session():
    """
    Create a Spark session for local use.
    """
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
    os.environ["PYSPARK_PYTHON"] = "python"
    os.environ["PYSPARK_DRIVER_PYTHON"] = "python"
    spark_local_dir = os.path.join(
        os.environ.get("LOCALAPPDATA", os.path.expanduser("~")),
        "StockWise",
        "spark-local",
    )
    os.makedirs(spark_local_dir, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("StockWise")
        .master("local[*]")
        .config("spark.local.dir", spark_local_dir)
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.driver.memory", "2g")
        .config("spark.executor.memory", "2g")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")
    return spark


def load_data(spark, inventory_path="data/retail_store_inventory.csv"):
    """
    Load the CSV data into a Spark DataFrame.
    """
    # If a relative path is provided, resolve it relative to the project root
    if not os.path.isabs(inventory_path):
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        candidate = os.path.join(project_root, inventory_path)
    else:
        candidate = inventory_path

    # Fallback: if candidate doesn't exist but the provided path exists relative to cwd, use that
    if not os.path.exists(candidate):
        if os.path.exists(inventory_path):
            candidate = inventory_path
        else:
            raise FileNotFoundError(f"Data file not found. Tried: {candidate} and {inventory_path}")

    # Use absolute path for Spark
    abs_path = os.path.abspath(candidate)
    df = spark.read.csv(abs_path, header=True, inferSchema=True)
    return df
