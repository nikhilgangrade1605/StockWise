from pyspark.sql import SparkSession
import os



def create_spark_session():
    """
    Create a Spark session for local use.
    """
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
    os.environ["PYSPARK_PYTHON"] = "python"
    os.environ["PYSPARK_DRIVER_PYTHON"] = "python"

    spark = (
        SparkSession.builder
        .appName("StockWise")
        .master("local[*]")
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
