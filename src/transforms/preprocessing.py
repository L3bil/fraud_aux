from pyspark.sql import DataFrame
from pyspark.sql.functions import col, to_timestamp


def normalize_transactions(df: DataFrame) -> DataFrame:
    return df.withColumn("created_at", to_timestamp(col("created_at")))
