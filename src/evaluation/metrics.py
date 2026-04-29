from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def output_counts(results: dict) -> dict:
    return {name: df.count() for name, df in results.items() if isinstance(df, DataFrame)}


def score_summary(df: DataFrame, score_col: str) -> DataFrame:
    return df.select(
        F.count(score_col).alias("count"),
        F.min(score_col).alias("min"),
        F.avg(score_col).alias("avg"),
        F.max(score_col).alias("max"),
    )
