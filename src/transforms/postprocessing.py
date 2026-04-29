from pyspark.sql import DataFrame


def sort_by_score(df: DataFrame, score_col: str = "suspicion_score") -> DataFrame:
    if score_col in df.columns:
        return df.orderBy(score_col, ascending=False)
    return df
