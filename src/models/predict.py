from pyspark.sql import DataFrame

from src.config import FraudDetectionConfig
from src.pipelines.pipeline import FraudDetectionWorkflow


def predict_suspicious_cases(df: DataFrame, config: FraudDetectionConfig = FraudDetectionConfig()):
    return FraudDetectionWorkflow(df, config).run_complete_analysis()
