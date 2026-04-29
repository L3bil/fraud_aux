from typing import Dict

from pyspark.sql import DataFrame, SparkSession

from src.config import FraudDetectionConfig
from src.utils.date_utils import execution_timestamp
from src.utils.logger import get_logger

logger = get_logger(__name__)


class FraudDataSaver:
    """Save fraud detection outputs as Delta tables in Unity Catalog."""

    def __init__(self, spark: SparkSession, config: FraudDetectionConfig = FraudDetectionConfig()):
        self.spark = spark
        self.config = config

    def ensure_schema(self) -> None:
        self.spark.sql(f"CREATE SCHEMA IF NOT EXISTS {self.config.full_schema}")

    def save(self, results: Dict[str, DataFrame]) -> Dict[str, str]:
        self.ensure_schema()
        ts = execution_timestamp()
        saved_tables = {}

        mapping = {
            "account_cashier_suspicious_list": self.config.suspicious_pair_table_prefix,
            "suspicious_client_behavior_cases": self.config.suspicious_behavior_table_prefix,
        }

        for result_key, prefix in mapping.items():
            if result_key not in results:
                continue

            table_name = f"{self.config.full_schema}.{prefix}_{ts}"
            results[result_key].write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(table_name)
            saved_tables[result_key] = table_name
            logger.info("Saved %s", table_name)

        return saved_tables
