from pyspark.sql import DataFrame, SparkSession

from src.config import FraudDetectionConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


class FraudDataLoader:
    """Load POS transactions for the weekly fraud detection window."""

    def __init__(self, spark: SparkSession, config: FraudDetectionConfig = FraudDetectionConfig()):
        self.spark = spark
        self.config = config

    def build_query(self) -> str:
        return f"""
SELECT
  clt.card_code,
  rpt.client_id,
  rpt.id AS ticket_id,
  rpt.created_at,
  rpt.balance,
  rpt.cash_register_id,
  rpt.cashier_id,
  rpt.total_amount_ttc,
  str.gold_id,
  str.name
FROM lbv_prod.loyalty.receipt rpt
LEFT JOIN lbv_prod.loyalty.client_view clt
  ON rpt.client_id = clt.id
LEFT JOIN lbv_prod.loyalty.store str
  ON rpt.store_id = str.id
WHERE rpt.created_at >= date_sub(current_date(), {self.config.lookback_days})
  AND rpt.created_at < current_date()
"""

    def load(self) -> DataFrame:
        logger.info("Loading fraud detection data for the last %s completed days", self.config.lookback_days)
        return self.spark.sql(self.build_query())
