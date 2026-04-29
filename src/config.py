from dataclasses import dataclass


@dataclass(frozen=True)
class FraudDetectionConfig:
    """Centralized thresholds and table names for weekly fraud detection."""

    detection_window: str = "WEEKLY"
    lookback_days: int = 7

    catalog_name: str = "data_science_dev"
    schema_name: str = "fraud_detection_fid"

    register_coverage_threshold: float = 0.7
    cashier_exclusivity_threshold: float = 0.8
    min_cashier_account_appearances: int = 3
    min_cashier_registers: int = 2
    min_transactions_per_day: int = 3
    min_suspicion_score: float = 0.7

    suspicious_pair_table_prefix: str = "weekly_account_cashier_suspicious_list"
    suspicious_behavior_table_prefix: str = "weekly_suspicious_client_behavior_cases"

    @property
    def full_schema(self) -> str:
        return f"{self.catalog_name}.{self.schema_name}"
