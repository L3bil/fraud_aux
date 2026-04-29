from src.config import FraudDetectionConfig


def test_weekly_config_defaults():
    config = FraudDetectionConfig()
    assert config.lookback_days == 7
    assert config.min_cashier_account_appearances == 3
    assert config.min_transactions_per_day == 3
    assert config.full_schema == "data_science_dev.fraud_detection_fid"
