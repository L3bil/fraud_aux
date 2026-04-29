REQUIRED_INPUT_COLUMNS = [
    "created_at", "total_amount_ttc", "balance", "client_id",
    "cashier_id", "gold_id", "cash_register_id",
]


def validate_columns(df, required_columns=REQUIRED_INPUT_COLUMNS):
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return True
