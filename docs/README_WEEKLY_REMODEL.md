# Weekly Fraud Detection Remodel

This version keeps the same fraud logic but adapts the execution window and thresholds for weekly detection.

## Main changes

1. Data extraction now uses the last 7 days:

```sql
WHERE rpt.created_at >= date_sub(current_date(), 7)
  AND rpt.created_at < current_date()
```

2. Thresholds are centralized in `FraudDetectionConfig`:

```python
register_coverage_threshold = 0.7
cashier_exclusivity_threshold = 0.8
min_cashier_account_appearances = 3
min_cashier_registers = 2
min_transactions_per_day = 3
min_suspicion_score = 0.7
```

3. Daily suspicious behavior now uses weekly-friendly volume:

```python
nb_tx_day >= 3
```

instead of the monthly threshold of 5.

4. Output tables are saved with a `weekly_` prefix:

- `weekly_account_cashier_suspicious_list_<timestamp>`
- `weekly_suspicious_client_behavior_cases_<timestamp>`

## How to run

Run the same main notebook flow:

```python
%run ./1_Data
%run ./2_Transformation
%run ./3_Modeling_and_pipeline
%run ./4_resultats
```

Or run the standalone file:

```python
fraude_detection_production.py
```
