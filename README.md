# 💳 Fraud Detection – Weekly Monitoring Project  
**Retail Analytics – Data Science Project**

---

## Project Overview

This project analyzes **Point-of-Sale (POS) transaction data** to detect **fraudulent behaviors between cashiers and customers**.

By monitoring transactions over a **rolling 7-day window**, the system identifies:

- Suspicious **cashier–client relationships**
- Abnormal **daily customer behavior patterns**

The solution is based on **rule-based detection enriched with KPIs and scoring logic**, designed for operational fraud monitoring.

---

## Objectives

The project aims to detect fraud through two complementary approaches:

### 1. Cashier–Client Interaction Model
Identifies cases where a client is **strongly associated with a specific cashier**, which may indicate:
- Collusion
- Abuse of loyalty accounts
- Artificial transactions

### 2. Customer Behavior Model
Detects **unusual daily activity patterns**, such as:
- Excessive number of transactions
- Abnormally high points accumulation
- High spending concentration in a short period

---

## Detection Window

The system operates on a **weekly rolling window**:

```sql
created_at >= current_date() - 7
AND created_at < current_date()
```

This ensures:
- Continuous monitoring
- Faster fraud detection compared to monthly analysis

---

## Detection Rules

### 🔹 Cashier–Client Suspicious Rule

A pair is flagged if:

- register_coverage ≥ 0.7  
- cashier_exclusivity ≥ 0.8  
- cashier_account_appearances ≥ 3  
- suspicion_score ≥ 0.7  

---

### 🔹 Daily Behavior Suspicious Rule

A client-day is flagged if:

- nb_tx_day ≥ 3  
- sum_points_day ≥ weekly average  
- sum_amount_day ≥ weekly average  

---

## KPI Definitions & Interpretation

| KPI | Definition | Formula | Interpretation |
|-----|-----------|---------|----------------|
| **Register Coverage** | Share of cashier registers used by a client | `registers_with_account / n_registers` | High value → client uses many registers of same cashier → suspicious spread |
| **Cashier Exclusivity** | Dependency of client on one cashier | `cashier_account_appearances / total_account_appearances` | High value → client mostly linked to one cashier |
| **Transaction Ratio** | Client activity vs cashier activity | `min(client_tx / cashier_tx, 1)` | High value → client represents large share of cashier activity |
| **Normalized Points** | Client contribution to total points | `client_points / total_points` | High value → disproportionate benefit extraction |
| **Suspicion Score** | Global fraud indicator | Average of all KPIs | Combines multiple signals into one score |

---

## Example

**Scenario:**

Client frequently transacts with one cashier across multiple registers.

- register_coverage = 0.85  
- cashier_exclusivity = 0.90  
- transaction_ratio = 0.75  
- normalized_points = 0.80  

**Result:**

Suspicion Score = 0.825 → **Flagged as suspicious**

---

## Data Input

| Source | Description |
|-------|------------|
| `lbv_prod.loyalty.receipt` | Transaction headers |
| `lbv_prod.loyalty.receipt_lines` | Transaction details |
| Loyalty tables | Customer identification |
| Store & cashier data | Operational context |

---

## Data Output

### 🔹 Cashier–Client Suspicious Cases

```
data_science_dev.fraud_detection_fid.weekly_account_cashier_suspicious_list_<timestamp>
```

### 🔹 Customer Behavior Cases

```
data_science_dev.fraud_detection_fid.weekly_suspicious_client_behavior_cases_<timestamp>
```

---

## Project Structure

```
.
├── 1_Data.py
├── 2_Transformation.py
├── 3_Modeling_and_pipeline.py
├── 4_resultats.py
├── 5_Production_run_fraud_detection.py
├── fraude_detection_production.py
├── config/
└── README.md
```

---

## File Descriptions

| File | Description |
|------|------------|
| 1_Data.py | Extracts last 7 days data |
| 2_Transformation.py | Cleans and aggregates data |
| 3_Modeling_and_pipeline.py | Applies fraud rules & computes KPIs |
| 4_resultats.py | Formats results |
| 5_Production_run_fraud_detection.py | Main execution script |
| fraude_detection_production.py | Full production pipeline |

---

## Workflow Summary

1. Load transaction data  
2. Aggregate by client, cashier, day  
3. Compute KPIs  
4. Apply detection rules  
5. Calculate suspicion score  
6. Save results  

---

## Business Value

- Early fraud detection  
- Identification of cashier-client collusion  
- Reduction of financial losses  
- Improved audit efficiency  
- Actionable operational insights  

---

## Technologies Used

- Python  
- PySpark  
- Databricks (Delta Tables)  
- SQL  

---

## Future Improvements

- Real-time fraud detection  
- Machine Learning anomaly detection  
- Dashboarding & alerting system  
- Dynamic threshold tuning  

---

## Author

**Data Science Team – Retail Analytics**


---

## How to Run

### Databricks job / notebook

```python
from src.config import FraudDetectionConfig
from src.data.data_loader import FraudDataLoader
from src.pipelines.pipeline import FraudDetectionWorkflow

config = FraudDetectionConfig()
data = FraudDataLoader(spark, config).load()
results = FraudDetectionWorkflow(data, config).run_complete_analysis()
results["saved_tables"]
```

### Python entry point

```bash
python main.py
```

---

## Refactored Code Structure

```text
project_structure/
├── src/
│   ├── config.py
│   ├── utils/
│   ├── schemas/
│   ├── data/
│   ├── transforms/
│   ├── models/
│   ├── evaluation/
│   └── pipelines/
├── notebooks/
├── datasets/
├── logs/
├── docs/
├── assets/images/
├── tests/
├── main.py
├── main.ipynb
├── setup.py
├── requirements.txt
├── README.md
├── .env
└── .gitignore
```
