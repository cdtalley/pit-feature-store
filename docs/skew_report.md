# Skew report: healthy pipeline

Skew report (paired): 5,587 matched rows (offline 5,587, online 5,587)

| Feature | Severity | Mismatch | Null mismatch | PSI | Reasons |
|---|---|---:|---:|---:|---|
| `profile__contract_type` | ok | 0.0% | 0.0% | 0.000 | - |
| `profile__seats` | ok | 0.0% | 0.0% | 0.000 | - |
| `usage__logins_7d` | ok | 0.0% | 0.0% | 0.000 | - |
| `usage__active_days_7d` | ok | 0.0% | 0.0% | 0.000 | - |
| `support__tickets_30d` | ok | 0.0% | 0.0% | 0.000 | - |
| `support__cancel_requested` | ok | 0.0% | 0.0% | 0.000 | - |
| `billing__failed_payments_90d` | ok | 0.0% | 0.0% | 0.000 | - |
| `billing__monthly_charge` | ok | 0.0% | 0.0% | 0.000 | - |
| `billing__plan_tier` | ok | 0.0% | 0.0% | 0.000 | - |

# Skew report: pipeline with injected faults

Skew report (paired): 5,587 matched rows (offline 5,587, online 5,587)

| Feature | Severity | Mismatch | Null mismatch | PSI | Reasons |
|---|---|---:|---:|---:|---|
| `profile__contract_type` | ok | 0.0% | 0.0% | 0.000 | - |
| `profile__seats` | high | 10.4% | 10.4% | 1.213 | 10.4% of paired values differ; 10.4% null on one side only; PSI 1.21 >= 0.25 |
| `usage__logins_7d` | high | 96.8% | 66.8% | 9.696 | 96.8% of paired values differ; 66.8% null on one side only; PSI 9.70 >= 0.25 |
| `usage__active_days_7d` | high | 87.4% | 66.8% | 9.696 | 87.4% of paired values differ; 66.8% null on one side only; PSI 9.70 >= 0.25 |
| `support__tickets_30d` | ok | 0.0% | 0.0% | 0.000 | - |
| `support__cancel_requested` | ok | 0.0% | 0.0% | 0.000 | - |
| `billing__failed_payments_90d` | ok | 0.0% | 0.0% | 0.000 | - |
| `billing__monthly_charge` | high | 100.0% | 0.0% | 12.420 | 100.0% of paired values differ; PSI 12.42 >= 0.25 |
| `billing__plan_tier` | high | 100.0% | 0.0% | 25.651 | 100.0% of paired values differ; PSI 25.65 >= 0.25 |
