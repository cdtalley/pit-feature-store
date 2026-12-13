# pit-feature-store

**[Live demo: https://pit-feature-store.vercel.app](https://pit-feature-store.vercel.app)** (results from this repo's committed synthetic-data run)

[![Live demo page: top of the page, desktop](docs/demo-screenshot.png)](https://pit-feature-store.vercel.app)

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Point-in-time-correct feature pipelines that make target leakage structurally impossible, with training/serving skew detection.**

Churn and fraud models that score 0.97 AUC offline and fall apart in production are rarely bad models. They were trained on features that did not exist yet at prediction time. `pit-feature-store` is a small, typed Python library that fixes the join, not the model: every feature value you pull for training is the value that was *known* at the moment of the prediction, and a skew detector tells you when serving stops returning the same thing.

It is the prevention half of a story that started with a real incident, an inherited churn model whose best feature was an `exit_date` column that only exists after a customer leaves. The write-up: [The Model Wasn't Broken. The Features Were.](https://medium.com/@cdraket/the-model-wasnt-broken-the-features-were-ee15ec1ce485)

**Companion repo:** [`leakage-audit`](https://github.com/cdtalley/leakage-audit) *finds* leaked columns in a dataset you already have. `pit-feature-store` is how you build the dataset so they cannot get in.

![AUC by training-join method, offline vs production](docs/auc_inflation.png)

## In plain language

A model trained on data that includes facts from after the moment it was supposed to predict looks accurate in testing and fails live. This project builds training data using only what was known at each prediction moment, and checks that live predictions use the same inputs as training. In the synthetic test, the careless method scored 0.971 in testing but 0.501, a coin flip, in production, while the careful method scored 0.825 in both. It also flagged all 5 deliberately injected live-data faults with no false alarms.

## Production context

At a higher-education client (PrismBase AI), Drake Talley inherited a churn model stalled on a "not enough data" verdict, removed the target leakage and rebuilt prediction-time features, reaching a **0.81 test AUC**. At SentriLock he built shared feature sets so later models started from signals that were already trusted.

Those are results from client and production work, not from this repository. Everything in [Results](#results-synthetic-data) below comes from running this code on synthetic data.


## The problem

Every team that builds a churn, fraud, credit or propensity model hits the same trap. Features live in tables that keep updating. Labels are events in the future. A training set is built by joining the two, and the easy join is the wrong one.

| Join | What it does | What goes wrong |
|---|---|---|
| `merge` on the entity key against the current feature table | Takes today's value for every historical row | Rows for customers who already churned carry the aftermath: usage at zero, a cancellation flag set |
| `merge_asof(direction="nearest")` | Takes the closest row in time, before or after | Quietly takes the row from a few days *after* the prediction, about 40% of the time in the demo |
| Event-time-only as-of join | Correct on event time, ignores when the row arrived | Uses a value that was true on Monday but only landed in the warehouse on Friday |
| Offline join that the online store never reproduces | Training uses one code path, serving another | Stale materialization, unit bugs and null defaults that no metric catches until revenue does |

The offline AUC looks great because the model is reading the answer key. Production gets none of it.

## Who it is for

- **Data scientists and ML engineers** building churn, fraud, credit-risk, propensity or demand models on event data, who want a training set they can defend in a model review.
- **ML platform teams** that own a feature store, or are tired of not having one, and want the point-in-time contract in a few hundred lines they can read.
- **Reviewers and hiring managers** looking for evidence that someone treats leakage as a data engineering problem with a structural fix, not a checklist item.

## How it works

```mermaid
flowchart LR
    subgraph Declare
        R["FeatureRegistry<br/>entity keys, event timestamp,<br/>arrival timestamp, TTL"]
    end
    subgraph Offline
        S["Raw feature rows<br/>per view"] --> O["OfflineStore.ingest<br/>dedupe, drop rows with no event time,<br/>late-arrival report"]
        SP["Spine<br/>entity + prediction time + label"] --> J
        O --> J["As-of join<br/>DuckDB ASOF / windowed join,<br/>pandas fallback"]
        J --> T["Training set<br/>values + provenance timestamps"]
        T --> V["verify_point_in_time<br/>raises LeakageError"]
    end
    subgraph Serving
        O -->|materialize| ON["OnlineStore<br/>latest row per entity, TTL at read time"]
    end
    R -.-> O
    R -.-> J
    T --> K["detect_skew<br/>paired values, null mismatch,<br/>PSI, KS"]
    ON --> K
    K --> RP["SkewReport<br/>ok / medium / high per feature"]
```

### The contract

For a prediction at time `t` for one entity, a feature row is **visible** only if `event_ts <= t` **and** `created_ts <= t`. The row with the latest event time wins. If it is older than the view's TTL it is returned as null instead of stale. If nothing is visible, the value is null.

| Rule | Why it matters |
|---|---|
| `event_ts <= t` | The value was true by prediction time |
| `created_ts <= t` | The pipeline had *learned* it by prediction time (late-arriving data) |
| `t - event_ts <= ttl` | A six-month-old login count is not "current usage" |
| Ties break on latest `created_ts` | Corrections that arrived later beat the original, but only once they have arrived |

Because arrival time is part of the rule, **a training set rebuilt next month is identical to the one built today**, even after late rows land. There is a test for it.

### "Structurally impossible", precisely

- `OfflineStore` has no method that returns a value without a prediction time. `get_historical_features` takes a spine of `(entity, timestamp)` and nothing else.
- A view cannot be registered without an event-timestamp column.
- Every retrieved value carries a provenance timestamp, and `verify_point_in_time` fails the build if any of them is after its row's prediction time.
- The leaky joins exist only in `baselines.py`, labelled as such, so the demo can measure them.

What this does **not** cover is in [Limitations](#limitations).

## Results (synthetic data)

All numbers below come from `make demo` and are saved in [`docs/results.json`](docs/results.json). They use **synthetic data only**: 3,000 synthetic subscription customers per seed, 27,610 month-end prediction rows (4.6% churn the next month), five seeds, a temporal split (train on January through August snapshots, test on the later ones), and the same `HistGradientBoostingClassifier` everywhere.

The generator keeps the honest signal modest (usage decays and failed payments rise in the weeks before a customer leaves) and makes the aftermath loud (after churn, usage is zero and a cancellation flag is set). The feature tables keep updating after churn, as live feature tables do.

"Offline" is train and test built with the same join. "Production" scores the same trained model on point-in-time test features, which is what serving would hand it.

| Training join | Offline AUC | Production AUC | Inflation |
|---|---:|---:|---:|
| Naive join, latest row per entity | **0.971** | **0.501** | **+0.470** |
| `merge_asof` nearest | 0.831 | 0.824 | +0.008 |
| Point-in-time, event time only | 0.824 | 0.824 | -0.0005 |
| **Point-in-time, event and arrival time** | **0.825** | **0.825** | **0.000** |

Means over five seeds. Standard deviations across seeds are in the JSON: 0.001 for the naive offline AUC, 0.012 for the point-in-time AUC.

What the table says:

- **The naive join reports 0.971 and delivers a coin flip.** The model learns to read the cancellation flag, which is zero for everyone at serving time, so production AUC lands at 0.501. The honest number was 0.825 all along.
- **The "nearest" join is a smaller leak, not a harmless one.** It pulled a row from after the prediction time for 45% of usage values and 41% of support values (at most 3 days ahead). In this data that is worth about +0.008 AUC, which is the kind of gap that survives code review and shows up as a quiet disappointment after launch.
- **Respecting arrival time barely moved the AUC here.** The late-arriving billing feed is a weak signal in this synthetic world, so the event-time-only variant is within noise of the correct one. The mechanism is tested exactly (see `tests/test_joins.py`), but this demo does not show it moving a metric, and I am not going to pretend otherwise.

Future values in the joined training sets, from `verify_point_in_time` on seed 0:

| Method | Usage | Support | Billing |
|---|---:|---:|---:|
| Naive latest | 100% (up to 394 days ahead) | 100% (up to 396 days ahead) | 96.9% (up to 413 days ahead) |
| Nearest | 44.8% (up to 3 days ahead) | 41.0% (up to 3 days ahead) | 0% |
| **Point-in-time** | **0%** | **0%** | **0%** |

### Skew detection

The demo also replays serving on the last three month-ends (5,587 served rows) and compares served values with what the offline store says should have been served. A healthy pipeline is compared first, then one with four injected faults:

| Injected fault | Features it corrupts | Detected |
|---|---|---|
| Usage materialization 14 days behind | `usage__logins_7d`, `usage__active_days_7d` | high |
| `monthly_charge` served in cents | `billing__monthly_charge` | high |
| Lookup misses return null for 10% of entities | `profile__seats` | high |
| `plan_tier` casing changed | `billing__plan_tier` | high |

- **Healthy pipeline: 0 of 9 features flagged.** The online store reproduces the offline join exactly.
- **Faulty pipeline: 5 of 5 corrupted features flagged, 0 false alarms, 4 untouched features clean.**

The faults are injected on synthetic data, so detection here is a test of the detector, not a claim about your pipeline. The full tables are in [`docs/skew_report.md`](docs/skew_report.md).

Numbers were generated on Python 3.13.5 with pandas 3.1.2, DuckDB 2.0.1 and scikit-learn 1.9.1. Library versions can move AUCs in the third decimal. The leakage counts and skew results do not depend on them.

## Design tradeoffs

| Decision | Why | Cost |
|---|---|---|
| Registry declares event time, arrival time and TTL per view | Leakage rules become data, reviewable in one place | More ceremony than `df.merge`. You have to know when each feed arrives |
| Arrival time is optional (`created_col`) | Many sources have no ingestion timestamp | Without it you are trusting event time. Add the column when you can |
| DuckDB `ASOF` join where possible, windowed join when arrival time is used | `ASOF` is fast and exact. DuckDB's `ASOF` supports one inequality, so arrival time needs a `QUALIFY row_number()` join | The windowed join materializes candidate matches per entity. Fine for millions of rows, wrong for billions |
| Pure-pandas fallback with the same semantics | Runs without DuckDB, and gives a second implementation to test against | The arrival-time path does a chunked merge-and-filter, so it uses more memory |
| Two engines checked against each other on randomized inputs | The cheapest way to catch an off-by-one at a boundary | The tests are slower than a single-engine suite |
| TTL is applied after the join rather than inside it | If the latest visible row is expired, every older one is too, so the result is identical and the code has one place to maintain | None |
| Row-level semantics: the latest row wins even if its value is null | "The feature was null as of `t`" is information | Not the same as Feast-style "last non-null value". Fill forward explicitly if you want that |
| Skew detection is paired first, distributional second | A paired mismatch is a bug. A PSI shift might be real drift | You need serving logs keyed by entity and time to get the strict check |
| In-memory stores | The point is the semantics, and they are testable | Not a deployment. Persist, shard and schedule it yourself |

## Quickstart

```bash
git clone https://github.com/cdtalley/pit-feature-store.git
cd pit-feature-store
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python examples/quickstart.py        # ~60 lines: registry, as-of join, TTL, late data, skew
python -m pit_feature_store demo     # full experiment, writes docs/ (about a minute)
pytest                               # the test suite
```

A condensed version of what `examples/quickstart.py` does:

```python
from datetime import timedelta
import pandas as pd
from pit_feature_store import FeatureRegistry, FeatureView, OfflineStore, verify_point_in_time

registry = FeatureRegistry()
registry.register(
    FeatureView(
        name="billing",
        entity_keys=("customer_id",),
        features=("failed_payments",),
        timestamp_col="invoice_ts",  # when the value became true
        created_col="ingested_ts",  # when the pipeline learned it
        ttl=timedelta(days=45),
    )
)

store = OfflineStore(registry)
store.ingest("billing", billing_rows)  # raw rows, any time, repeatedly

train = store.get_historical_features(spine, ["billing:failed_payments"])
verify_point_in_time(train, ["billing"])  # raises LeakageError on any future value
```

Skew detection takes any two frames:

```python
from pit_feature_store import detect_skew

report = detect_skew(
    offline_values, served_values, features, keys=["customer_id", "event_timestamp"]
)
report.flagged()  # ['billing__monthly_charge', ...]
print(report.to_markdown())
```

## Project structure

```
pit-feature-store/
├── src/pit_feature_store/
│   ├── registry.py    # FeatureView / FeatureRegistry: entity keys, event ts, arrival ts, TTL
│   ├── joins.py       # as-of join engine: DuckDB ASOF + windowed join, pandas fallback
│   ├── store.py       # OfflineStore: ingest, get_historical_features
│   ├── online.py      # OnlineStore: materialize, read with TTL at read time
│   ├── late.py        # late-arrival lag report
│   ├── skew.py        # detect_skew, PSI, KS, severity grading
│   ├── verify.py      # verify_point_in_time and LeakageError
│   ├── baselines.py   # the leaky joins, kept only to measure them
│   ├── synthetic.py   # synthetic churn world with feeds that update after churn
│   ├── modeling.py    # model fitting and the naive-vs-point-in-time experiment
│   ├── plots.py       # matplotlib chart
│   ├── demo.py        # end-to-end demo that writes docs/
│   └── cli.py         # `pit-feature-store demo`
├── tests/             # pytest suite
├── examples/          # quickstart.py
├── docs/              # results.json, auc_inflation.png, skew_report.md
├── Makefile
└── pyproject.toml
```

## Development

```bash
make test    # pytest
make lint    # ruff check + ruff format --check
make demo    # regenerate docs/
```

The suite has 76 tests. They cover the registry rules, every join semantic (inclusive boundaries, TTL, arrival time, duplicates, composite keys, time zones, empty spine), DuckDB and pandas agreeing on randomized inputs, reproducibility after late data lands, the online store, the skew detector on each fault type, the leaky baselines being caught by the verifier, and the demo artifacts.

## Limitations

- **It guarantees the join, not the features.** If an upstream job computes `logins_7d` with a centered window, or stamps rows with the wrong event time, the store will faithfully serve a leaked value with a legitimate timestamp. Garbage timestamps in, garbage out.
- **Labels are your problem.** Label windows that overlap the training and test periods, and label definitions that use post-outcome data, are outside what a feature join can see. Pair this with a time-based split and with [`leakage-audit`](https://github.com/cdtalley/leakage-audit).
- **The skew check needs a reference.** Paired comparison only works if you log what serving returned, keyed by entity and prediction time.
- **Single-node and in-memory.** It is a reference implementation of the semantics, not a replacement for a managed feature store.
- **The demo is synthetic.** The 0.971 to 0.501 collapse is what happens when the aftermath is this loud. Real leaks are usually quieter, which is the argument for measuring them rather than eyeballing them.

## License

MIT. Built by [Drake Talley](https://github.com/cdtalley).
