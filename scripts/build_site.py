"""Build the static demo page for pit-feature-store into site/.

Reads the committed output of `make demo` (docs/results.json, docs/auc_inflation.png).
Standard library only, so it runs in a plain Vercel build container with no install step.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from site_lib import (chart_card, code, fig_img, flow, hbar, page, section, stats, table, write_site)  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "docs/results.json").read_text())
assert R["data"] == "synthetic"
S = R["summary"]
F = R["future_values_by_method"]
SK = R["skew"]

NAMES = {
    "naive_latest": "Naive join, latest row",
    "naive_nearest": "merge_asof, nearest",
    "pit_event_time_only": "Point-in-time, event time only",
    "point_in_time": "Point-in-time, event + arrival time",
}
SHORT = {"naive_latest": "naive latest", "naive_nearest": "nearest", "pit_event_time_only": "pit event-time", "point_in_time": "point-in-time"}

nl, pit = S["naive_latest"], S["point_in_time"]
hero = stats(
    [
        (f'{nl["offline_auc_mean"]:.3f}', "offline AUC with the naive latest-row join"),
        (f'{nl["production_auc_mean"]:.3f}', "AUC for the same model when scored on point-in-time features"),
        (f'{pit["offline_auc_mean"]:.3f}', "AUC with the point-in-time join, offline and production alike"),
        (f'{len(SK["faulty_flagged"])} of {sum(len(v) for v in SK["injected_faults"].values())}', "injected serving faults flagged by the skew detector, 0 false alarms"),
    ],
    synthetic=False,
)

arch = flow(
    nodes={
        "raw": ("Raw feature rows", "per view, with event + arrival time", 0, 0),
        "store": ("OfflineStore.ingest", "dedupe, late-arrival report", 1, 0),
        "online": ("OnlineStore", "latest row, TTL at read time", 2, 0),
        "spine": ("Spine", "entity, prediction time, label", 0, 1),
        "join": ("As-of join", "DuckDB ASOF, pandas fallback", 1, 1),
        "train": ("Training set", "values + provenance timestamps", 2, 1),
        "verify": ("verify_point_in_time", "raises LeakageError", 1, 2),
        "skew": ("detect_skew", "offline vs online: mismatch, PSI, KS", 2, 2),
    },
    edges=[
        ("raw", "store", None),
        ("store", "online", "materialize"),
        ("store", "join", None),
        ("spine", "join", None),
        ("join", "train", None),
        ("train", "skew", None),
        ("train", "verify", None),
    ],
    mobile_order=["raw", "store", "spine", "join", "train", "verify", "online", "skew"],
)

bars = []
for k in ["naive_latest", "naive_nearest", "pit_event_time_only", "point_in_time"]:
    bars.append((f"{SHORT[k]}: offline", S[k]["offline_auc_mean"], "#6d9bff"))
    bars.append((f"{SHORT[k]}: production", S[k]["production_auc_mean"], "#e0707a" if k == "naive_latest" else "#8fb3ff"))
auc_svg = hbar(bars, vmax=1.0, title="AUC offline vs production by training join", fmt="{:.3f}", label_w=250, width=660)

auc_tbl = table(
    ["Training join", "Offline AUC", "Production AUC", "Inflation"],
    [
        [NAMES[k], f'{S[k]["offline_auc_mean"]:.3f}', f'{S[k]["production_auc_mean"]:.3f}', f'{S[k]["inflation_mean"]:+.3f}']
        for k in ["naive_latest", "naive_nearest", "pit_event_time_only", "point_in_time"]
    ],
    numeric=(1, 2, 3),
)


def fut(m, v):
    d = F[m][v]
    if d["from_the_future"] == 0:
        return "0%"
    return f'{d["share"]:.1%} (up to {d["max_lead_days"]:g} days ahead)'


fut_tbl = table(
    ["Method", "Usage", "Support", "Billing"],
    [[NAMES[m].split(",")[0] if m != "point_in_time" else "<strong>Point-in-time</strong>", fut(m, "usage"), fut(m, "support"), fut(m, "billing")] for m in ["naive_latest", "naive_nearest", "point_in_time"]],
)

faults = SK["injected_faults"]
skew_tbl = table(
    ["Injected fault", "Features it corrupts", "Flagged"],
    [[k, ", ".join(f"<code>{x}</code>" for x in v), "high" if all(x in SK["faulty_flagged"] for x in v) else "missed"] for k, v in faults.items()],
)

n_feat_healthy = len(SK["reports"]["healthy"]["features"])
body = ""
body += section("plain", "In plain language", "<p>A model trained on data that includes facts from after the moment it was supposed to predict looks accurate in testing and fails live. This project builds training data using only what was known at each prediction moment, and checks that live predictions use the same inputs as training. In the synthetic test, the careless method scored 0.971 in testing but 0.501, a coin flip, in production, while the careful method scored 0.825 in both. It also flagged all 5 deliberately injected live-data faults with no false alarms.</p>")
body += section(
    "what",
    "What it does",
    "<p>Churn and fraud models that score 0.97 AUC offline and fall apart in production are rarely bad models. They were trained on features that did not exist yet at prediction time. "
    "<code>pit-feature-store</code> fixes the join, not the model: every feature value pulled for training is the value that was <em>known</em> at the moment of the prediction, and a skew detector reports when serving stops returning the same thing.</p>"
    "<p>A feature row is visible only if <code>event_ts &lt;= t</code> and <code>created_ts &lt;= t</code>. The latest event wins, and a value older than its TTL comes back null instead of stale. "
    "Arrival time is part of the rule, so a training set rebuilt next month is identical to the one built today. The store has no method that returns a value without a prediction time, and <code>verify_point_in_time</code> fails the build if any retrieved value is later than its row.</p>",
)
body += section("arch", "Architecture", arch, "Declare views once, build training sets offline with an as-of join, materialize the online store from the same rows, then compare what serving returns with what the offline store says it should.")
body += section(
    "results",
    "Results",
    hero
    + chart_card("AUC by training join, offline vs production", auc_svg, "Same model throughout (HistGradientBoostingClassifier), five seeds, temporal split. The naive join reports 0.971 and delivers a coin flip.")
    + auc_tbl
    + fig_img("img/auc_inflation.png", "AUC by training join method, offline vs production")
    + "<h3>Values pulled from after the prediction time</h3>"
    + fut_tbl
    + f"<p>From <code>verify_point_in_time</code> on seed 0. {R['prediction_rows']:,} month-end prediction rows from {R['n_customers']:,} synthetic customers per seed; {R['churn_rate_next_month']:.1%} churn the next month.</p>"
    + "<p>Respecting arrival time barely moved the AUC in this demo: the late-arriving billing feed is a weak signal in the synthetic data, so event-time-only lands within noise of the correct join. The mechanism is covered by tests, but this page does not claim it moved a metric.</p>"
    + "<h3>Skew detection</h3>"
    + skew_tbl
    + f"<p>Serving was replayed on the last three month-ends ({SK['rows_compared']:,} served rows). The healthy pipeline flagged 0 of {n_feat_healthy} features. The faulty pipeline flagged {len(SK['faulty_flagged'])} of {len(SK['faulty_flagged']) + len(SK['missed'])} corrupted features, with {len(SK['false_alarms'])} false alarms. "
    "The faults are injected on synthetic data, so this tests the detector; it is not a claim about any real pipeline.</p>",
    "Everything here comes from running the repo's demo on synthetic subscription data. It is separate from the client and production work described in the README.",
    synthetic=True,
)
body += section(
    "run",
    "Run it",
    code(
        "git clone https://github.com/cdtalley/pit-feature-store.git\n"
        "cd pit-feature-store\n"
        "python -m venv .venv && source .venv/bin/activate\n"
        'pip install -e ".[dev]"\n\n'
        "make demo     # regenerates docs/results.json and the charts\n"
        "make test"
    )
    + "<p>Companion repo: <a href=\"https://github.com/cdtalley/leakage-audit\">leakage-audit</a> finds leaked columns in a dataset you already have. This one is how you build the dataset so they cannot get in.</p>",
)

html_text = page(
    repo="pit-feature-store",
    title="pit-feature-store: point-in-time-correct features and skew detection",
    tagline="Point-in-time feature joins that keep future data out of the training set.",
    lede="A small, typed Python library: training sets built from what was known at prediction time, with a skew detector that flags when serving stops matching. The numbers below come from the repo's own run on synthetic data.",
    sections=body,
    desc="Point-in-time-correct feature pipelines with training/serving skew detection. Synthetic-data demo by Drake Talley.",
    kicker="pit-feature-store / live demo",
)
write_site(ROOT / "site", html_text, copy=[ROOT / "docs/auc_inflation.png"])
print("wrote site/index.html", len(html_text), "bytes")
