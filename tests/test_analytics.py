"""
Sanity tests against hand-computed reference values for the three analysis
scripts (RFM scoring, cohort retention, churn feature/label construction).
Runs standalone, no pytest dependency -- matches the ab-testing-framework
sibling project's test style (`python tests/test_analytics.py`).

02/03/04 read/write fixed file paths, so 03 and 04 are tested by monkeypatching
their module-level CLEANED/EXPORTS constants to a temp directory and writing a
small synthetic transactions.csv there. 02's core scoring logic is a pure
function (`score`), so it's tested directly with no file I/O at all.
"""
import importlib.util
import os
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _load_module(filename, alias):
    """Fresh import (under a distinct name) so monkeypatched CLEANED/EXPORTS
    module attributes don't leak between tests that target the same script."""
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", filename)
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rfm_scoring_matches_hand_computed_segments():
    mod = _load_module("02_rfm_segments.py", "rfm_segments_1")
    # 10 customers, recency/frequency/monetary all strictly increasing by
    # customer index -> pd.qcut splits into 5 clean bins of 2 each, no ties,
    # so every score is hand-verifiable (see CHANGELOG for the worked table).
    rfm = pd.DataFrame({
        "customer_unique_id": [f"c{i}" for i in range(1, 11)],
        "recency_days": list(range(1, 11)),
        "frequency": list(range(1, 11)),
        "monetary": [i * 100 for i in range(1, 11)],
    })
    result = mod.score(rfm.copy())

    expected_R = [5, 5, 4, 4, 3, 3, 2, 2, 1, 1]
    expected_FM = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]  # F and M scores are identical here by construction
    expected_segment = [
        "New Customers", "New Customers",
        "Promising", "Promising",
        "Potential Loyalists", "Potential Loyalists",
        "At Risk", "At Risk",
        "At Risk", "At Risk",
    ]
    assert result["R_score"].tolist() == expected_R
    assert result["F_score"].tolist() == expected_FM
    assert result["M_score"].tolist() == expected_FM
    assert result["segment"].tolist() == expected_segment


def test_rfm_segment_map_has_no_gaps_for_reachable_cells():
    # R_score and fm_avg are both always in 1..5 by construction (qcut labels
    # + round().clip(1,5)), so every (R, fm) pair in that grid must resolve to
    # a real segment, not the "Other" fallback -- a silent classification gap
    # would be easy to introduce while editing SEGMENT_MAP and easy to miss.
    mod = _load_module("02_rfm_segments.py", "rfm_segments_2")
    for r in range(1, 6):
        for fm in range(1, 6):
            assert (r, fm) in mod.SEGMENT_MAP, f"({r},{fm}) missing from SEGMENT_MAP -> falls back to 'Other'"


def test_cohort_retention_matches_hand_computed_rates():
    mod = _load_module("03_cohort_retention.py", "cohort_retention")
    with tempfile.TemporaryDirectory() as tmp:
        mod.CLEANED = tmp
        mod.EXPORTS = tmp

        # Jan cohort: A and B. A repeats in Feb (cohort_index 1). B never repeats.
        # -> Jan cohort_size=2, index-1 retention = 1/2 = 50.0%
        # Feb cohort: C only. C repeats in Apr (cohort_index 2).
        # -> Feb cohort_size=1, index-2 retention = 1/1 = 100.0%
        tx = pd.DataFrame({
            "customer_unique_id": ["A", "B", "A", "C", "C"],
            "order_purchase_timestamp": [
                "2020-01-15", "2020-01-20", "2020-02-10", "2020-02-05", "2020-04-01",
            ],
        })
        tx.to_csv(os.path.join(tmp, "transactions.csv"), index=False)

        cohorts = mod.build_cohorts()

    jan_idx1 = cohorts[(cohorts["cohort_month"] == "2020-01") & (cohorts["cohort_index"] == 1)]
    feb_idx2 = cohorts[(cohorts["cohort_month"] == "2020-02") & (cohorts["cohort_index"] == 2)]
    assert jan_idx1["retention_pct"].iloc[0] == 50.0
    assert feb_idx2["retention_pct"].iloc[0] == 100.0


def test_churn_features_exclude_ineligible_customers_and_avoid_leakage():
    mod = _load_module("04_churn_model.py", "churn_model")
    with tempfile.TemporaryDirectory() as tmp:
        mod.CLEANED = tmp
        mod.EXPORTS = tmp

        # X: first order day0 (value=50, items=1), repeats at day30 -> within
        #    90 days -> not churned.
        # Y: first order day0 (value=75, items=2), never repeats -> churned.
        # Z: only order at day200 -- pushes max_date out so X/Y's 90-day
        #    window is fully observable, but Z itself must be EXCLUDED: its
        #    own first_purchase (day200) is less than 90 days before max_date,
        #    so whether Z would return is still unknown, not "no".
        tx = pd.DataFrame({
            "customer_unique_id": ["X", "X", "Y", "Z"],
            "order_id": ["x1", "x2", "y1", "z1"],
            "order_purchase_timestamp": ["2020-01-01", "2020-01-31", "2020-01-01", "2020-07-19"],
            "order_value": [50, 10, 75, 20],
            "item_count": [1, 1, 2, 1],
        })
        tx.to_csv(os.path.join(tmp, "transactions.csv"), index=False)

        eligible, features = mod.build_features()

    assert features == ["first_order_value", "first_order_items", "recency_at_cutoff"]
    assert set(eligible["customer_unique_id"]) == {"X", "Y"}, "ineligible customer Z leaked into the training set"

    by_id = eligible.set_index("customer_unique_id")
    assert by_id.loc["X", "churned"] == 0
    assert by_id.loc["Y", "churned"] == 1
    # features must come from the FIRST order only, never the second (leakage check)
    assert by_id.loc["X", "first_order_value"] == 50
    assert by_id.loc["X", "first_order_items"] == 1


if __name__ == "__main__":
    import sys
    import traceback

    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
            passed += 1
        except AssertionError:
            print(f"FAIL  {t.__name__}")
            traceback.print_exc()
    print(f"\n{passed}/{len(tests)} passed")
    sys.exit(0 if passed == len(tests) else 1)
