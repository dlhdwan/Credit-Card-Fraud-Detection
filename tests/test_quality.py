"""SQL data-quality checks (DuckDB) catch the problems they are meant to catch."""

import pandas as pd

from fraud.quality import load_queries, run_checks, run_profiles, SQL_DIR


def _status(checks: pd.DataFrame) -> dict:
    return dict(zip(checks["check"], checks["status"]))


def test_sql_files_parse():
    checks = load_queries(SQL_DIR / "quality_checks.sql")
    assert {q.severity for q in checks} <= {"error", "warn"}
    assert all(q.sql.upper().startswith("SELECT") for q in checks)
    assert len(load_queries(SQL_DIR / "profiles.sql")) >= 5


def test_clean_synthetic_file_passes_error_checks(synthetic_files):
    checks = run_checks(synthetic_files[0])
    assert not (checks["status"] == "FAIL").any(), checks


def test_injected_problems_are_caught(synthetic_files):
    raw = pd.read_csv(synthetic_files[0])
    bad = raw.head(6).copy()
    bad.loc[bad.index[0], "amt"] = -5.0
    bad.loc[bad.index[1], "lat"] = 200.0
    bad.loc[bad.index[2], "is_fraud"] = 2
    bad.loc[bad.index[3], "dob"] = "2030-01-01"
    bad.loc[bad.index[4], "trans_date_trans_time"] = "not a timestamp"
    bad.loc[bad.index[5], "category"] = None
    df = pd.concat([raw, bad, raw.head(1)], ignore_index=True)  # last row duplicates a trans_num

    status = _status(run_checks(df))
    for name in ("non_positive_amount", "invalid_coordinates", "invalid_label", "dob_after_transaction",
                 "unparseable_timestamp", "null_required_fields", "duplicate_trans_num"):
        assert status[name] == "FAIL", name


def test_checks_needing_missing_columns_are_skipped(synthetic_files):
    raw = pd.read_csv(synthetic_files[0]).drop(columns=["is_fraud", "unix_time"])
    status = _status(run_checks(raw))
    assert status["invalid_label"] == "SKIP" and status["unix_time_mismatch"] == "SKIP"


def test_profiles_run(synthetic_files):
    profiles = run_profiles(synthetic_files[0])
    assert profiles["overview"].loc[0, "rows"] == len(pd.read_csv(synthetic_files[0]))
    assert profiles["monthly_volume"]["txns"].sum() == profiles["overview"].loc[0, "rows"]
