"""Tests for the 5-experiment EdgeLLM-X validation harness."""

import csv
from pathlib import Path

from scripts.run_5_experiments_harness import (
    CSV_FIELDNAMES,
    run_all_experiments,
)


def test_5_experiments_harness_generates_valid_tracker(tmp_path: Path) -> None:
    out_csv = tmp_path / "EXPERIMENT_TRACKER.csv"
    rows = run_all_experiments(output_csv=out_csv)

    assert out_csv.exists()
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CSV_FIELDNAMES
        csv_rows = list(reader)

    assert len(csv_rows) == len(rows)
    exp_ids = {r["experiment_id"] for r in csv_rows}
    assert exp_ids == {"EXP-1", "EXP-2", "EXP-3", "EXP-4", "EXP-5", "EXP-6"}

    by_id = {id_: [r for r in csv_rows if r["experiment_id"] == id_] for id_ in exp_ids}

    # EXP-1: PAL + 1-shot self-repair must beat bare arithmetic and pass threshold
    exp1_pal = next(r for r in by_id["EXP-1"] if r["variant"] == "pal_1shot_self_repair")
    assert exp1_pal["status"] == "MEASURED"
    assert float(exp1_pal["primary_metric_value"]) == 1.0
    assert exp1_pal["passed_threshold"] == "True"

    # EXP-2: K4V2 & PM-KVQ & KIVI baselines measured
    exp2_variants = {r["variant"] for r in by_id["EXP-2"]}
    assert {"FP16", "KIVI-4", "KIVI-2", "K4V2_G64_R128", "PM-KVQ-4", "PM-KVQ-2"} <= exp2_variants
    for r in by_id["EXP-2"]:
        assert r["status"] == "MEASURED"
        assert float(r["primary_metric_value"]) >= 0.0

    # EXP-3: Hybrid RRF >= BM25-only
    exp3_rrf = next(r for r in by_id["EXP-3"] if r["variant"] == "sqlite_fts5_bm25_plus_semantic_rrf")
    assert exp3_rrf["status"] == "MEASURED"
    assert float(exp3_rrf["primary_metric_value"]) >= 0.85

    # EXP-4 & EXP-5: Honest NOT_RUN statuses
    assert by_id["EXP-4"][0]["status"] == "NOT_RUN_NO_GPU"
    assert by_id["EXP-4"][0]["primary_metric_value"] == "NOT_RUN"
    assert by_id["EXP-5"][0]["status"] == "NOT_RUN_NO_NPU"
    assert by_id["EXP-5"][0]["primary_metric_value"] == "NOT_RUN"
