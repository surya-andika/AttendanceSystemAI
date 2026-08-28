"""
Unit tests for calibration.py — pure math over synthetic distance values.

These verify the FAR/FRR/EER/classify_match FORMULAS are correct using
canned numbers; they make no claim about this application's real
recognition accuracy (see VISION_AI_V2_STEP2_REPORT.md for that — there
isn't enough real labeled data yet).
"""
import csv

import pytest

from calibration import (
    split_genuine_impostor,
    calibration_readiness,
    distribution_summary,
    far_frr_at_threshold,
    balanced_accuracy_at_threshold,
    candidate_thresholds,
    approximate_eer,
    classify_match,
    load_distance_log,
    build_report,
    MIN_SAMPLES_PER_CLASS,
)


def _row(expected, predicted, distance):
    return {"sample_id": "1", "expected": expected, "predicted": predicted,
            "distance": distance, "decision": "accepted" if predicted == expected else "rejected"}


# --- genuine/impostor split -----------------------------------------------

def test_split_genuine_impostor():
    rows = [
        _row("Alice", "Alice", 0.2),
        _row("Alice", "Bob", 0.5),
        _row("", "Alice", 0.3),  # no expected label -> excluded
    ]
    genuine, impostor = split_genuine_impostor(rows)
    assert genuine == [0.2]
    assert impostor == [0.5]


# --- readiness gate --------------------------------------------------------

def test_not_ready_with_insufficient_samples():
    ready, message = calibration_readiness([0.1] * 5, [0.5] * 5)
    assert ready is False
    assert "PENDING DATA COLLECTION" in message


def test_ready_with_enough_samples():
    ready, message = calibration_readiness(
        [0.1] * MIN_SAMPLES_PER_CLASS, [0.5] * MIN_SAMPLES_PER_CLASS
    )
    assert ready is True


# --- distribution summary --------------------------------------------------

def test_distribution_summary_basic():
    summary = distribution_summary([0.1, 0.2, 0.3])
    assert summary["n"] == 3
    assert summary["min"] == 0.1
    assert summary["max"] == 0.3
    assert summary["median"] == pytest.approx(0.2)


def test_distribution_summary_empty():
    assert distribution_summary([]) is None


# --- FAR/FRR ----------------------------------------------------------------

def test_far_frr_perfectly_separated_classes():
    genuine = [0.1, 0.15, 0.2]
    impostor = [0.6, 0.65, 0.7]
    far, frr = far_frr_at_threshold(genuine, impostor, threshold=0.4)
    assert far == 0.0  # no impostor distance below 0.4
    assert frr == 0.0  # no genuine distance at/above 0.4


def test_far_frr_overlapping_classes():
    genuine = [0.1, 0.5]
    impostor = [0.3, 0.6]
    far, frr = far_frr_at_threshold(genuine, impostor, threshold=0.4)
    # impostor: 0.3 < 0.4 accepted -> FAR = 1/2
    assert far == pytest.approx(0.5)
    # genuine: 0.5 >= 0.4 rejected -> FRR = 1/2
    assert frr == pytest.approx(0.5)


def test_balanced_accuracy_perfect_separation():
    genuine = [0.1, 0.15]
    impostor = [0.6, 0.65]
    acc = balanced_accuracy_at_threshold(genuine, impostor, threshold=0.4)
    assert acc == pytest.approx(1.0)


# --- candidate thresholds & EER --------------------------------------------

def test_candidate_thresholds_span_observed_range_only():
    genuine = [0.2]
    impostor = [0.8]
    thresholds = candidate_thresholds(genuine, impostor, steps=5)
    assert min(thresholds) == pytest.approx(0.2)
    assert max(thresholds) == pytest.approx(0.8)


def test_candidate_thresholds_empty_data():
    assert candidate_thresholds([], []) == []


def test_approximate_eer_on_separated_classes():
    genuine = [0.1] * 10
    impostor = [0.9] * 10
    threshold, eer = approximate_eer(genuine, impostor)
    assert threshold is not None
    assert eer == pytest.approx(0.0, abs=1e-6)


def test_approximate_eer_missing_class_returns_none():
    threshold, eer = approximate_eer([], [0.5])
    assert threshold is None and eer is None


# --- three-state classification --------------------------------------------

def test_classify_match_default_collapses_to_binary():
    # No reject_threshold supplied -> identical to current app.py behavior
    assert classify_match(0.3, accept_threshold=0.4) == "ACCEPT"
    assert classify_match(0.4, accept_threshold=0.4) == "REJECT"
    assert classify_match(0.9, accept_threshold=0.4) == "REJECT"


def test_classify_match_with_uncertain_zone():
    assert classify_match(0.2, accept_threshold=0.4, reject_threshold=0.6) == "ACCEPT"
    assert classify_match(0.5, accept_threshold=0.4, reject_threshold=0.6) == "UNCERTAIN"
    assert classify_match(0.7, accept_threshold=0.4, reject_threshold=0.6) == "REJECT"


def test_classify_match_invalid_reject_threshold_falls_back_to_binary():
    # reject_threshold <= accept_threshold is nonsensical -> fall back
    assert classify_match(0.3, accept_threshold=0.4, reject_threshold=0.4) == "ACCEPT"
    assert classify_match(0.5, accept_threshold=0.4, reject_threshold=0.2) == "REJECT"


# --- CSV loading + full report ----------------------------------------------

def test_load_distance_log_and_build_report(tmp_path):
    path = tmp_path / "distance_log.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "expected", "predicted", "distance", "decision"])
        for i in range(MIN_SAMPLES_PER_CLASS):
            writer.writerow([i, "Alice", "Alice", 0.1 + i * 0.001, "accepted"])
        for i in range(MIN_SAMPLES_PER_CLASS):
            writer.writerow([i, "Alice", "unknown", 0.7 + i * 0.001, "rejected"])

    rows = load_distance_log(str(path))
    assert len(rows) == MIN_SAMPLES_PER_CLASS * 2

    report = build_report(rows)
    assert report["ready"] is True
    assert report["genuine"]["n"] == MIN_SAMPLES_PER_CLASS
    assert report["impostor"]["n"] == MIN_SAMPLES_PER_CLASS
    assert report["approx_eer"] == pytest.approx(0.0, abs=1e-6)


def test_build_report_pending_with_insufficient_data():
    rows = [_row("Alice", "Alice", 0.2)] * 3
    report = build_report(rows)
    assert report["ready"] is False
    assert "PENDING DATA COLLECTION" in report["message"]
