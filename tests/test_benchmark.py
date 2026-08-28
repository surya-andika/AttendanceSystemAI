"""
Unit tests for benchmark.py — pure Python, no camera/CV dependencies.
"""
import csv
import os

from benchmark import PipelineBenchmark, DistanceLogger


# --- PipelineBenchmark -------------------------------------------------

def test_disabled_benchmark_records_nothing():
    bench = PipelineBenchmark(enabled=False)
    bench.record("face_detection", 42.0)
    bench.finish_cycle(100.0)
    assert bench.stats() == {}


def test_enabled_benchmark_records_and_computes_stats():
    bench = PipelineBenchmark(enabled=True, report_every=0)
    for v in [10, 20, 30, 40, 50]:
        bench.record("face_detection", v)
    stats = bench.stats()
    assert stats["face_detection"]["avg"] == 30.0
    assert stats["face_detection"]["median"] == 30.0
    assert stats["face_detection"]["n"] == 5
    assert stats["face_detection"]["p95"] >= stats["face_detection"]["median"]


def test_finish_cycle_computes_analysis_rate():
    bench = PipelineBenchmark(enabled=True, report_every=0)
    bench.finish_cycle(100.0)  # 100ms per cycle -> 10 cycles/sec
    stats = bench.stats()
    assert stats["_analysis_rate"] == 10.0


def test_summary_text_does_not_call_it_camera_fps():
    bench = PipelineBenchmark(enabled=True, report_every=0)
    bench.finish_cycle(100.0)
    text = bench.summary_text()
    assert "analysis throughput" in text
    assert "camera fps" not in text.lower()
    assert "recognition fps" not in text.lower()


def test_rolling_window_caps_sample_count():
    bench = PipelineBenchmark(enabled=True, window=5, report_every=0)
    for v in range(20):
        bench.record("stage", v)
    assert bench.stats()["stage"]["n"] == 5


def test_report_every_prints_summary(capsys):
    bench = PipelineBenchmark(enabled=True, report_every=3)
    bench.finish_cycle(50.0)
    bench.finish_cycle(50.0)
    captured_before = capsys.readouterr()
    assert "[BENCHMARK]" not in captured_before.out
    bench.finish_cycle(50.0)
    captured = capsys.readouterr()
    assert "[BENCHMARK]" in captured.out


# --- DistanceLogger ------------------------------------------------------

def test_disabled_distance_logger_creates_no_file(tmp_path):
    log_path = tmp_path / "distance_log.csv"
    logger = DistanceLogger(enabled=False, path=str(log_path), expected="TestPerson")
    logger.log("TestPerson", 0.35, "accepted")
    assert not log_path.exists()


def test_enabled_distance_logger_writes_header_and_rows(tmp_path):
    log_path = tmp_path / "distance_log.csv"
    logger = DistanceLogger(enabled=True, path=str(log_path), expected="TestPerson")
    logger.log("TestPerson", 0.351234, "accepted")
    logger.log("Unknown", 0.812345, "rejected")

    assert log_path.exists()
    with open(log_path, newline="") as f:
        rows = list(csv.reader(f))

    assert rows[0] == DistanceLogger.HEADER
    assert rows[1] == ["1", "TestPerson", "TestPerson", "0.3512", "accepted"]
    assert rows[2] == ["2", "TestPerson", "Unknown", "0.8123", "rejected"]


def test_distance_logger_never_writes_image_or_embedding_fields(tmp_path):
    log_path = tmp_path / "distance_log.csv"
    logger = DistanceLogger(enabled=True, path=str(log_path), expected="TestPerson")
    logger.log("TestPerson", 0.1, "accepted")
    with open(log_path, newline="") as f:
        header = next(csv.reader(f))
    assert set(header) == set(DistanceLogger.HEADER)


def test_distance_logger_creates_parent_directory(tmp_path):
    log_path = tmp_path / "nested" / "dir" / "distance_log.csv"
    DistanceLogger(enabled=True, path=str(log_path), expected="X")
    assert os.path.isdir(os.path.dirname(str(log_path)))
