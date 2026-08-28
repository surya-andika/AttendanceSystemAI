"""
Tests for VISION_AI_FACE_DETECTOR selection (cnn|hog, default cnn, invalid
values fall back to cnn with a warning).

Like tests/test_bootstrap_modes.py, this needs a fresh subprocess per
scenario because app.py reads the env var once at import time.
"""
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run_and_get_detector(env_overrides):
    env = os.environ.copy()
    env.pop("VISION_AI_FACE_DETECTOR", None)
    env["VISION_AI_DISABLE_BACKGROUND_THREADS"] = "1"
    env["DATABASE_URL"] = "sqlite:///:memory:"
    env["FLASK_SECRET_KEY"] = "detector-test"
    env["ADMIN_PASSWORD"] = "detector-test-unused"
    env.update(env_overrides)

    result = subprocess.run(
        [sys.executable, "-c", "import app; print('DETECTOR=' + app.FACE_DETECTOR_MODEL)"],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"subprocess failed:\n{result.stdout}\n{result.stderr}"
    for line in result.stdout.splitlines():
        if line.startswith("DETECTOR="):
            return line.split("=", 1)[1], result.stdout + result.stderr
    raise AssertionError(f"DETECTOR= line not found in output:\n{result.stdout}")


def test_default_detector_is_cnn():
    detector, _ = _run_and_get_detector({})
    assert detector == "cnn"


def test_hog_detector_selectable():
    detector, _ = _run_and_get_detector({"VISION_AI_FACE_DETECTOR": "hog"})
    assert detector == "hog"


def test_cnn_detector_explicit():
    detector, _ = _run_and_get_detector({"VISION_AI_FACE_DETECTOR": "CNN"})  # case-insensitive
    assert detector == "cnn"


def test_invalid_detector_falls_back_to_cnn_with_warning():
    detector, output = _run_and_get_detector({"VISION_AI_FACE_DETECTOR": "yolo"})
    assert detector == "cnn"
    assert "WARNING" in output
    assert "yolo" in output
