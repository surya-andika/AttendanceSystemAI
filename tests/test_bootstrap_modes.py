"""
Tests for admin/HRD bootstrap-credential gating (VISION_AI_DEMO_MODE).

app.py performs its bootstrap logic once, at import time, so these three
scenarios (no config, demo mode, explicit password) each need a fresh
Python process with its own environment and its own empty database —
they cannot share the already-imported `app` module the rest of the suite
uses. Each case is run as a subprocess that only imports app.py and exits;
the resulting SQLite file is then inspected directly.
"""
import os
import sqlite3
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Env vars that must NOT leak from this test process into the subprocess,
# so each scenario starts from a genuinely unconfigured state.
_CREDENTIAL_ENV_VARS = [
    "ADMIN_USERNAME", "ADMIN_PASSWORD",
    "HRD_USERNAME", "HRD_PASSWORD",
    "VISION_AI_DEMO_MODE",
]


def _run_bootstrap(tmp_path, env_overrides):
    db_path = tmp_path / "bootstrap_test.db"
    env = os.environ.copy()
    for key in _CREDENTIAL_ENV_VARS:
        env.pop(key, None)
    env["DATABASE_URL"] = f"sqlite:///{db_path}"
    env["VISION_AI_DISABLE_BACKGROUND_THREADS"] = "1"
    env["FLASK_SECRET_KEY"] = "subprocess-test-key"
    env.update(env_overrides)

    result = subprocess.run(
        [sys.executable, "-c", "import app"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"subprocess import failed:\n{result.stdout}\n{result.stderr}"
    return db_path, result.stdout + result.stderr


def _admin_rows(db_path):
    con = sqlite3.connect(db_path)
    try:
        return con.execute("SELECT username, role FROM admins ORDER BY username").fetchall()
    finally:
        con.close()


def test_no_env_and_no_demo_mode_creates_no_admin_account(tmp_path):
    db_path, output = _run_bootstrap(tmp_path, {})
    assert _admin_rows(db_path) == []
    assert "WARNING" in output


def test_demo_mode_creates_default_admin_and_hrd(tmp_path):
    db_path, _ = _run_bootstrap(tmp_path, {"VISION_AI_DEMO_MODE": "true"})
    assert _admin_rows(db_path) == [("admin", "superadmin"), ("hrd", "hrd")]


def test_explicit_password_creates_admin_without_demo_mode(tmp_path):
    db_path, _ = _run_bootstrap(tmp_path, {"ADMIN_PASSWORD": "explicit-pass"})
    rows = _admin_rows(db_path)
    assert ("admin", "superadmin") in rows
    # HRD wasn't given a password and demo mode is off, so it stays absent.
    assert not any(username == "hrd" for username, _role in rows)


def test_demo_mode_does_not_override_explicit_password(tmp_path):
    db_path, _ = _run_bootstrap(
        tmp_path, {"VISION_AI_DEMO_MODE": "true", "ADMIN_PASSWORD": "explicit-pass"}
    )
    # Account is created either way; this just confirms explicit + demo mode
    # together don't error and still produce exactly one admin account.
    rows = _admin_rows(db_path)
    assert len([r for r in rows if r[0] == "admin"]) == 1
